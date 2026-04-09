# Báo cáo kiến trúc: MASt3R-SLAM tích hợp 3D Gaussian Splatting (3DGS)

Tài liệu mô tả kiến trúc hệ thống sau khi tích hợp module mapping bất đồng bộ dựa trên thư viện [gsplat](https://github.com/nerfstudio-project/gsplat), luồng dữ liệu giữa tracking/optimization và mapper, cùng các tối ưu nhằm giảm tải VRAM/RAM và ổn định trên phần cứng hạn chế (ví dụ RTX 4060 8GB, 16GB RAM, WSL2).

---

## 1. Tổng quan mục tiêu thiết kế

- **Giữ nguyên đường đi thời gian thực của SLAM**: tracking MASt3R, factor graph, Gauss–Newton vẫn chạy trên luồng chính; không thay thế bản đồ điểm dùng cho pose estimation.
- **Tách mapping 3DGS (decoupled / asynchronous)**: một worker (process hoặc thread) nhận snapshot keyframe và tối ưu Gaussian riêng, tránh block vòng lặp SLAM.
- **Xuất artifact**: trajectory `.txt`, point cloud `.ply` (baseline), và `.splat` (binary cho viewer kiểu SuperSplat).
- **Chịu tải phần cứng**: giới hạn số Gaussian, prune định kỳ, guard VRAM, giảm độ phân giải đầu vào GS, tùy chọn worker thread trên WSL2, tắt shared memory tensor khi `--no-viz`.

---

## 2. Kiến trúc tổng thể

```mermaid
flowchart TB
  subgraph mainProc [Main process]
    DS[Dataset / Video]
    MASt3R[MASt3R inference]
    TRK[FrameTracker]
    KF[SharedKeyframes]
    BE[FactorGraph + GN backend]
    Q[GS task queue]
  end
  subgraph gsWorker [Gaussian worker]
    GM[GaussianMapper]
    GSPLAT[gsplat.rasterization]
    EXP[gaussian_export]
  end
  DS --> MASt3R
  MASt3R --> TRK
  TRK --> KF
  KF --> BE
  KF -->|keyframe msg| Q
  BE -->|pose_update| Q
  Q --> GM
  GM --> GSPLAT
  GM --> EXP
```

**Vai trò từng khối**

| Thành phần | Vai trò |
|------------|---------|
| `main.py` | Vòng lặp SLAM, spawn viz (nếu có), spawn GS worker, enqueue keyframe/pose, guard VRAM, export cuối phiên. |
| `FrameTracker` / `FactorGraph` | Ước lượng pose và đồ thị ràng buộc; không phụ thuộc vào GS để tiến hành. |
| `SharedKeyframes` / `SharedStates` | Bộ nhớ keyframe + frame hiện tại; có thể dùng `share_memory_()` khi có viz process. |
| Queue GS | Hàng đợi có giới hạn (`queue_size`); message pickle giữa main và worker. |
| `GaussianMapper` | Tích lũy Gaussian, prune, tối ưu render-loss với gsplat, đồng bộ pose, export. |
| `gaussian_export` | Ghi `.splat` binary 32 byte/Gaussian hoặc `.ply` điểm đơn giản. |

---

## 3. Luồng thời gian chính (`main.py`)

1. **Khởi tạo**: `load_config`, `load_dataset`, `dataset.subsample`, lấy `(h, w)` sau resize MASt3R (`dataset.img_size`).
2. **Bộ nhớ chia sẻ**: `SharedKeyframes` / `SharedStates` với `keyframe_buffer` cấu hình được; khi `--no-viz`, `share_memory=False` để tránh `share_memory_()` trên tensor (giảm rủi ro WSL2).
3. **Model**: `load_mast3r` trên CUDA, `model.share_memory()` cho multiprocessing.
4. **Vòng lặp**: INIT → TRACKING / RELOC; mỗi keyframe mới có thể `enqueue_gs_keyframe`; sau mỗi bước có thể `run_backend` (GN + publish `pose_update` cho GS).
5. **Guard VRAM**: nếu `torch.cuda.memory_allocated() > memory_guard_gb`, gửi lệnh dừng thêm Gaussian mới + heavy prune (tùy config).
6. **Kết thúc**: `save_traj`, `save_reconstruction` (PLY điểm), optional GS export qua queue `export`, shutdown worker.

---

## 4. Module 3DGS: cách hoạt động

### 4.1 Kích hoạt

- Trong YAML: `gaussian_mapping.enabled: true` hoặc CLI `--gs-enable`.
- Phụ thuộc: `pip install gsplat` — import `from gsplat import rasterization`.

### 4.2 Chế độ worker (`gaussian_mapping.worker_mode`)

- **`process`**: `mp.Process` + `manager.Queue` — cô lập tốt, overhead RAM/WSL cao hơn.
- **`thread`**: `threading.Thread` + `queue.Queue` — cùng process CUDA với main, ít overhead OS, phù hợp khi WSL2 không ổn định với nhiều process GPU.

### 4.3 Loại message trên queue

| Loại | Nguồn | Nội dung chính |
|------|--------|----------------|
| `keyframe` | Main khi append keyframe | `keyframe_id`, `T_WC` (4×4 SE3), `X_canon`, `C`, `uimg` (đã có thể downsample cho GS), `img_shape`. |
| `pose_update` | Sau `solve_GN_*` trong `run_backend` | Danh sách `keyframe_ids` + ma trận `T_WC` cập nhật. |
| `heavy_prune` | Định kỳ theo keyframe hoặc memory guard | Kích hoạt prune mạnh (theo quantile alpha). |
| `allow_new_gaussians` | Memory guard | `true/false` — tạm dừng densify khi VRAM cao. |
| `export` | Cuối run | Đường dẫn + `splat` / `ply`. |
| `shutdown` | Cuối `main` | Kết thúc vòng lặp worker. |

### 4.4 Logic bên trong `GaussianMapper` (`mast3r_slam/gaussian_mapper.py`)

1. **Nhận keyframe** (`_append_keyframe`):
   - Lọc điểm theo confidence `C > 0`.
   - Giới hạn số điểm thêm bởi `max_gaussians` (ưu tiên confidence cao khi đầy slot).
   - **Vị trí world**: điểm canonical `X` nhân với `T_WC` (ma trận 4×4) trước khi lưu vào `means`.
   - **Opacity**: lưu dưới dạng **logit** khởi tạo từ confidence: `logit(clamp(C))` để nhất quán với `sigmoid` trong render gsplat và khi export.
   - **Scale**: khởi tạo `scale_init`, clamp trong train/export trong `[scale_min, scale_max]`.
   - **Quaternion**: identity ban đầu.
   - **owner_kf**: gán mỗi Gaussian cho keyframe nguồn để áp dụng cập nhật pose cục bộ.

2. **Đồng bộ pose** (`_update_poses`):
   - Với mỗi keyframe có pose cũ/mới: `delta = T_new @ inv(T_old)`.
   - Các Gaussian thuộc `owner_kf == kid` được biến đổi bằng `delta` (phép biến đổi affine 3D, float32).

3. **Prune**:
   - Định kỳ: mỗi `prune_every_n_keyframes`, loại Gaussian có `alpha = sigmoid(opacity_logit) < prune_opacity_threshold`.
   - Heavy prune: giữ nửa trên theo quantile alpha (kết hợp ngưỡng tối thiểu).

4. **Tối ưu (gsplat)** (`_train_latest`):
   - Cache một số keyframe gần nhất (`max_kf_cache`) với ảnh RGB và pose trên CPU.
   - Với keyframe mới nhất: build `viewmat = inv(T_WC)`, `K` giả định pinhole (focal ~ max(h,w), principal tại giữa) nếu chưa truyền K thật vào mapper.
   - Adam trên `means`, `colors`, `opacity_logit`, `scales`, `quats`; loss L1 giữa ảnh render và ảnh quan sát.
   - `torch.autocast(fp16)` khi `mixed_precision: fp16` và CUDA.
   - Lỗi API gsplat được bắt để không làm sập SLAM.

5. **Export** (`gaussian_export.save_splat`):
   - Mỗi Gaussian 32 byte: pos (3×fp32), scale (3×fp32), RGBA uint8 (alpha từ `sigmoid(opacity_logit)`), quaternion uint8 (chuẩn hóa rồi pack).

### 4.5 Telemetry (chia sẻ qua `gaussian_state`)

- `num_gaussians`, `train_steps`, `prune_events`, `last_loss`
- `alpha_p50`, `alpha_p90`, `scale_p50`, `scale_p90` (đánh giá độ “mờ” / kích thước trung bình)
- Main in ra `[GS][summary]`, `[GS][train]`, `[GS][quality]` khi tắt.

---

## 5. Tối ưu hạn chế phần cứng (đã triển khai)

### 5.1 VRAM GPU (RTX 4060 8GB)

| Kỹ thuật | Mô tả |
|----------|--------|
| **384px MASt3R** | `dataset.img_size: 384` trong preset 4060 — giảm activation so với 512. |
| **Keyframe buffer có giới hạn** | `dataset.keyframe_buffer` thay cho buffer 512 mặc định — giảm pre-alloc tensor trên GPU cho mỗi slot keyframe. |
| **Giới hạn Gaussian** | `max_gaussians` — không vượt quá ngưỡng. |
| **Prune định kỳ + heavy prune** | Giảm số hạt yếu / dư thừa; kích hoạt thêm khi vượt `memory_guard_gb`. |
| **Dừng densify tạm thời** | Khi VRAM > guard, gửi `allow_new_gaussians: false` và có thể heavy prune; resume khi < `memory_resume_gb`. |
| **FP16** | `mixed_precision: fp16` cho khối raster/train khi CUDA. |
| **Downsample đầu vào GS** | `input_downsample` trên `X`, `C`, `uimg` trước khi đưa vào queue — giảm pickle RAM và số điểm seed. |
| **Ít bước optimize / cache nhỏ** | `optim_steps_per_kf`, `max_kf_cache` thấp trong profile stable. |

### 5.2 RAM host & WSL2

| Kỹ thuật | Mô tả |
|----------|--------|
| **`dataset.subsample`** | Bỏ qua frame — giảm tổng tải chuỗi dài. |
| **Queue nhỏ** | `queue_size` thấp + `put_nowait` + đếm drop — tránh backlog pickle khổng lồ. |
| **`--no-viz` + `share_memory=False`** | Không gọi `share_memory_()` trên tensor khi không có process viz — giảm căng thẳng shared memory trên WSL2. |
| **`worker_mode: thread`** | Tránh spawn process thứ hai dùng GPU (profile stable). |

### 5.3 Chất lượng vs ổn định (hai profile)

- **`config/gaussian_4060_stable.yaml`**: ưu tiên chạy được — subsample dataset, buffer nhỏ, downsample GS mạnh, ít Gaussian, 1 bước optimize, thread worker.
- **`config/gaussian_4060_sharp.yaml`**: ưu tiên độ nét — full resolution GS input, nhiều bước optimize, cache và `max_gaussians` lớn hơn (rủi ro VRAM/RAM cao hơn).

---

## 6. Giới hạn và hướng cải tiến

- **K trong mapper**: hiện dùng prior pinhole nếu không truyền intrinsics vào worker; với calib thật, nên forward `K` trong message keyframe để render/train khớp camera.
- **Một view tối ưu mỗi lần**: cache ngắn — chưa phải full multi-view như offline 3DGS; chất lượng SuperSplat phụ thuộc preset và thời gian tối ưu.
- **WSL2**: nếu vẫn disconnect, cần tăng RAM/swap trong `.wslconfig` hoặc chạy native Windows/Linux; có thể tắt hẳn `gaussian_mapping.enabled` để xác nhận lỗi từ core SLAM hay từ GS.

---

## 7. Tham chiếu mã nguồn

| File | Nội dung liên quan |
|------|-------------------|
| [main.py](../main.py) | Queue, enqueue keyframe, pose sync, memory guard, export, worker thread/process |
| [mast3r_slam/gaussian_mapper.py](../mast3r_slam/gaussian_mapper.py) | Mapper, gsplat train, prune, pose re-anchor |
| [mast3r_slam/gaussian_export.py](../mast3r_slam/gaussian_export.py) | Định dạng `.splat` binary |
| [mast3r_slam/gaussian_state.py](../mast3r_slam/gaussian_state.py) | Shared counters / quality stats |
| [mast3r_slam/frame.py](../mast3r_slam/frame.py) | `SharedKeyframes`, `SharedStates`, `share_memory` flag |
| [config/base.yaml](../config/base.yaml) | Defaults `gaussian_mapping`, `keyframe_buffer`, scale |
| [config/gaussian_4060_stable.yaml](../config/gaussian_4060_stable.yaml) | Profile WSL / ổn định |
| [config/gaussian_4060_sharp.yaml](../config/gaussian_4060_sharp.yaml) | Profile chất lượng |

---

## 8. Thư viện bên ngoài

- **gsplat**: rasterization CUDA, tối ưu bộ nhớ so với implementation gốc; cài đặt và tài liệu: [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat).

---

*Báo cáo phản ánh trạng thái codebase tại thời điểm viết; khi refactor thêm (ví dụ truyền K đầy đủ, multi-view training), nên cập nhật mục 4 và 6 cho khớp.*
