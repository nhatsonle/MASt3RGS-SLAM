# Tổng hợp cải tiến: từ MASt3R-SLAM gốc → MASt3R-SLAM + 3D Gaussian Splatting (3DGS)

- **Repo/branch**: `windows`
- **HEAD**: `88376cd`
- **Cập nhật**: 2026-04-14

Tài liệu này tổng hợp các thay đổi/cải tiến đã được triển khai so với MASt3R-SLAM gốc, bao gồm kiến trúc mới, module mới, cấu hình mới, tối ưu phần cứng/WSL2, thay đổi chất lượng `.splat`, và các lệnh chạy/kiểm tra.

> Tài liệu kiến trúc chi tiết: `docs/ARCHITECTURE_3DGS_REPORT.md`

---

## 1) Bảng so sánh Original vs Modified (high-level)

| Hạng mục | MASt3R-SLAM gốc | Phiên bản đã cải tiến (hiện tại) |
|---|---|---|
| **Kiến trúc mapping** | Point-based canonical map, surfel/triangle viz | **Decoupled 3DGS mapping**: async worker nhận keyframe snapshot, tối ưu Gaussian, export `.splat` |
| **Tracking / pose** | MASt3R + tracker + factor graph GN | **Giữ nguyên** đường tracking/pose; GS **không block** vòng lặp SLAM |
| **Đầu vào** | Datasets/video/webcam/realsense | Giữ nguyên + **video benchmark clip** `IMG_2520_short.mp4` |
| **Độ phân giải MASt3R** | 512 mặc định | **Hỗ trợ 384** (`dataset.img_size`), thêm validate trong config |
| **Output** | `.txt` traj + `.ply` point cloud + keyframes | Thêm `.splat` (binary), giữ `.ply`, thêm telemetry GS ở stdout |
| **Loop closure / reloc** | Retrieval + relocalization | Giữ nguyên; thêm publish `pose_update` sang GS để re-anchor |
| **Multiprocessing** | `viz` process + shared-memory tensors | Thêm **GS worker mode**: `process` hoặc `thread`; khi `--no-viz` có thể **tắt share_memory_()** để ổn định WSL2 |
| **Chống OOM** | Không có guard riêng cho mapping | Thêm: max gaussians, prune định kỳ, heavy prune, VRAM guard/resume, downsample GS input, queue bounded |
| **Chất lượng GS** | N/A | Sửa **opacity-logit** pipeline, scale init/clamp, quality telemetry (alpha/scale quantiles) |
| **Tối ưu train-time GS** | N/A | Thêm **frustum culling** để chỉ train Gaussian nằm trong FOV, có `active_cap` + thống kê active/culled |

---

## 2) Module mới / file mới (so với gốc)

- **3DGS mapping**
  - `mast3r_slam/gaussian_mapper.py`: worker nhận keyframe/pose_update, seed gaussians, prune, optimize render-loss với `gsplat.rasterization`, export.
  - `mast3r_slam/gaussian_state.py`: shared state counters/metrics (num_gaussians, loss, alpha/scale quantiles…).
  - `mast3r_slam/gaussian_export.py`: export `.splat` **binary** + `.ply`.

- **Config presets**
  - `config/gaussian_4060.yaml`: preset 4060 (balanced).
  - `config/gaussian_4060_stable.yaml`: preset “sống trước” (WSL2), downsample mạnh, ít bước optimize.
  - `config/gaussian_4060_sharp.yaml`: preset chất lượng (tốn compute/memory hơn).

---

## 3) Tích hợp vào pipeline SLAM (thay đổi chính)

### 3.1 `main.py`

- **CLI mới**
  - `--gs-enable`
  - `--gs-export-format {splat,ply}`

- **Spawn GS worker**
  - Đọc `gaussian_mapping.worker_mode`:
    - `process`: `mp.Process` + `manager.Queue`
    - `thread`: `threading.Thread` + `queue.Queue`

- **Keyframe-only GS updates**
  - Chỉ enqueue khi **thêm keyframe** (INIT và mỗi lần `add_new_kf`).
  - Payload có thể **downsample** theo `gaussian_mapping.input_downsample` (giảm RAM/queue).

- **Pose-correction sync**
  - Sau `solve_GN_*`, publish message `pose_update` chứa `T_WC` dạng **SE3 4×4** (`as_SE3(...).matrix()`).

- **Guard VRAM**
  - Dựa trên `torch.cuda.memory_allocated()` so với `memory_guard_gb` và `memory_resume_gb`:
    - gửi `allow_new_gaussians: false`
    - gửi `heavy_prune`
    - resume khi thấp hơn ngưỡng.

- **No-viz WSL2 stability**
  - Khi `--no-viz`: `share_memory=False` để **không gọi** `share_memory_()` trên tensor state/keyframes.

- **Telemetry cuối run**
  - In:
    - `[GS][summary]` (gaussian count, queue drops, prune/memory guard counters)
    - `[GS][train]` (train steps, prune events, last loss)
    - `[GS][quality]` (alpha/scale quantiles)

### 3.2 `mast3r_slam/frame.py`

- Thêm `share_memory` flag cho `SharedStates`/`SharedKeyframes`.
- Thêm `dataset.keyframe_buffer` để giảm pre-allocation.
- Thêm counters cho GS: `gs_queue_drops`, `gs_heavy_prune_requests`, `gs_memory_guard_triggers`, …

---

## 4) 3DGS mapping: thay đổi chất lượng quan trọng

### 4.1 Opacity pipeline (fix haze / blur)

- **Trước**: `C` (0..1) được dùng như opacity nhưng lại render bằng `sigmoid(opacity)` → alpha bị kéo về ~0.5 gây “mờ/đục”.
- **Sau**: lưu `opacities` là **logits**:
  - init: `opacity_logit = logit(clamp(C))`
  - render/prune/export: `alpha = sigmoid(opacity_logit)`

### 4.2 Scale tuning

- **Trước**: `scale_init = 0.01` (quá to → bông/mờ).
- **Sau**: đưa vào config:
  - `scale_init`, `scale_min`, `scale_max`
  - clamp scale khi render/train.

### 4.3 Export `.splat` cho viewer

- Export `.splat` theo binary layout 32 bytes / Gaussian:
  - pos (3×float32) + scale (3×float32) + RGBA (4×uint8) + quat (4×uint8)
- Alpha export dùng `sigmoid(opacity_logit)`.

### 4.4 Frustum culling (giảm compute + ổn định chất lượng)

- **Mục tiêu**: chỉ optimize các Gaussian đang nằm trong camera frustum ở keyframe mới nhất, thay vì train toàn bộ map mỗi bước.
- **Cấu hình**: `gaussian_mapping.frustum_culling` trong `config/base.yaml`:
  - `enabled`, `near`, `far`, `pixel_margin`
  - `active_cap` (giới hạn số Gaussian active theo top-opacity)
  - `stale_steps`, `soft_prune_alpha` (đánh dấu candidate cho soft prune khi lâu không nhìn thấy + alpha thấp)
- **Hiệu quả runtime**:
  - giảm số tham số được đưa vào optimizer/rasterizer mỗi vòng train
  - giảm biến động VRAM khi map tăng lớn
  - giữ ưu tiên tối ưu vùng đang quan sát thay vì vùng ngoài khung nhìn
- **Telemetry liên quan** (`[GS][quality]`):
  - `active_gaussians`
  - `culled_gaussians`
  - `soft_prune_candidates`

---

## 5) Tối ưu phần cứng / WSL2 đã triển khai

- **Giảm VRAM**
  - `dataset.img_size: 384`
  - `keyframe_buffer` giảm pre-alloc GPU
  - `max_gaussians` cap
  - `input_downsample` giảm seed + giảm payload queue
  - `mixed_precision: fp16`

- **Giảm áp lực RAM/IPC**
  - `queue_size` nhỏ + `put_nowait`
  - `worker_mode: thread` (tránh spawn GPU process trên WSL2)
  - `--no-viz` → `share_memory=False` (tránh shm trên WSL2)

- **Chống OOM**
  - prune định kỳ (`prune_every_n_keyframes`, `prune_opacity_threshold`)
  - heavy prune khi memory guard
  - stop/resume thêm Gaussian khi vượt/ngắt guard.

---

## 6) Profile configs (gợi ý dùng)

- **Balanced**: `config/gaussian_4060.yaml`
- **Stable (WSL2)**: `config/gaussian_4060_stable.yaml`
  - `worker_mode: thread`, `subsample: 2`, `input_downsample: 4`, ít gaussians, ít steps.
- **Sharp**: `config/gaussian_4060_sharp.yaml`
  - `input_downsample: 1`, nhiều steps, cache lớn.

---

## 7) Checklist audit nhanh (cho agent khác/cho bạn)

### A. Tích hợp & runtime

- [ ] `pip install gsplat` trong env chạy
- [ ] Chạy được `python main.py ... --no-viz` không crash ngay lập tức
- [ ] Có output `.ply` và `.splat` trong `logs/<save-as>/`
- [ ] Có in `[GS][summary]`, `[GS][train]`, `[GS][quality]` khi kết thúc

### B. Đúng thiết kế “keyframe-only”

- [ ] Không enqueue GS ở frame thường (chỉ khi add keyframe)
- [ ] `pose_update` được publish sau GN solve

### C. Chống OOM

- [ ] `max_gaussians` hợp lý
- [ ] prune định kỳ hoạt động (`prune_events` tăng)
- [ ] memory guard có trigger khi VRAM cao (`memory_guard_triggers` tăng)

### D. Chất lượng `.splat`

- [ ] Alpha không bị haze: `alpha_p50` thấp hơn (không quanh 0.5 toàn bộ)
- [ ] Scale không quá lớn: `scale_p90` không vượt quá `scale_max`
- [ ] `.splat` mở được trong SuperSplat

### E. Frustum culling hoạt động

- [ ] `gaussian_mapping.frustum_culling.enabled: True`
- [ ] `active_gaussians` nhỏ hơn đáng kể so với `num_gaussians` khi scene lớn
- [ ] `culled_gaussians` tăng/giảm theo góc nhìn camera
- [ ] `soft_prune_candidates` tăng khi có nhiều Gaussian lâu không còn trong FOV

### F. WSL2 ổn định

- [ ] Khi `--no-viz`: `share_memory=False` đang bật (xem `main.py`)
- [ ] Dùng `worker_mode: thread` nếu process gây disconnect
- [ ] Nếu vẫn disconnect: thử `dataset.img_size: 224` và tắt GS để khoanh vùng

---

## 8) Lệnh chạy tham khảo

### Tạo clip benchmark ngắn (300 frames)

File đã có sẵn: `IMG_2520_short.mp4`.

### Chạy headless

```bash
# Balanced
python main.py --dataset IMG_2520_short.mp4 --config config/gaussian_4060.yaml --no-viz --save-as gs_balanced

# Stable WSL2
python main.py --dataset IMG_2520_short.mp4 --config config/gaussian_4060_stable.yaml --no-viz --save-as gs_stable

# Sharp
python main.py --dataset IMG_2520_short.mp4 --config config/gaussian_4060_sharp.yaml --no-viz --save-as gs_sharp
```

---

## 9) Ghi chú hạn chế hiện tại

- Intrinsics `K` trong GS training hiện là prior pinhole nếu không truyền K thật.
- Training hiện thiên về incremental single-view (cache ngắn), chưa phải full offline multi-view 3DGS.
- WSL2 có thể disconnect do giới hạn memory/driver; thread mode + no-shm giúp giảm rủi ro nhưng không đảm bảo tuyệt đối.

