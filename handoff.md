---
name: MASt3R-SLAM 3DGS integration
overview: Integrate asynchronous `gsplat` mapping into MASt3R-SLAM while preserving real-time tracking. Keep current point-based tracker/backend for pose estimation, and add a decoupled Gaussian mapping worker for photorealistic, continuous-surface reconstruction and `.ply`/`.splat` export on RTX 4060 8GB.
todos:
  - id: add-gs-config
    content: Add gaussian_mapping config schema/defaults and 4060 preset YAML
    status: completed
  - id: build-async-worker
    content: Implement gaussian mapper process and bounded task queue wiring in main loop
    status: completed
  - id: sync-kf-pose-events
    content: Publish keyframe snapshots and pose-correction events to mapper
    status: completed
  - id: gs-opt-loop
    content: Implement gsplat-based incremental optimize/densify/prune loop
    status: completed
  - id: gs-export
    content: Add .splat and dense .ply export path and hook into evaluate/save flow
    status: completed
  - id: viz-observability
    content: Add optional GS overlay controls and mapper telemetry in visualization
    status: completed
  - id: perf-tune-4060
    content: Tune memory/perf knobs for 8GB VRAM and validate success criteria
    status: in_progress
isProject: false
---

# MASt3R-SLAM + 3DGS (Decoupled Mapping)

## Execution Progress

### Status Snapshot

- Completed: 6 / 7
- In progress: 1 / 7
- Pending: 0 / 7

### Completed Work

- `add-gs-config`
  - Added `gaussian_mapping` schema defaults in [config/base.yaml](/home/sonle/MASt3R-SLAM/config/base.yaml).
  - Added RTX 4060 preset [config/gaussian_4060.yaml](/home/sonle/MASt3R-SLAM/config/gaussian_4060.yaml) with `dataset.img_size: 384`.
  - Added config validation in [mast3r_slam/config.py](/home/sonle/MASt3R-SLAM/mast3r_slam/config.py).

- `build-async-worker`
  - Added async mapper process and queue lifecycle in [main.py](/home/sonle/MASt3R-SLAM/main.py).
  - Added mapper implementation in [mast3r_slam/gaussian_mapper.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_mapper.py).
  - Added shared mapper state in [mast3r_slam/gaussian_state.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_state.py).

- `sync-kf-pose-events`
  - Added keyframe-only publish path and backend pose-update events in [main.py](/home/sonle/MASt3R-SLAM/main.py).
  - Added mapper handler for `pose_update` messages in [mast3r_slam/gaussian_mapper.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_mapper.py).

- `gs-export`
  - Added `.splat`/`.ply` serialization in [mast3r_slam/gaussian_export.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_export.py).
  - Added evaluate wrappers in [mast3r_slam/evaluate.py](/home/sonle/MASt3R-SLAM/mast3r_slam/evaluate.py).
  - Hooked export trigger in [main.py](/home/sonle/MASt3R-SLAM/main.py).

- `viz-observability`
  - Added GS overlay toggle + mapper telemetry panel in [mast3r_slam/visualization.py](/home/sonle/MASt3R-SLAM/mast3r_slam/visualization.py).

### In-Progress Work

- `gs-opt-loop`
  - Completed:
    - gsplat rasterization-based training loop is wired,
    - AMP FP16 path is active when configured,
    - periodic/heavy pruning is integrated,
    - pose-correction re-anchoring is applied to owned Gaussian means,
    - training telemetry (steps, prune events, last loss) is exposed in shutdown logs.

- `perf-tune-4060`
  - Current: memory guard, resume threshold, freeze/unfreeze Gaussian insertion, 384px preset, no-viz GS summary counters, and README no-viz GS instructions are implemented.
  - Remaining:
    - benchmark FPS impact in `--no-viz`,
    - tune `optim_steps_per_kf`, `max_gaussians`, and cache size against quality/latency on your machine.

### Next Actions (Execution Order)

1. Run headless benchmark sweeps with [config/gaussian_4060.yaml](/home/sonle/MASt3R-SLAM/config/gaussian_4060.yaml) and lock tuned defaults.
2. Adjust `optim_steps_per_kf`, `max_gaussians`, and `max_kf_cache` based on measured FPS/VRAM.
3. Freeze final 4060 preset values and mark `perf-tune-4060` as complete.

## Target Architecture

```mermaid
flowchart LR
  mainLoop[MainSLAMLoop] --> tracker[FrameTracker]
  tracker --> keyframes[SharedKeyframes]
  mainLoop --> localOpt[FactorGraphGN]
  keyframes --> poseUpdates[PoseAndPointUpdates]
  poseUpdates --> asyncQueue[GaussianMapQueue]
  asyncQueue --> gsWorker[GaussianMapperProcess]
  gsWorker --> gsState[SharedGaussianState]
  gsState --> viz[VisualizationOverlay]
  gsState --> exporter[GSExportPLYorSplat]
```

- Tracking and relocalization stay unchanged in the latency-critical path.
- New asynchronous mapper consumes keyframe snapshots (pose + RGB + depth/point priors + confidence) and optimizes Gaussian parameters independently.
- Export path adds continuous-surface reconstruction artifact (`.ply` mesh-like dense sample or native `.splat`).
- 3DGS updates are keyframe-only (never on non-keyframe tracking frames).
- MASt3R inference target is reduced to 384px for VRAM stability in GS mode.

## Files To Change

- [main.py](/home/sonle/MASt3R-SLAM/main.py)
  - Add async Gaussian mapper process lifecycle (start/heartbeat/shutdown/join).
  - Add keyframe-to-GS queue publishing only when new keyframes are appended or keyframe poses are corrected.
  - Add CLI/config wiring (`--gs-enable`, `--gs-export-format`, optional `--gs-config`).
  - Add runtime GPU memory guard (`torch.cuda.memory_allocated() > 7.0GB`) to pause densification/new Gaussian insertion and trigger heavy prune command to mapper.
  - Ensure graceful fallback to current behavior if GS disabled.

- [mast3r_slam/frame.py](/home/sonle/MASt3R-SLAM/mast3r_slam/frame.py)
  - Extend shared state with GS task queue metadata and mapper status flags (e.g., last optimized kf index, queue depth, mapper alive, dropped tasks).
  - Add minimal payload helper for mapper input serialization (avoid shipping full tensors where unnecessary).
  - Keep existing `SharedKeyframes` memory layout for tracking unchanged; add read-only snapshot method for mapper-safe extraction.
  - Add keyframe counter hook to trigger periodic prune every 5 keyframes.

- [mast3r_slam/evaluate.py](/home/sonle/MASt3R-SLAM/mast3r_slam/evaluate.py)
  - Add `save_gaussian_reconstruction(...)` and `save_splat(...)` entrypoints.
  - Keep existing `save_reconstruction(...)` as baseline export and add side-by-side GS output option.
  - Add confidence/opacity filtering for export to control noisy floating Gaussians.

- [mast3r_slam/visualization.py](/home/sonle/MASt3R-SLAM/mast3r_slam/visualization.py)
  - Add optional GUI toggles for GS layer visibility and blend mode with point/surfel map.
  - Show mapper health telemetry (queue lag, current iteration, active Gaussian count, VRAM budget status).
  - Keep current shader path default; GS overlay remains optional to protect FPS.

- [mast3r_slam/config.py](/home/sonle/MASt3R-SLAM/mast3r_slam/config.py)
  - Validate and expose new `gaussian_mapping` config subtree.
  - Enforce defaults that fit RTX 4060 8GB budget.

- [config/base.yaml](/home/sonle/MASt3R-SLAM/config/base.yaml)
  - Add `gaussian_mapping` section (enabled flag, queue cadence, max Gaussians, learning rates, pruning schedule, render resolution scale, export format, memory caps, mixed precision policy).
  - Set MASt3R input size to 384 in GS-enabled preset path.

- [requirements.txt](/home/sonle/MASt3R-SLAM/requirements.txt) or [setup.py](/home/sonle/MASt3R-SLAM/setup.py)
  - Add/verify `gsplat` dependency installation path and version constraints compatible with current CUDA/PyTorch.

- [README.md](/home/sonle/MASt3R-SLAM/README.md)
  - Add usage docs for GS mode, hardware caveats for 8GB VRAM, and recommended presets.

## New Files To Add

- [mast3r_slam/gaussian_mapper.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_mapper.py)
  - Dedicated async mapping worker process.
  - Responsibilities:
    - initialize Gaussian map from keyframe point priors;
    - run incremental densify/prune/optimize cycles using `gsplat`;
    - consume pose corrections from SLAM backend and re-anchor affected Gaussians;
    - push lightweight map snapshots for viz/export.
    - periodic pruning: remove Gaussians with opacity `< 0.01` every 5 keyframes;
    - heavy pruning path on memory-pressure events from main process;
    - mixed-precision execution (`torch.autocast` FP16) for neural/render ops where numerically safe.

- [mast3r_slam/gaussian_state.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_state.py)
  - Shared-memory-safe metadata/state container between main process, viz, and exporter.
  - Holds scalar state, file-backed checkpoints, and synchronization primitives.

- [mast3r_slam/gaussian_export.py](/home/sonle/MASt3R-SLAM/mast3r_slam/gaussian_export.py)
  - Serialize GS map to `.splat` (native) and dense sampled `.ply` fallback.

- [config/gaussian_4060.yaml](/home/sonle/MASt3R-SLAM/config/gaussian_4060.yaml)
  - Preset tuned for 8GB VRAM + 16GB RAM with hard OOM defenses (7.0GB guard, keyframe prune cadence, heavy-prune thresholds, FP16 defaults).

## Core Integration Steps

1. **Introduce GS config and dependency gate**
   - Add config schema/defaults and robust startup checks (clear message if `gsplat` unavailable).
   - Keep strict backward compatibility (`gaussian_mapping.enabled: false` default).

2. **Add asynchronous mapper process**
   - Spawn mapper alongside existing visualization process in `main.py`.
   - Add bounded queue with backpressure policy (`drop-oldest` for stale mapping tasks).
  - Enforce worker isolation in a separate process (preferred over thread for CUDA stability with existing multiprocessing).

3. **Define mapper inputs from existing SLAM outputs**
  - From each new keyframe only: `uimg`, `T_WC`, `X_canon`, confidence map, image shape/intrinsics.
   - From backend updates: pose correction events for keyframe IDs to keep Gaussian map globally consistent.

4. **Implement decoupled optimization loop (`gsplat`)**
   - Seed Gaussians from MASt3R point priors.
   - Optimize appearance + geometry asynchronously on latest keyframe window.
  - Use VRAM-aware controls:
    - periodic pruning every 5 keyframes (`opacity < 0.01`);
    - if `torch.cuda.memory_allocated() > 7.0GB`, stop adding new Gaussians and trigger heavy pruning cycle;
    - mixed precision FP16 for neural operations.

5. **Add export and success-criteria checks**
   - Export `.splat` and optional dense sampled `.ply` from Gaussian renderer.
   - Add simple fill-ratio metric (image-space hole coverage before/after GS render) for validation.

6. **Visualization and observability**
   - Add GS overlay toggle and mapper stats panel.
   - Ensure no hard dependency from tracking loop to mapper status.

7. **Benchmark and tune for RTX 4060**
   - Measure tracking FPS impact with GS on/off.
  - Tune queue interval, optimization iterations, and Gaussian cap to keep near-current SLAM real-time behavior.
  - Validate 384px inference mode as default in GS profile and compare quality/perf against 512px baseline.

## Recommended 4060/8GB Initial Preset

- `gaussian_mapping.enabled: true`
- `gaussian_mapping.update_on_keyframes_only: true`
- `gaussian_mapping.max_gaussians: 400k-700k`
- `gaussian_mapping.render_scale: 0.5-0.75`
- `gaussian_mapping.prune_every_n_keyframes: 5`
- `gaussian_mapping.prune_opacity_threshold: 0.01`
- `gaussian_mapping.memory_guard_gb: 7.0`
- `gaussian_mapping.heavy_prune_on_memory_guard: true`
- `gaussian_mapping.queue_size: 4-8`
- `gaussian_mapping.pose_sync_mode: keyframe_only`
- `gaussian_mapping.mixed_precision: fp16`
- `dataset.img_size: 384` (GS preset)

## Risks and Mitigations

- **VRAM overflow on long sequences**: hard cap + prune + chunked optimization windows.
- **Pose drift mismatch between SLAM and GS map**: explicit pose-update event channel from backend to mapper.
- **Main loop slowdown**: bounded queue and non-blocking publish; mapper failures isolated from tracker.
- **Export format mismatch**: implement `.splat` native first, `.ply` as sampled fallback to satisfy downstream tooling.
- **FP16 instability in some steps**: keep critical accumulations/optimizer states in FP32 and gate AMP by module.

## Acceptance Validation

- Run baseline sequence with GS disabled; verify unchanged trajectory and FPS.
- Run GS-enabled sequence; verify:
  - generated `logs/<run>/<seq>.splat` (or GS `.ply` fallback),
  - visibly denser continuous surfaces in previously sparse/void regions,
  - tracking loop FPS regression within acceptable bound (target <=10-20% drop).