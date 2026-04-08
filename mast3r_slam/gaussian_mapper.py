import contextlib
import pathlib
import queue
import time
import numpy as np
import torch

from mast3r_slam.gaussian_export import save_gaussian_ply, save_splat


def _to_numpy(t):
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    if torch.is_tensor(t):
        return t.detach().cpu().numpy()
    return np.asarray(t)


class GaussianMapper:
    def __init__(self, cfg, state_dict):
        self.cfg = cfg
        self.state = state_dict
        self.means = np.zeros((0, 3), dtype=np.float32)
        self.colors = np.zeros((0, 3), dtype=np.float32)
        self.opacities = np.zeros((0, 1), dtype=np.float32)
        self.scales = np.zeros((0, 3), dtype=np.float32)
        self.quats = np.zeros((0, 4), dtype=np.float32)
        self.last_pruned_kf = -1
        self.last_kf_id = -1
        self.gsplat_available = False
        with contextlib.suppress(Exception):
            import gsplat  # noqa: F401

            self.gsplat_available = True

    def _prune(self, opacity_threshold):
        if self.opacities.shape[0] == 0:
            return
        keep = self.opacities[:, 0] >= opacity_threshold
        self.means = self.means[keep]
        self.colors = self.colors[keep]
        self.opacities = self.opacities[keep]
        self.scales = self.scales[keep]
        self.quats = self.quats[keep]

    def _heavy_prune(self):
        # Heavy prune keeps only high-opacity half.
        if self.opacities.shape[0] == 0:
            return
        quantile = np.quantile(self.opacities[:, 0], 0.5)
        self._prune(max(self.cfg["prune_opacity_threshold"], float(quantile)))

    def _append_keyframe(self, msg):
        kf_id = int(msg["keyframe_id"])
        if kf_id <= self.last_kf_id:
            return
        self.last_kf_id = kf_id
        X = _to_numpy(msg["X_canon"]).reshape(-1, 3)
        C = _to_numpy(msg["C"]).reshape(-1, 1)
        rgb = _to_numpy(msg["uimg"]).reshape(-1, 3).astype(np.float32)
        valid = C[:, 0] > 0
        if np.count_nonzero(valid) == 0:
            return
        X = X[valid]
        C = C[valid]
        rgb = rgb[valid]
        free_slots = max(self.cfg["max_gaussians"] - self.means.shape[0], 0)
        if free_slots <= 0:
            return
        take_n = min(free_slots, X.shape[0])
        if take_n < X.shape[0]:
            # Favor higher confidence points under memory pressure.
            sel = np.argsort(C[:, 0])[-take_n:]
            X, C, rgb = X[sel], C[sel], rgb[sel]
        self.means = np.concatenate([self.means, X], axis=0)
        self.colors = np.concatenate([self.colors, rgb], axis=0)
        self.opacities = np.concatenate(
            [self.opacities, np.clip(C, 0.0, 1.0).astype(np.float32)], axis=0
        )
        self.scales = np.concatenate(
            [self.scales, np.full((X.shape[0], 3), 0.01, dtype=np.float32)], axis=0
        )
        q = np.zeros((X.shape[0], 4), dtype=np.float32)
        q[:, 0] = 1.0
        self.quats = np.concatenate([self.quats, q], axis=0)

        prune_every = int(self.cfg["prune_every_n_keyframes"])
        if prune_every > 0 and (kf_id % prune_every == 0) and kf_id != self.last_pruned_kf:
            self._prune(float(self.cfg["prune_opacity_threshold"]))
            self.last_pruned_kf = kf_id

    def _export(self, out_path, export_format):
        if export_format == "ply":
            save_gaussian_ply(out_path, self.means, self.colors)
            return
        save_splat(out_path, self.means, self.scales, self.quats, self.opacities, self.colors)

    def loop(self, task_queue):
        while True:
            try:
                msg = task_queue.get(timeout=0.05)
            except queue.Empty:
                msg = None

            if msg is None:
                continue
            typ = msg.get("type")
            if typ == "shutdown":
                return
            if typ == "heavy_prune":
                self._heavy_prune()
            elif typ == "keyframe":
                self._append_keyframe(msg)
            elif typ == "export":
                self._export(pathlib.Path(msg["path"]), msg["format"])

            self.state["num_gaussians"].value = int(self.means.shape[0])
            self.state["mapper_alive"].value = 1


def run_gaussian_mapper(cfg, task_queue, shared_state):
    mapper = GaussianMapper(cfg, shared_state)
    with torch.no_grad():
        # Keep mapper ops lightweight; AMP scope reserved for gsplat steps.
        if cfg["mixed_precision"] == "fp16" and torch.cuda.is_available():
            amp_ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            amp_ctx = contextlib.nullcontext()
        with amp_ctx:
            mapper.loop(task_queue)
    shared_state["mapper_alive"].value = 0
    time.sleep(0.05)
