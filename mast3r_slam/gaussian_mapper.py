import contextlib
import pathlib
import queue
import time
import numpy as np
import torch

from mast3r_slam.gaussian_export import save_gaussian_ply, save_splat

try:
    # Explicit gsplat import for rasterization/training backend.
    from gsplat import rasterization as gsplat_rasterization  # type: ignore
except Exception:
    gsplat_rasterization = None


def _to_numpy(t):
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    if torch.is_tensor(t):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _logit(x, eps=1e-4):
    x = torch.clamp(x, eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


class GaussianMapper:
    def __init__(self, cfg, state_dict):
        self.cfg = cfg
        self.state = state_dict
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if (cfg["mixed_precision"] == "fp16" and self.device == "cuda") else torch.float32
        self.means = torch.empty((0, 3), device=self.device, dtype=torch.float32)
        self.colors = torch.empty((0, 3), device=self.device, dtype=self.dtype)
        self.opacities = torch.empty((0, 1), device=self.device, dtype=self.dtype)
        self.scales = torch.empty((0, 3), device=self.device, dtype=self.dtype)
        self.quats = torch.empty((0, 4), device=self.device, dtype=self.dtype)
        self.last_pruned_kf = -1
        self.last_kf_id = -1
        self.kf_cache = {}
        self.kf_poses = {}
        self.gs_rasterization = gsplat_rasterization
        self.allow_new_gaussians = True
        self.gsplat_available = self.gs_rasterization is not None
        self.lr_means = float(cfg.get("lr_means", 1e-3))
        self.lr_feat = float(cfg.get("lr_feat", 1e-3))
        self.optim_steps_per_kf = int(cfg.get("optim_steps_per_kf", 5))
        self.max_kf_cache = int(cfg.get("max_kf_cache", 8))
        self.owner_kf = torch.empty((0,), device=self.device, dtype=torch.long)
        self.scale_init = float(cfg.get("scale_init", 0.002))
        self.scale_min = float(cfg.get("scale_min", 1e-4))
        self.scale_max = float(cfg.get("scale_max", 0.05))

    def _transform_points(self, T, X):
        if T.ndim == 3:
            T = T[0]
        # Keep world points in float32 to avoid assignment dtype mismatch.
        X = X.to(torch.float32)
        R = T[:3, :3].to(torch.float32)
        t = T[:3, 3].to(torch.float32)
        return (X @ R.transpose(0, 1)) + t

    def _prune(self, opacity_threshold):
        if self.opacities.numel() == 0:
            return
        alpha = torch.sigmoid(self.opacities[:, 0].float())
        keep = alpha >= opacity_threshold
        self.means = self.means[keep]
        self.colors = self.colors[keep]
        self.opacities = self.opacities[keep]
        self.scales = self.scales[keep]
        self.quats = self.quats[keep]
        self.owner_kf = self.owner_kf[keep]
        self.state["prune_events"].value += 1

    def _heavy_prune(self):
        # Heavy prune keeps only high-opacity half.
        if self.opacities.numel() == 0:
            return
        alpha = torch.sigmoid(self.opacities[:, 0].float())
        quantile = float(torch.quantile(alpha, 0.5).item())
        self._prune(max(self.cfg["prune_opacity_threshold"], quantile))

    def _update_quality_stats(self):
        if self.opacities.numel() == 0:
            self.state["alpha_p50"].value = 0.0
            self.state["alpha_p90"].value = 0.0
            self.state["scale_p50"].value = 0.0
            self.state["scale_p90"].value = 0.0
            return
        alpha = torch.sigmoid(self.opacities[:, 0].float())
        scale_mag = torch.mean(torch.clamp(self.scales.float(), self.scale_min, self.scale_max), dim=1)
        self.state["alpha_p50"].value = float(torch.quantile(alpha, 0.5).item())
        self.state["alpha_p90"].value = float(torch.quantile(alpha, 0.9).item())
        self.state["scale_p50"].value = float(torch.quantile(scale_mag, 0.5).item())
        self.state["scale_p90"].value = float(torch.quantile(scale_mag, 0.9).item())

    def _build_intrinsics(self, h, w):
        # Weak-prior pinhole for raster training if calibrated K is unavailable.
        f = float(max(h, w))
        K = torch.tensor(
            [[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]],
            device=self.device,
            dtype=torch.float32,
        )
        return K

    def _train_latest(self):
        if (
            (not self.gsplat_available)
            or self.gs_rasterization is None
            or self.means.shape[0] == 0
            or len(self.kf_cache) == 0
        ):
            return
        latest_kf = sorted(self.kf_cache.keys())[-1]
        sample = self.kf_cache[latest_kf]
        img = sample["img"].to(self.device, dtype=self.dtype)
        h, w = img.shape[0], img.shape[1]
        T_WC = sample["T_WC"].to(self.device, dtype=torch.float32)
        viewmat = torch.linalg.inv(T_WC).unsqueeze(0)
        K = self._build_intrinsics(h, w).unsqueeze(0)

        means = torch.nn.Parameter(self.means)
        colors = torch.nn.Parameter(self.colors)
        opacities = torch.nn.Parameter(self.opacities)
        scales = torch.nn.Parameter(self.scales)
        quats = torch.nn.Parameter(self.quats)
        optimizer = torch.optim.Adam(
            [
                {"params": [means], "lr": self.lr_means},
                {"params": [colors, opacities, scales, quats], "lr": self.lr_feat},
            ]
        )

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if (self.dtype == torch.float16 and self.device == "cuda")
            else contextlib.nullcontext()
        )
        try:
            for _ in range(self.optim_steps_per_kf):
                optimizer.zero_grad(set_to_none=True)
                with amp_ctx:
                    rgb, _, _ = self.gs_rasterization(
                        means=means,
                        quats=quats,
                        scales=torch.clamp(scales, self.scale_min, self.scale_max),
                        opacities=torch.sigmoid(opacities),
                        colors=torch.clamp(colors, 0.0, 1.0),
                        viewmats=viewmat,
                        Ks=K,
                        width=int(w),
                        height=int(h),
                    )
                    pred = rgb[0]
                    loss = torch.mean(torch.abs(pred - img))
                loss.backward()
                optimizer.step()
                self.state["last_loss"].value = float(loss.detach().float().item())
                self.state["train_steps"].value += 1
        except Exception:
            # Keep SLAM alive if gsplat API/runtime differs across versions.
            return

        self.means = means.detach().float()
        self.colors = torch.clamp(colors.detach(), 0.0, 1.0).to(self.dtype)
        self.opacities = opacities.detach().to(self.dtype)  # stored as logits
        self.scales = torch.clamp(scales.detach(), self.scale_min, self.scale_max).to(self.dtype)
        self.quats = quats.detach().to(self.dtype)

    def _append_keyframe(self, msg):
        kf_id = int(msg["keyframe_id"])
        if kf_id <= self.last_kf_id:
            return
        self.last_kf_id = kf_id
        if not self.allow_new_gaussians:
            return
        X = torch.as_tensor(_to_numpy(msg["X_canon"]).reshape(-1, 3), device=self.device, dtype=torch.float32)
        C = torch.as_tensor(_to_numpy(msg["C"]).reshape(-1, 1), device=self.device, dtype=self.dtype)
        rgb = torch.as_tensor(
            _to_numpy(msg["uimg"]).reshape(-1, 3).astype(np.float32),
            device=self.device,
            dtype=self.dtype,
        )
        valid = C[:, 0] > 0
        if int(valid.sum().item()) == 0:
            return
        X = X[valid]
        C = C[valid]
        rgb = rgb[valid]
        free_slots = max(int(self.cfg["max_gaussians"]) - int(self.means.shape[0]), 0)
        if free_slots <= 0:
            return
        take_n = min(free_slots, int(X.shape[0]))
        if take_n < int(X.shape[0]):
            # Favor higher confidence points under memory pressure.
            sel = torch.topk(C[:, 0].float(), k=take_n).indices
            X, C, rgb = X[sel], C[sel], rgb[sel]
        self.means = torch.cat([self.means, X], dim=0)
        self.colors = torch.cat([self.colors, rgb], dim=0)
        C_prob = torch.clamp(C.float(), 1e-4, 1.0 - 1e-4)
        opacity_logits = _logit(C_prob).to(self.dtype)
        self.opacities = torch.cat([self.opacities, opacity_logits], dim=0)
        self.scales = torch.cat(
            [self.scales, torch.full((X.shape[0], 3), self.scale_init, device=self.device, dtype=self.dtype)],
            dim=0,
        )
        q = torch.zeros((X.shape[0], 4), device=self.device, dtype=self.dtype)
        q[:, 0] = 1.0
        self.quats = torch.cat([self.quats, q], dim=0)
        T_WC = torch.as_tensor(_to_numpy(msg["T_WC"]), device=self.device, dtype=torch.float32)
        X_world = self._transform_points(T_WC, X)
        self.means[-X.shape[0] :] = X_world
        self.owner_kf = torch.cat(
            [self.owner_kf, torch.full((X.shape[0],), kf_id, device=self.device, dtype=torch.long)],
            dim=0,
        )
        self.kf_cache[kf_id] = {
            "img": torch.as_tensor(_to_numpy(msg["uimg"]), device="cpu", dtype=torch.float32),
            "T_WC": torch.as_tensor(_to_numpy(msg["T_WC"]), device="cpu", dtype=torch.float32),
        }
        self.kf_poses[kf_id] = self.kf_cache[kf_id]["T_WC"]
        while len(self.kf_cache) > self.max_kf_cache:
            old = sorted(self.kf_cache.keys())[0]
            self.kf_cache.pop(old, None)

        prune_every = int(self.cfg["prune_every_n_keyframes"])
        if prune_every > 0 and (kf_id % prune_every == 0) and kf_id != self.last_pruned_kf:
            self._prune(float(self.cfg["prune_opacity_threshold"]))
            self.last_pruned_kf = kf_id
        self._train_latest()

    def _update_poses(self, msg):
        ids = msg.get("keyframe_ids", [])
        mats = msg.get("T_WC", [])
        for idx, T in zip(ids, mats):
            kid = int(idx)
            T_new_cpu = torch.as_tensor(_to_numpy(T), device="cpu", dtype=torch.float32)
            if kid in self.kf_poses:
                T_old = self.kf_poses[kid].to(self.device, dtype=torch.float32)
                T_new = T_new_cpu.to(self.device, dtype=torch.float32)
                delta = T_new @ torch.linalg.inv(T_old)
                owned = self.owner_kf == kid
                if owned.any():
                    self.means[owned] = self._transform_points(delta, self.means[owned])
            self.kf_poses[kid] = T_new_cpu

    def _export(self, out_path, export_format):
        means = self.means.detach().float().cpu().numpy()
        colors = self.colors.detach().float().cpu().numpy()
        opacities = self.opacities.detach().float().cpu().numpy()
        scales = self.scales.detach().float().cpu().numpy()
        quats = self.quats.detach().float().cpu().numpy()
        if export_format == "ply":
            save_gaussian_ply(out_path, means, colors)
            return
        save_splat(out_path, means, scales, quats, opacities, colors)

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
            elif typ == "allow_new_gaussians":
                self.allow_new_gaussians = bool(msg.get("value", True))
            elif typ == "keyframe":
                self._append_keyframe(msg)
            elif typ == "pose_update":
                self._update_poses(msg)
            elif typ == "export":
                self._export(pathlib.Path(msg["path"]), msg["format"])

            self.state["num_gaussians"].value = int(self.means.shape[0])
            self.state["mapper_alive"].value = 1
            self._update_quality_stats()


def run_gaussian_mapper(cfg, task_queue, shared_state):
    if gsplat_rasterization is None:
        raise ImportError(
            "gsplat is required for Gaussian training/rasterization. "
            "Install it via `pip install gsplat`."
        )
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
