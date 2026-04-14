from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def save_splat(path, means, scales, quats, opacities, colors):
    """
    Export binary .splat format used by common Gaussian Splat viewers.

    Layout per gaussian (32 bytes):
      - position: float32 x3
      - scale: float32 x3
      - color+alpha: uint8 x4
      - quaternion: uint8 x4
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    means = np.asarray(means, dtype=np.float32).reshape(-1, 3)
    scales = np.asarray(scales, dtype=np.float32).reshape(-1, 3)
    quats = np.asarray(quats, dtype=np.float32).reshape(-1, 4)
    opacities = np.asarray(opacities, dtype=np.float32).reshape(-1, 1)
    colors = np.asarray(colors, dtype=np.float32).reshape(-1, 3)

    n = min(len(means), len(scales), len(quats), len(opacities), len(colors))
    if n == 0:
        path.write_bytes(b"")
        return
    means = means[:n]
    scales = scales[:n]
    quats = quats[:n]
    opacities = opacities[:n]
    colors = colors[:n]

    # Keep only finite rows.
    finite = (
        np.isfinite(means).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(opacities).all(axis=1)
        & np.isfinite(colors).all(axis=1)
    )
    means = means[finite]
    scales = scales[finite]
    quats = quats[finite]
    opacities = opacities[finite]
    colors = colors[finite]

    # Convert color/opacity to RGBA uint8.
    rgb_u8 = (np.clip(colors, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    alpha = _sigmoid(opacities[:, 0])  # opacities are often stored as logits
    a_u8 = (np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[:, None]
    rgba_u8 = np.concatenate([rgb_u8, a_u8], axis=1)

    # Normalize quaternion and pack to uint8.
    qnorm = np.linalg.norm(quats, axis=1, keepdims=True)
    qnorm = np.maximum(qnorm, 1e-8)
    quats = quats / qnorm
    quat_u8 = np.clip(quats * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)

    with open(path, "wb") as f:
        for i in range(means.shape[0]):
            f.write(means[i].astype(np.float32).tobytes())
            f.write(scales[i].astype(np.float32).tobytes())
            f.write(rgba_u8[i].tobytes())
            f.write(quat_u8[i].tobytes())


def save_gaussian_ply(path, means, colors, scales=None, quats=None, opacities=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(means, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
    n = min(len(points), len(colors))
    if n == 0:
        PlyData([PlyElement.describe(np.empty(0, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")]), "vertex")], text=False).write(path)
        return

    points = points[:n]
    colors = colors[:n]

    if scales is None or quats is None or opacities is None:
        rgb = (np.clip(colors, 0.0, 1.0) * 255).astype(np.uint8)
        pcd = np.empty(
            len(points),
            dtype=[
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ],
        )
        pcd["x"], pcd["y"], pcd["z"] = points.T
        pcd["red"], pcd["green"], pcd["blue"] = rgb.T
        PlyData([PlyElement.describe(pcd, "vertex")], text=False).write(path)
        return

    scales = np.asarray(scales, dtype=np.float32).reshape(-1, 3)[:n]
    quats = np.asarray(quats, dtype=np.float32).reshape(-1, 4)[:n]
    opacities = np.asarray(opacities, dtype=np.float32).reshape(-1, 1)[:n]

    finite = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(colors).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(opacities).all(axis=1)
    )
    points = points[finite]
    colors = colors[finite]
    scales = scales[finite]
    quats = quats[finite]
    opacities = opacities[finite]

    if len(points) == 0:
        PlyData([PlyElement.describe(np.empty(0, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")]), "vertex")], text=False).write(path)
        return

    qnorm = np.linalg.norm(quats, axis=1, keepdims=True)
    qnorm = np.maximum(qnorm, 1e-8)
    quats = quats / qnorm

    # Splatter-compatible Gaussian PLY fields.
    gaussian = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("f_dc_0", "f4"),
            ("f_dc_1", "f4"),
            ("f_dc_2", "f4"),
            ("opacity", "f4"),
            ("scale_0", "f4"),
            ("scale_1", "f4"),
            ("scale_2", "f4"),
            ("rot_0", "f4"),
            ("rot_1", "f4"),
            ("rot_2", "f4"),
            ("rot_3", "f4"),
        ],
    )
    gaussian["x"], gaussian["y"], gaussian["z"] = points.T
    gaussian["f_dc_0"], gaussian["f_dc_1"], gaussian["f_dc_2"] = colors.T
    gaussian["opacity"] = opacities[:, 0]
    gaussian["scale_0"], gaussian["scale_1"], gaussian["scale_2"] = scales.T
    gaussian["rot_0"], gaussian["rot_1"], gaussian["rot_2"], gaussian["rot_3"] = quats.T
    PlyData([PlyElement.describe(gaussian, "vertex")], text=False).write(path)
