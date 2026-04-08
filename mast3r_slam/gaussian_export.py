from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement


def save_splat(path, means, scales, quats, opacities, colors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez_compressed(
            f,
            means=np.asarray(means, dtype=np.float32),
            scales=np.asarray(scales, dtype=np.float32),
            quats=np.asarray(quats, dtype=np.float32),
            opacities=np.asarray(opacities, dtype=np.float32),
            colors=np.asarray(colors, dtype=np.float32),
        )


def save_gaussian_ply(path, means, colors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(means, dtype=np.float32)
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
