from __future__ import annotations

import torch
import struct
import numpy as np

from pathlib import Path

from orb.io.render import ViewSet
from orb.io.shell import SKY_SHELL
from orb.io.pointcloud import PointCloudKind, select_points, shelled_distance

from orb.types.rig import Rig
from orb.types.output import OrbOutput

PINHOLE = 1


def export_to_colmap(
    out: OrbOutput,
    path: str | Path,
    views: ViewSet | None = None,
    pointcloud: PointCloudKind = "geometry",
    budget: int | None = None,
    *,
    sky_shell: float | None = SKY_SHELL,
) -> Path:
    views = views or ViewSet()
    root = Path(path) / "colmap" / "0"
    root.mkdir(parents=True, exist_ok=True)
    rig = views.rig()
    size = views.resolve_size(out.width)
    write_cameras(root / "cameras.bin", rig, size)
    write_images(root / "images.bin", rig)
    distance = shelled_distance(out, pointcloud, sky_shell)
    selection = select_points(out, pointcloud, budget, distance)
    write_points(root / "points3D.bin", out.rays()[selection] * distance[selection][:, None], out.rgb[selection])
    return root


def write_cameras(path: Path, rig: Rig, size: int) -> None:
    k = rig.intrinsics[0].cpu().numpy() * size
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", 1))
        handle.write(struct.pack("<iiQQ", 1, PINHOLE, size, size))
        handle.write(struct.pack("<dddd", float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])))


def write_images(path: Path, rig: Rig) -> None:
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(rig)))
        for index in range(len(rig)):
            rotation = rig.extrinsics[index, :3, :3].cpu().numpy().astype(np.float64)
            translation = rig.extrinsics[index, :3, 3].cpu().numpy().astype(np.float64)
            handle.write(struct.pack("<i", index + 1))
            handle.write(struct.pack("<dddd", *rotation_to_quaternion(rotation)))
            handle.write(struct.pack("<ddd", *translation))
            handle.write(struct.pack("<i", 1))
            handle.write(f"{index:03d}.jpg".encode() + b"\x00")
            handle.write(struct.pack("<Q", 0))


def write_points(path: Path, points: torch.Tensor, colors: torch.Tensor) -> None:
    xyz = points.reshape(-1, 3).double().cpu().numpy()
    rgb = (colors.reshape(-1, 3).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    layout = [("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track", "<u8")]
    record = np.empty(len(xyz), dtype=layout)
    record["id"] = np.arange(1, len(xyz) + 1)
    record["xyz"], record["rgb"], record["error"], record["track"] = xyz, rgb, -1.0, 0
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(xyz)))
        handle.write(record.tobytes())


def rotation_to_quaternion(r: np.ndarray) -> tuple[float, float, float, float]:
    rxx, ryx, rzx, rxy, ryy, rzy, rxz, ryz, rzz = r.flat
    k = np.array([
        [rxx - ryy - rzz, 0, 0, 0],
        [ryx + rxy, ryy - rxx - rzz, 0, 0],
        [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0],
        [ryz - rzy, rzx - rxz, rxy - ryx, rxx + ryy + rzz],
    ]) / 3.0
    eigenvalues, eigenvectors = np.linalg.eigh(k)
    q = eigenvectors[[3, 0, 1, 2], np.argmax(eigenvalues)]
    if q[0] < 0: q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])
