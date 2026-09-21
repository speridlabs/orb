from __future__ import annotations

import torch
import numpy as np
from pathlib import Path
from typing import Literal
import torch.nn.functional as F
from orb.types.output import OrbOutput
from orb.errors import SkyShellRequiredError
from orb.io.shell import SKY_SHELL, sky_radius, with_sky


EDGE_RTOL = 0.1
PointCloudKind = Literal["full", "geometry", "sky", "full_no_edge", "geometry_no_edge"]


def export_pointcloud(
    out: OrbOutput, path: Path, kind: PointCloudKind = "geometry", budget: int | None = None, *,
    sky_shell: float | None = SKY_SHELL,
) -> int:
    header, records = pointcloud_ply(out, kind, budget, sky_shell)
    write_ply_file(path, header, records)
    return len(records)


def pointcloud_ply(
    out: OrbOutput, kind: PointCloudKind, budget: int | None, sky_shell: float | None
) -> tuple[bytes, np.ndarray]:
    distance = shelled_distance(out, kind, sky_shell)
    selection = select_points(out, kind, budget, distance)
    points = out.rays()[selection] * distance[selection][:, None]
    return ply(points, out.rgb[selection], out.normal[selection])


def point_selection(out: OrbOutput, kind: PointCloudKind, distance: torch.Tensor | None = None) -> torch.Tensor:
    distance = out.distance if distance is None else distance
    match kind:
        case "full": return out.mask | out.sky_mask
        case "geometry": return out.mask
        case "sky": return out.sky_mask
        case "full_no_edge": return (out.mask | out.sky_mask) & ~depth_edges(distance)
        case "geometry_no_edge": return out.mask & ~depth_edges(distance)


def needs_sky(kind: PointCloudKind) -> bool:
    return kind in ("full", "sky", "full_no_edge")


def shelled_distance(out: OrbOutput, kind: PointCloudKind, sky_shell: float | None) -> torch.Tensor:
    if sky_shell is None:
        if needs_sky(kind): raise SkyShellRequiredError(kind)
        return out.distance
    return with_sky(out, sky_radius(out, sky_shell))


def depth_edges(distance: torch.Tensor, rtol: float = EDGE_RTOL) -> torch.Tensor:
    padded = torch.cat([distance[:, -1:], distance, distance[:, :1]], dim=1)[None, None]
    high = F.max_pool2d(padded, 3, stride=1, padding=(1, 0))[0, 0]
    low = -F.max_pool2d(-padded, 3, stride=1, padding=(1, 0))[0, 0]
    return (high - low) / distance.clamp_min(1e-6) > rtol


def select_points(
    out: OrbOutput, kind: PointCloudKind, budget: int | None, distance: torch.Tensor | None = None, seed: int = 0
) -> torch.Tensor:
    selection = point_selection(out, kind, distance)
    if budget is None or int(selection.sum()) <= budget: return selection
    index = torch.nonzero(selection.reshape(-1)).squeeze(1)
    generator = torch.Generator(device=index.device).manual_seed(seed)
    keep = index[torch.randperm(index.numel(), generator=generator, device=index.device)[:budget]]
    kept = torch.zeros_like(selection.reshape(-1))
    kept[keep] = True
    return kept.reshape(selection.shape)


def ply(points: torch.Tensor, colors: torch.Tensor, normals: torch.Tensor | None = None) -> tuple[bytes, np.ndarray]:
    columns = [_raw_bytes(points.reshape(-1, 3).float())]
    fields = ["float x", "float y", "float z"]
    if normals is not None:
        columns.append(_raw_bytes(normals.reshape(-1, 3).float()))
        fields += ["float nx", "float ny", "float nz"]
    columns.append((colors.reshape(-1, 3).clamp(0, 1) * 255).round().to(torch.uint8))
    fields += ["uchar red", "uchar green", "uchar blue"]
    records = torch.cat(columns, dim=1).numpy(force=True)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(records)}"]
    header += [f"property {field}" for field in fields] + ["end_header", ""]
    return "\n".join(header).encode("ascii"), records


def write_ply(path: Path, points: torch.Tensor, colors: torch.Tensor, normals: torch.Tensor | None = None) -> int:
    header, records = ply(points, colors, normals)
    write_ply_file(path, header, records)
    return len(records)


def write_ply_file(path: Path, header: bytes, records: np.ndarray) -> None:
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(records)


def _raw_bytes(values: torch.Tensor) -> torch.Tensor:
    return values.contiguous().view(torch.uint8)
