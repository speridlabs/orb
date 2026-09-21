from __future__ import annotations

import torch
import numpy as np
import torch.nn.functional as F

from pathlib import Path
from typing import Literal

from orb.errors import ExportNotImplementedError, SkyShellRequiredError

from orb.io.shell import SKY_SHELL, sky_radius, with_sky

from orb.types.output import OrbOutput

PointCloudKind = Literal["full", "geometry", "sky", "full_no_edge", "geometry_no_edge", "hole_free"]
EDGE_RTOL = 0.1


def point_selection(out: OrbOutput, kind: PointCloudKind, distance: torch.Tensor | None = None) -> torch.Tensor:
    distance = out.distance if distance is None else distance
    match kind:
        case "full": return out.mask | out.sky_mask
        case "geometry": return out.mask
        case "sky": return out.sky_mask
        case "full_no_edge": return (out.mask | out.sky_mask) & ~depth_edges(distance)
        case "geometry_no_edge": return out.mask & ~depth_edges(distance)
        case "hole_free": raise ExportNotImplementedError("hole_free")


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


def write_ply(path: Path, points: torch.Tensor, colors: torch.Tensor, normals: torch.Tensor | None = None) -> int:
    xyz = points.reshape(-1, 3).float().cpu().numpy()
    rgb = (colors.reshape(-1, 3).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if normals is not None: fields += [("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    record = np.empty(len(xyz), dtype=fields)
    record["x"], record["y"], record["z"] = xyz.T
    if normals is not None: record["nx"], record["ny"], record["nz"] = normals.reshape(-1, 3).float().cpu().numpy().T
    record["red"], record["green"], record["blue"] = rgb.T
    header = "\n".join(
        ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}"]
        + [f"property {'uchar' if kind == 'u1' else 'float'} {name}" for name, kind in fields]
        + ["end_header", ""]
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(record.tobytes())
    return len(xyz)


def select_points(
    out: OrbOutput, kind: PointCloudKind, budget: int | None, distance: torch.Tensor | None = None, seed: int = 0
) -> torch.Tensor:
    selection = point_selection(out, kind, distance)
    if budget is None or int(selection.sum()) <= budget: return selection
    index = torch.nonzero(selection.reshape(-1)).squeeze(1)
    generator = torch.Generator().manual_seed(seed)
    keep = index[torch.randperm(index.numel(), generator=generator)[:budget].to(index.device)]
    kept = torch.zeros_like(selection.reshape(-1))
    kept[keep] = True
    return kept.reshape(selection.shape)


def export_pointcloud(
    out: OrbOutput, path: Path, kind: PointCloudKind = "geometry", budget: int | None = None, *,
    sky_shell: float | None = SKY_SHELL,
) -> int:
    distance = shelled_distance(out, kind, sky_shell)
    selection = select_points(out, kind, budget, distance)
    points = out.rays()[selection] * distance[selection][:, None]
    return write_ply(path, points, out.rgb[selection], out.normal[selection])
