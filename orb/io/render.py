from __future__ import annotations

import torch
import torch.nn.functional as F

from dataclasses import dataclass

from orb.io.shell import with_sky

from orb.stages.split.rig import icosphere_rig
from orb.stages.split.gnomonic import erp_pixel_grids, pixel_centers, sample_panorama

from orb.types.rig import Rig
from orb.types.output import OrbOutput


@dataclass(frozen=True, slots=True)
class ViewSet:
    count: int = 12
    fov_deg: float = 100.0
    size: int | None = None

    def rig(self) -> Rig:
        return icosphere_rig(self.count, self.fov_deg)

    def resolve_size(self, panorama_width: int) -> int:
        if self.size is not None: return self.size
        return max(64, (round(panorama_width * self.fov_deg / 360.0) // 16) * 16)


@dataclass(frozen=True, slots=True)
class RenderedView:
    rgb: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    mask: torch.Tensor
    sky: torch.Tensor


def render_views(out: OrbOutput, views: ViewSet, sky_radius: float | None = None) -> tuple[Rig, list[RenderedView]]:
    rig = views.rig().to(out.rgb.device)
    size = views.resolve_size(out.width)
    grids = erp_pixel_grids(rig, size, out.height, out.width)
    rgb = sample_panorama(out.rgb.permute(2, 0, 1), grids)
    source = out.distance if sky_radius is None else with_sky(out, sky_radius)
    distance = _sample_nearest(source[None], grids, out.width)
    normal = _sample_nearest(out.normal.permute(2, 0, 1), grids, out.width)
    mask = _sample_nearest(out.mask.float()[None], grids, out.width) > 0.5
    sky = _sample_nearest(out.sky_mask.float()[None], grids, out.width) > 0.5
    rho = _ray_length(rig, size)
    rendered = [
        RenderedView(rgb[i].permute(1, 2, 0), distance[i, 0] / rho, normal[i].permute(1, 2, 0), mask[i, 0], sky[i, 0])
        for i in range(len(rig))
    ]
    return rig, rendered


def _sample_nearest(source: torch.Tensor, grids: torch.Tensor, width: int) -> torch.Tensor:
    height = source.shape[-2]
    tiled = torch.cat([source, source, source], dim=-1)[None].expand(grids.shape[0], -1, -1, -1)
    gx = (grids[..., 0] - 0.5 + width) / (3 * width - 1) * 2 - 1
    gy = (grids[..., 1] - 0.5) / (height - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(tiled, grid, mode="nearest", padding_mode="border", align_corners=True)


def _ray_length(rig: Rig, size: int) -> torch.Tensor:
    uv = pixel_centers(size, size, rig.intrinsics.device)
    fx, fy, cx, cy = rig.intrinsics[0, 0, 0], rig.intrinsics[0, 1, 1], rig.intrinsics[0, 0, 2], rig.intrinsics[0, 1, 2]
    xn, yn = (uv[..., 0] - cx) / fx, (uv[..., 1] - cy) / fy
    return torch.sqrt(1.0 + xn**2 + yn**2)
