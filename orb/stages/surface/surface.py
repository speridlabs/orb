from __future__ import annotations

import torch
import torch.nn.functional as F

from orb.stages.base import Stage
from orb.stages.sky.shell import sky_shell
from orb.stages.surface.pole import smooth_nadir

from orb.types.output import OrbOutput
from orb.types.views import FusedScene
from orb.types.erp import erp_directions

NORMAL_BYTES_PER_PIXEL = 3 * 4 * 12
MIN_NORMAL_ROWS = 64


class Surface(Stage[FusedScene, OrbOutput]):
    @torch.inference_mode()
    def forward(self, x: FusedScene) -> OrbOutput:
        panorama, fused, sky = x.panorama, x.fused, x.sky
        size = (panorama.height, panorama.width)
        sky_low = _resize_mask(sky.mask, fused.distance.shape)
        marked, sky_fused, radius = sky_shell(fused.distance, fused.valid, sky_low)
        geometry = torch.where(sky_fused, torch.full_like(marked, radius), marked)
        geometry = smooth_nadir(geometry)
        sky_mask = _resize_mask(sky_fused, size)
        distance = _upsample_geometry(geometry, ~sky_fused, sky_mask, size)
        mask = _resize_mask(fused.valid, size)
        rays = erp_directions(panorama.width, panorama.height, distance.device)
        normal = points_to_normals(rays * torch.where(sky_mask, radius, distance)[..., None], mask, rays)
        meta: dict[str, object] = {
            "fusion_size": tuple(fused.distance.shape), "sky_threshold": sky.threshold,
            "lsmr_iterations": fused.iterations,
        }
        return OrbOutput(panorama.rgb, distance, normal, mask, radius, meta)


def points_to_normals(points: torch.Tensor, mask: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
    height, width = points.shape[:2]
    rows = rows_that_fit(height, width, points.device)
    normal = torch.empty_like(points)
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        below = min(height - 1, stop)
        band = points[start:below + 1]
        dx = torch.roll(band, -1, dims=1) - band
        dy = band[1:] - band[:-1]
        if below == height - 1: dy = torch.cat([dy, dy[-1:]], dim=0)
        n = F.normalize(torch.cross(dx[: stop - start], dy[: stop - start], dim=-1), dim=-1, eps=1e-6)
        n = torch.where((n * rays[start:stop]).sum(-1, keepdim=True) > 0, -n, n)
        normal[start:stop] = torch.where(mask[start:stop, :, None], n, torch.zeros_like(n))
    return normal


def rows_that_fit(height: int, width: int, device: torch.device) -> int:
    if device.type != "cuda": return height
    free, _ = torch.cuda.mem_get_info(device)
    return max(MIN_NORMAL_ROWS, min(height, int(free * 0.8) // (width * NORMAL_BYTES_PER_PIXEL)))


def _upsample_geometry(
    bounded: torch.Tensor, geometry: torch.Tensor, sky_full: torch.Tensor, size: tuple[int, int]
) -> torch.Tensor:
    weight = geometry.float()[None, None]
    numerator = F.interpolate((bounded[None, None] * weight), size=size, mode="bilinear", align_corners=False)[0, 0]
    coverage = F.interpolate(weight, size=size, mode="bilinear", align_corners=False)[0, 0]
    plain = F.interpolate(bounded[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    geometry_only = torch.where(coverage > 1e-3, numerator / coverage.clamp_min(1e-3), plain)
    return torch.where(sky_full, torch.full_like(plain, float("inf")), geometry_only)


def _resize_mask(mask: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    if tuple(mask.shape) == tuple(size): return mask
    return F.interpolate(mask.float()[None, None], size=tuple(size), mode="nearest")[0, 0] > 0.5
