from __future__ import annotations

import torch
import torch.nn.functional as F

from orb.stages.base import Stage
from orb.stages.sky.shell import sky_shell
from orb.stages.split.gnomonic import erp_directions
from orb.stages.surface.pole import smooth_nadir
from orb.types.output import OrbOutput
from orb.types.views import FusedScene


class Surface(Stage[FusedScene, OrbOutput]):
    @torch.inference_mode()
    def forward(self, x: FusedScene) -> OrbOutput:
        panorama, fused, sky = x.panorama, x.fused, x.sky
        size = (panorama.height, panorama.width)
        sky_low = _resize_mask(sky.mask, fused.distance.shape)
        bounded, sky_fused, radius = sky_shell(fused.distance, fused.valid, sky_low)
        bounded = smooth_nadir(bounded)
        distance = F.interpolate(bounded[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
        mask = _resize_mask(fused.valid, size)
        sky_mask = _resize_mask(sky_fused, size)
        rays = erp_directions(panorama.width, panorama.height, distance.device)
        points = rays * distance[..., None]
        normal = points_to_normals(points, mask, rays)
        meta: dict[str, object] = {
            "fusion_size": tuple(fused.distance.shape), "sky_radius": round(radius, 3), "sky_threshold": sky.threshold,
        }
        return OrbOutput(panorama.rgb, distance, rays, points, normal, mask, sky_mask, meta)


def points_to_normals(points: torch.Tensor, mask: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
    dx = torch.roll(points, -1, dims=1) - points
    dy = torch.cat([points[1:] - points[:-1], (points[-1] - points[-2])[None]], dim=0)
    normal = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1, eps=1e-6)
    normal = torch.where((normal * rays).sum(-1, keepdim=True) > 0, -normal, normal)
    return torch.where(mask[..., None], normal, torch.zeros_like(normal))


def _resize_mask(mask: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    if tuple(mask.shape) == tuple(size): return mask
    return F.interpolate(mask.float()[None, None], size=tuple(size), mode="nearest")[0, 0] > 0.5
