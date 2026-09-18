from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from orb.stages.split.gnomonic import directions_to_erp_uv, erp_directions

NADIR_FULL_DEG = 80.0
NADIR_START_DEG = 72.0
POLES_TO_HORIZON = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def nadir_weight(width: int, height: int, device: torch.device | str) -> torch.Tensor:
    down = (-erp_directions(width, height, device)[..., 2]).clamp_min(0)
    start, full = math.sin(math.radians(NADIR_START_DEG)), math.sin(math.radians(NADIR_FULL_DEG))
    return ((down - start) / (full - start)).clamp(0.0, 1.0)


def rotate_panorama(chw: torch.Tensor) -> torch.Tensor:
    return _resample(chw, erp_directions(chw.shape[-1], chw.shape[-2], chw.device) @ POLES_TO_HORIZON.to(chw.device))


def unrotate_map(rotated: torch.Tensor) -> torch.Tensor:
    dirs = erp_directions(rotated.shape[-1], rotated.shape[-2], rotated.device) @ POLES_TO_HORIZON.to(rotated.device).T
    return _resample(rotated[None], dirs)[0]


def _resample(chw: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    width = chw.shape[-1]
    uv = directions_to_erp_uv(dirs)
    wrapped = torch.cat([chw[..., -1:], chw, chw[..., :1]], dim=-1)
    gx = ((uv[..., 0] * width + 1) / (width + 1)) * 2 - 1
    gy = uv[..., 1] * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[None]
    return F.grid_sample(wrapped[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
