from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from orb.stages.base import Stage
from orb.stages.split.rig import icosphere_rig

from orb.types.rig import Rig
from orb.types.views import Crops
from orb.types.panorama import Panorama

CROP_MIN, CROP_MAX = 256, 1024


class Split(Stage[Panorama, Crops]):
    def __init__(self, rig: Rig | None = None) -> None:
        super().__init__()
        self.rig = rig or icosphere_rig()

    def forward(self, x: Panorama) -> Crops:
        rig = self.rig.to(x.device)
        crop = crop_size(x.width, rig.fov_deg)
        grids = erp_pixel_grids(rig, crop, x.height, x.width)
        images = sample_panorama(x.chw, grids)
        return Crops(images=images, grids=grids, rig=rig, panorama_size=(x.height, x.width))


def crop_size(panorama_width: int, fov_deg: float) -> int:
    crop = round(panorama_width * fov_deg / 360.0)
    crop = max(CROP_MIN, min(CROP_MAX, crop))
    return max(32, (crop // 32) * 32)


def erp_pixel_grids(rig: Rig, crop: int, height: int, width: int) -> torch.Tensor:
    device = rig.extrinsics.device
    uv = pixel_centers(crop, crop, device)
    pixels = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1).reshape(-1, 3)
    cam_dirs = pixels @ torch.linalg.inv(rig.intrinsics).transpose(1, 2)
    world_dirs = cam_dirs @ rig.rotations
    suv = directions_to_erp_uv(world_dirs)
    grids = torch.stack([suv[..., 0] * width, suv[..., 1] * height], dim=-1)
    return grids.reshape(len(rig), crop, crop, 2)


def sample_panorama(chw: torch.Tensor, grids: torch.Tensor) -> torch.Tensor:
    _, height, width = chw.shape
    tiled = torch.cat([chw, chw, chw], dim=-1)[None].expand(grids.shape[0], -1, -1, -1)
    gx = (grids[..., 0] - 0.5 + width) / (3 * width - 1) * 2 - 1
    gy = (grids[..., 1] - 0.5) / (height - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(tiled, grid, mode="bilinear", padding_mode="border", align_corners=True)


def pixel_centers(width: int, height: int, device: torch.device | str) -> torch.Tensor:
    u = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    v = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], dim=-1)


def erp_directions(width: int, height: int, device: torch.device | str) -> torch.Tensor:
    return erp_uv_to_directions(pixel_centers(width, height, device))


def erp_uv_to_directions(uv: torch.Tensor) -> torch.Tensor:
    theta = (1.0 - uv[..., 0]) * (2 * math.pi)
    phi = uv[..., 1] * math.pi
    sin_phi = torch.sin(phi)
    return torch.stack([sin_phi * torch.cos(theta), sin_phi * torch.sin(theta), torch.cos(phi)], dim=-1)


def directions_to_erp_uv(directions: torch.Tensor) -> torch.Tensor:
    d = F.normalize(directions, dim=-1)
    u = 1.0 - torch.remainder(torch.atan2(d[..., 1], d[..., 0]) / (2 * math.pi), 1.0)
    v = torch.acos(d[..., 2].clamp(-1.0, 1.0)) / math.pi
    return torch.stack([u, v], dim=-1)
