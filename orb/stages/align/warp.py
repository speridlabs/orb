from __future__ import annotations

import torch
import torch.nn.functional as F

from orb.stages.split.gnomonic import erp_directions
from orb.types.rig import Rig
from orb.types.views import Views

FRUSTUM_MARGIN = 0.25


def project_views(dirs: torch.Tensor, rig: Rig) -> tuple[torch.Tensor, torch.Tensor]:
    rotations, translations = rig.extrinsics[:, :3, :3], rig.extrinsics[:, :3, 3]
    cam = torch.einsum("nij,hwj->nhwi", rotations, dirs) + translations[:, None, None]
    depth = cam[..., 2]
    homogeneous = torch.einsum("nij,nhwj->nhwi", rig.intrinsics, cam)
    denominator = torch.where(depth != 0, homogeneous[..., 2], torch.ones_like(depth))
    uv = homogeneous[..., :2] / denominator[..., None]
    in_view = (depth > 0) & (uv > 0).all(-1) & (uv < 1).all(-1)
    return uv, in_view


def frustum_weight(uv: torch.Tensor, margin: float = FRUSTUM_MARGIN) -> torch.Tensor:
    edge = torch.minimum(torch.minimum(uv[..., 0], 1 - uv[..., 0]), torch.minimum(uv[..., 1], 1 - uv[..., 1]))
    return (edge / margin).clamp(0.0, 1.0)


def sample_crops(source: torch.Tensor, uv: torch.Tensor, mode: str) -> torch.Tensor:
    size = source.shape[-1]
    grid = ((uv.clamp(0, 1) * size - 0.5) / (size - 1)) * 2 - 1
    return F.grid_sample(source, grid, mode=mode, padding_mode="border", align_corners=True)


class ErpWarp:
    def __init__(self, views: Views, width: int, height: int) -> None:
        self.views = views
        self.width, self.height = width, height
        self.dirs = erp_directions(width, height, views.device)
        self.uv, self.in_view = project_views(self.dirs, views.rig)

    def log_distance(self, index: slice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        uv, in_view = self.uv[index], self.in_view[index]
        log_d = torch.log(self.views.distance[index].float().clamp_min(1e-12))
        warped = sample_crops(log_d[:, None], uv, "bilinear")[:, 0]
        valid = in_view & (sample_crops(self.views.valid[index, None].float(), uv, "nearest")[:, 0] > 0.5)
        warped = torch.where(valid, warped, torch.zeros_like(warped))
        return warped, valid, torch.where(valid, frustum_weight(uv), torch.zeros_like(warped))

    def normals(self, index: slice) -> torch.Tensor:
        source = torch.nan_to_num(self.views.normal[index].float()).permute(0, 3, 1, 2)
        return sample_crops(source, self.uv[index], "bilinear").permute(0, 2, 3, 1)
