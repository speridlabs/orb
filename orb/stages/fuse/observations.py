from __future__ import annotations

import torch

from dataclasses import dataclass

from orb.stages.align.warp import ErpWarp

from orb.types.rig import Rig
from orb.types.views import Views
from orb.types.erp import erp_directions

VIEW_BYTES_PER_PIXEL = 4 * 4 * 12
MIN_VIEW_CHUNK = 2


@dataclass(slots=True)
class Observations:
    gx: torch.Tensor
    gy: torch.Tensor
    laplacian: torch.Tensor
    fidelity: torch.Tensor
    gx_weight: torch.Tensor
    gy_weight: torch.Tensor
    laplacian_weight: torch.Tensor
    fidelity_weight: torch.Tensor
    normal: torch.Tensor
    valid: torch.Tensor
    dirs: torch.Tensor


def accumulate(views: Views, width: int, height: int, with_normals: bool) -> Observations:
    z = lambda *shape: torch.zeros(shape, device=views.device)  # noqa: E731
    acc = Observations(
        gx=z(height, width), gy=z(height - 1, width), laplacian=z(height, width), fidelity=z(height, width),
        gx_weight=z(height, width), gy_weight=z(height - 1, width), laplacian_weight=z(height, width),
        fidelity_weight=z(height, width), normal=z(height, width, 3),
        valid=torch.zeros(height, width, dtype=torch.bool, device=views.device),
        dirs=erp_directions(width, height, views.device),
    )
    normal_weight = z(height, width)
    chunk = views_that_fit(len(views), width, height, views.device)
    for start in range(0, len(views), chunk):
        index = slice(start, start + chunk)
        rig = Rig(views.rig.extrinsics[index], views.rig.intrinsics[index], views.rig.fov_deg)
        band = Views(views.distance[index], views.valid[index], views.normal[index], rig, views.panorama_size)
        warp = ErpWarp(band, width, height, dirs=acc.dirs)
        log_d, valid, weight = warp.log_distance(slice(None))
        acc.valid |= valid.any(0)
        _accumulate_derivatives(acc, log_d, weight)
        if with_normals:
            acc.normal += (warp.normals(slice(None)) * weight[..., None]).sum(0)
            normal_weight += weight.sum(0)
        del warp, log_d, valid, weight
    acc.gx = acc.gx / acc.gx_weight.clamp_min(1e-3)
    acc.gy = acc.gy / acc.gy_weight.clamp_min(1e-3)
    acc.laplacian = acc.laplacian / acc.laplacian_weight.clamp_min(1e-3)
    acc.fidelity = acc.fidelity / acc.fidelity_weight.clamp_min(1e-6)
    mean_normal = acc.normal / normal_weight.clamp_min(1e-3)[..., None]
    unit_normal = mean_normal / (mean_normal.norm(dim=-1, keepdim=True) + 1e-8)
    acc.normal = torch.where((normal_weight > 0)[..., None], unit_normal, torch.zeros_like(mean_normal))
    return acc


def views_that_fit(count: int, width: int, height: int, device: torch.device) -> int:
    if device.type != "cuda": return count
    free, _ = torch.cuda.mem_get_info(device)
    return max(MIN_VIEW_CHUNK, min(count, int(free * 0.5) // (width * height * VIEW_BYTES_PER_PIXEL)))


def _accumulate_derivatives(acc: Observations, log_d: torch.Tensor, weight: torch.Tensor) -> None:
    wx = torch.minimum(weight, weight.roll(-1, dims=2))
    wy = torch.minimum(weight[:, :-1], weight[:, 1:])
    acc.gx += ((log_d - log_d.roll(-1, dims=2)) * wx).sum(0)
    acc.gx_weight += wx.sum(0)
    acc.gy += ((log_d[:, :-1] - log_d[:, 1:]) * wy).sum(0)
    acc.gy_weight += wy.sum(0)
    up = torch.cat([log_d[:, :1], log_d[:, :-1]], 1)
    down = torch.cat([log_d[:, 1:], log_d[:, -1:]], 1)
    laplacian = up + down + log_d.roll(1, dims=2) + log_d.roll(-1, dims=2) - 4 * log_d
    w_up = torch.cat([weight[:, :1], weight[:, :-1]], 1)
    w_down = torch.cat([weight[:, 1:], weight[:, -1:]], 1)
    lw = torch.minimum(torch.minimum(weight, w_up), torch.minimum(w_down, weight.roll(1, dims=2)))
    lw = torch.minimum(lw, weight.roll(-1, dims=2))
    acc.laplacian += (laplacian * lw).sum(0)
    acc.laplacian_weight += lw.sum(0)
    acc.fidelity += (log_d * weight).sum(0)
    acc.fidelity_weight += weight.sum(0)
