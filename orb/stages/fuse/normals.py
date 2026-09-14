from __future__ import annotations

import math

import torch

from orb.stages.fuse.observations import Observations
from orb.stages.split.gnomonic import pixel_centers

type Rows = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

MIN_COS = 0.15
VERTICAL_COS = 0.25
EDGE_TAU = 0.03
NORMAL_WEIGHT = 10.0


def snap_vertical(normal: torch.Tensor) -> torch.Tensor:
    snapped = normal.clone()
    snapped[..., 2] = 0.0
    snapped = snapped / (snapped.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.where((normal[..., 2].abs() <= VERTICAL_COS)[..., None], snapped, normal)


def normal_gradient_rows(normal: torch.Tensor, obs: Observations) -> Rows:
    height, width = normal.shape[:2]
    grad_x, grad_y, weight_x, weight_y = _log_distance_gradient(normal, obs.dirs, width, height)
    horizontal = normal[..., 2].abs() > VERTICAL_COS
    edge_x = (obs.gx.abs() > EDGE_TAU) | (obs.gx_weight <= 0) | horizontal
    edge_y = (obs.gy.abs() > EDGE_TAU) | (obs.gy_weight <= 0) | horizontal[:-1] | horizontal[1:]
    weight_x = torch.where(edge_x, torch.zeros_like(weight_x), weight_x) * NORMAL_WEIGHT
    weight_y = torch.where(edge_y, torch.zeros_like(weight_y), weight_y) * NORMAL_WEIGHT
    return grad_x, grad_y, weight_x, weight_y


def _log_distance_gradient(normal: torch.Tensor, dirs: torch.Tensor, width: int, height: int) -> Rows:
    dru, drv = _ray_derivatives(width, height, normal.device)
    n_dot_ray = (normal * dirs).sum(-1)
    valid = (n_dot_ray.abs() > MIN_COS) & torch.isfinite(n_dot_ray) & (normal.norm(dim=-1) > 0.5)
    safe = torch.where(valid, n_dot_ray, torch.ones_like(n_dot_ray))
    px_dx = (normal * dru).sum(-1) / safe / width
    px_dy = (normal * drv).sum(-1) / safe / height
    confidence = torch.where(valid, n_dot_ray.abs(), torch.zeros_like(n_dot_ray))
    grad_x = (px_dx + px_dx.roll(-1, dims=1)) / 2
    grad_y = (px_dy[:-1] + px_dy[1:]) / 2
    weight_x = torch.minimum(confidence, confidence.roll(-1, dims=1))
    weight_y = torch.minimum(confidence[:-1], confidence[1:])
    return grad_x, grad_y, weight_x, weight_y


def _ray_derivatives(width: int, height: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    uv = pixel_centers(width, height, device)
    theta = (1.0 - uv[..., 0]) * 2 * math.pi
    phi = uv[..., 1] * math.pi
    cphi, sphi, cth, sth = torch.cos(phi), torch.sin(phi), torch.cos(theta), torch.sin(theta)
    dru = 2 * math.pi * torch.stack([sphi * sth, -sphi * cth, torch.zeros_like(theta)], -1)
    drv = math.pi * torch.stack([cphi * cth, cphi * sth, -sphi], -1)
    return dru, drv
