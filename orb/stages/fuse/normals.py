from __future__ import annotations

import math
import torch

from orb.stages.split.gnomonic import pixel_centers
from orb.stages.fuse.observations import Observations


MIN_COS = 0.15
VERTICAL_COS = 0.25
EDGE_TAU = 0.03
NORMAL_WEIGHT = 10.0


def snap_vertical(normal: torch.Tensor) -> torch.Tensor:
    snapped = normal.clone()
    snapped[..., 2] = 0.0
    snapped = snapped / (snapped.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.where((normal[..., 2].abs() <= VERTICAL_COS)[..., None], snapped, normal)


def vertical_rows(normal: torch.Tensor, obs: Observations) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = normal.shape[:2]
    drv = _ray_derivative_v(width, height, normal.device)
    n_dot_ray = (normal * obs.dirs).sum(-1)
    valid = (n_dot_ray.abs() > MIN_COS) & torch.isfinite(n_dot_ray) & (normal.norm(dim=-1) > 0.5)
    safe = torch.where(valid, n_dot_ray, torch.ones_like(n_dot_ray))
    px_dy = (normal * drv).sum(-1) / safe / height
    confidence = torch.where(valid, n_dot_ray.abs(), torch.zeros_like(n_dot_ray))
    grad_y = (px_dy[:-1] + px_dy[1:]) / 2
    horizontal = normal[..., 2].abs() > VERTICAL_COS
    edge_y = (obs.gy.abs() > EDGE_TAU) | (obs.gy_weight <= 0) | horizontal[:-1] | horizontal[1:]
    weight_y = torch.where(edge_y, torch.zeros_like(grad_y), torch.minimum(confidence[:-1], confidence[1:]))
    return grad_y, weight_y * NORMAL_WEIGHT


def _ray_derivative_v(width: int, height: int, device: torch.device) -> torch.Tensor:
    uv = pixel_centers(width, height, device)
    theta = (1.0 - uv[..., 0]) * 2 * math.pi
    phi = uv[..., 1] * math.pi
    cos_phi = torch.cos(phi)
    return math.pi * torch.stack([cos_phi * torch.cos(theta), cos_phi * torch.sin(theta), -torch.sin(phi)], -1)
