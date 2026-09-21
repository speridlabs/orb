from __future__ import annotations

import math
import torch
import torch.nn.functional as F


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
