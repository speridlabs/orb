from __future__ import annotations

import torch

SHELL_QUANTILE = 0.999
SHELL_MARGIN = 3.0
FAR_SKY_FACTOR = 10.0


type Shell = tuple[torch.Tensor, torch.Tensor, float]


def sky_shell(distance: torch.Tensor, valid: torch.Tensor, sky: torch.Tensor) -> Shell:
    geometry = valid & ~sky & torch.isfinite(distance) & (distance > 0)
    radius = shell_radius(distance, geometry)
    sky_out = sky | ~valid | ~torch.isfinite(distance) | (distance <= 0) | (distance > FAR_SKY_FACTOR * radius)
    bounded = torch.where(sky_out, torch.full_like(distance, radius), distance)
    return bounded, sky_out, radius


def shell_radius(distance: torch.Tensor, geometry: torch.Tensor) -> float:
    if not bool(geometry.any()): return 1.0
    sample = distance[geometry]
    if sample.numel() > 1_000_000: sample = sample[torch.randint(0, sample.numel(), (1_000_000,), device=sample.device)]
    return float(torch.quantile(sample, SHELL_QUANTILE)) * SHELL_MARGIN
