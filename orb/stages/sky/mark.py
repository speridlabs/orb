from __future__ import annotations

import torch

FAR_FACTOR = 30.0
FAR_QUANTILE = 0.999
QUANTILE_SAMPLE = 1_000_000


def mark_sky(distance: torch.Tensor, valid: torch.Tensor, sky: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    geometry = valid & ~sky & torch.isfinite(distance) & (distance > 0)
    far = geometry & (distance > FAR_FACTOR * far_distance(distance, geometry))
    sky_out = sky | far
    return torch.where(geometry & ~far, distance, torch.full_like(distance, float("inf"))), sky_out


def far_distance(distance: torch.Tensor, geometry: torch.Tensor, quantile: float = FAR_QUANTILE) -> float:
    if not bool(geometry.any()): return 1.0
    sample = distance[geometry]
    step = -(-sample.numel() // QUANTILE_SAMPLE)
    return float(torch.quantile(sample[::step], quantile))
