from __future__ import annotations

import torch

from orb.stages.sky.mark import far_distance

from orb.types.output import OrbOutput

SKY_SHELL = 3.0
SHELL_QUANTILE = 0.999


def sky_radius(out: OrbOutput, sky_shell: float = SKY_SHELL) -> float:
    return far_distance(out.distance, out.mask, SHELL_QUANTILE) * sky_shell


def with_sky(out: OrbOutput, radius: float) -> torch.Tensor:
    return torch.where(out.sky_mask, torch.full_like(out.distance, radius), out.distance)
