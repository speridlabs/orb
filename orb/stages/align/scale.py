from __future__ import annotations

import torch

from orb.stages.base import Stage
from orb.stages.align.warp import ErpWarp

from orb.types.views import Views

GRID = (512, 256)
HUBER = 0.05
RIDGE = 1e-3
GAUGE = 1e3
ITERATIONS = 6
MAX_PIXELS = 20_000


class ScaleAlign(Stage[Views, Views]):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.seed = seed

    @torch.inference_mode()
    def forward(self, x: Views) -> Views:
        warp = ErpWarp(x, *GRID)
        log_d, valid, weight = warp.log_distance(slice(None))
        log_scale = solve_log_scales(log_d, valid, weight, self.seed)
        return x.with_distance(x.distance * torch.exp(log_scale)[:, None, None].to(x.distance.dtype))


def solve_log_scales(log_d: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor, seed: int) -> torch.Tensor:
    n = log_d.shape[0]
    device = log_d.device
    pixels = _covered_pixels(valid, seed)
    if pixels.numel() == 0: return torch.zeros(n, device=device)
    vi, vj, px = _pairs(valid.reshape(n, -1)[:, pixels], pixels)
    residual = log_d.reshape(n, -1)[vi, px] - log_d.reshape(n, -1)[vj, px]
    pair_weight = weight.reshape(n, -1)[vi, px] * weight.reshape(n, -1)[vj, px]
    m = vi.numel()
    design = torch.zeros(m, n, device=device)
    rows = torch.arange(m, device=device)
    design[rows, vi] = 1.0
    design[rows, vj] = -1.0
    eye = torch.eye(n, dtype=torch.float64, device=device)
    regulariser = (RIDGE * m / n) * eye + (GAUGE * m / n) * torch.ones_like(eye)
    weights = pair_weight.clone()
    theta = torch.zeros(n, dtype=torch.float64, device=device)
    for _ in range(ITERATIONS):
        weighted = design * weights[:, None]
        theta = torch.linalg.solve((weighted.T @ design).double() + regulariser, (weighted.T @ (-residual)).double())
        r = residual + design @ theta.float()
        weights = pair_weight * torch.clamp(HUBER / r.abs().clamp_min(1e-9), max=1.0)
    return theta.float()


def _covered_pixels(valid: torch.Tensor, seed: int) -> torch.Tensor:
    cover = valid.sum(0).reshape(-1)
    pixels = torch.nonzero(cover >= 2).squeeze(1)
    if pixels.numel() <= MAX_PIXELS: return pixels
    generator = torch.Generator().manual_seed(seed)
    return pixels[torch.randperm(pixels.numel(), generator=generator)[:MAX_PIXELS].to(pixels.device)]


def _pairs(valid_at_pixels: torch.Tensor, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = valid_at_pixels.shape[0]
    vi_all, vj_all = torch.triu_indices(n, n, 1, device=pixels.device)
    pair_index, pixel_index = torch.nonzero(valid_at_pixels[vi_all] & valid_at_pixels[vj_all], as_tuple=True)
    return vi_all[pair_index], vj_all[pair_index], pixels[pixel_index]
