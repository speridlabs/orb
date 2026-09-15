from __future__ import annotations

import torch
import torch.nn.functional as F

from orb.stages.base import Stage
from orb.stages.fuse.lsmr import lsmr
from orb.stages.fuse.normals import snap_vertical, vertical_rows
from orb.stages.fuse.observations import Observations, accumulate
from orb.stages.fuse.operator import (
    Block,
    LeastSquares,
    fidelity_block,
    gradient_x_block,
    gradient_y_block,
    laplacian_block,
)

from orb.types.views import FusedDistance, Views

FIDELITY_WEIGHT = 0.1
type Solution = tuple[torch.Tensor, torch.Tensor, int]
LSMR_TOLERANCE = 1e-5
COARSEST_WIDTH = 256


class Fusion(Stage[Views, FusedDistance]):
    def __init__(self, use_normals: bool = True) -> None:
        super().__init__()
        self.use_normals = use_normals

    @torch.inference_mode()
    def forward(self, x: Views, width: int = 1024) -> FusedDistance:
        height = width // 2
        log_distance, valid, iterations = self._solve(x, width, height, with_normals=self.use_normals)
        return FusedDistance(torch.exp(log_distance), valid, iterations)

    def _solve(self, views: Views, width: int, height: int, with_normals: bool) -> Solution:
        initial = None
        if width > COARSEST_WIDTH:
            coarse, _, _ = self._solve(views, width // 2, height // 2, with_normals=False)
            initial = F.interpolate(coarse[None, None], size=(height, width), mode="bilinear")[0, 0]
        obs = accumulate(views, width, height, with_normals)
        system = LeastSquares(_blocks(obs, with_normals), height * width)
        x0 = initial.reshape(-1) if initial is not None else None
        solution, iterations = lsmr(
            system.matvec, system.rmatvec, system.rhs, x0, height * width, atol=LSMR_TOLERANCE, btol=LSMR_TOLERANCE
        )
        return solution.reshape(height, width), obs.valid, iterations


def _blocks(obs: Observations, with_normals: bool) -> list[Block]:
    height, width = obs.gx.shape
    index = torch.arange(height * width, device=obs.gx.device).reshape(height, width)
    fidelity_weight = FIDELITY_WEIGHT * (obs.fidelity_weight > 0).float()
    blocks = [
        gradient_x_block(index, (obs.gx_weight > 0).float(), obs.gx),
        gradient_y_block(index, (obs.gy_weight > 0).float(), obs.gy),
        laplacian_block(index, (obs.laplacian_weight > 0).float(), obs.laplacian),
        fidelity_block(index.reshape(-1), fidelity_weight.reshape(-1), obs.fidelity.reshape(-1)),
    ]
    if with_normals:
        target, weight = vertical_rows(snap_vertical(obs.normal), obs)
        blocks.append(gradient_y_block(index, weight, target))
    return blocks
