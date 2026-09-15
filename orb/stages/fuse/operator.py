from __future__ import annotations

import torch

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Block:
    cols: torch.Tensor
    coef: torch.Tensor
    rhs: torch.Tensor

    @property
    def rows(self) -> int:
        return int(self.rhs.numel())


class LeastSquares:
    def __init__(self, blocks: list[Block], unknowns: int) -> None:
        self.blocks = [b for b in blocks if b.rows > 0]
        self.unknowns = unknowns
        self.rhs = torch.cat([b.rhs for b in self.blocks])

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([(x[b.cols] * b.coef).sum(-1) for b in self.blocks])

    def rmatvec(self, r: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.unknowns, dtype=r.dtype, device=r.device)
        offset = 0
        for b in self.blocks:
            chunk = r[offset:offset + b.rows]
            offset += b.rows
            out.index_add_(0, b.cols.reshape(-1), (b.coef * chunk[:, None]).reshape(-1))
        return out


def gradient_x_block(index: torch.Tensor, weight: torch.Tensor, target: torch.Tensor) -> Block:
    keep = weight > 0
    cols = torch.stack([index, index.roll(-1, dims=1)], -1)[keep]
    w = weight[keep]
    return Block(cols, torch.stack([w, -w], -1), w * target[keep])


def gradient_y_block(index: torch.Tensor, weight: torch.Tensor, target: torch.Tensor) -> Block:
    keep = weight > 0
    cols = torch.stack([index[:-1], index[1:]], -1)[keep]
    w = weight[keep]
    return Block(cols, torch.stack([w, -w], -1), w * target[keep])


def laplacian_block(index: torch.Tensor, weight: torch.Tensor, target: torch.Tensor) -> Block:
    up = torch.cat([index[:1], index[:-1]], 0)
    down = torch.cat([index[1:], index[-1:]], 0)
    keep = weight > 0
    cols = torch.stack([index, up, down, index.roll(1, dims=1), index.roll(-1, dims=1)], -1)[keep]
    w = weight[keep]
    return Block(cols, torch.stack([-4 * w, w, w, w, w], -1), w * target[keep])


def fidelity_block(index: torch.Tensor, weight: torch.Tensor, target: torch.Tensor) -> Block:
    keep = weight > 0
    w = weight[keep]
    return Block(index[keep][:, None], w[:, None], w * target[keep])
