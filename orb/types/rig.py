from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Rig:
    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    fov_deg: float

    def __post_init__(self) -> None:
        if self.extrinsics.shape[1:] != (4, 4): raise ValueError("extrinsics must be (N, 4, 4)")
        if self.intrinsics.shape[1:] != (3, 3): raise ValueError("intrinsics must be (N, 3, 3)")

    def __len__(self) -> int:
        return int(self.extrinsics.shape[0])

    @property
    def rotations(self) -> torch.Tensor:
        return self.extrinsics[:, :3, :3]

    @property
    def forwards(self) -> torch.Tensor:
        return self.rotations[:, 2, :]

    def to(self, device: torch.device | str) -> Rig:
        return Rig(self.extrinsics.to(device), self.intrinsics.to(device), self.fov_deg)

    @staticmethod
    def look_at(directions: torch.Tensor, fov_deg: float) -> Rig:
        extrinsics = look_at_extrinsics(directions)
        intrinsics = intrinsics_from_fov(fov_deg).expand(len(directions), 3, 3).contiguous()
        return Rig(extrinsics, intrinsics, fov_deg)


def intrinsics_from_fov(fov_deg: float) -> torch.Tensor:
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2)
    return torch.tensor([[focal, 0.0, 0.5], [0.0, focal, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)


def look_at_extrinsics(directions: torch.Tensor) -> torch.Tensor:
    forward = torch.nn.functional.normalize(directions.float(), dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0]).expand_as(forward).clone()
    polar = forward[:, 2].abs() > 0.999
    up[polar] = torch.tensor([0.0, 1.0, 0.0])
    right = torch.nn.functional.normalize(torch.cross(forward, up, dim=-1), dim=-1)
    down = torch.cross(forward, right, dim=-1)
    extrinsics = torch.eye(4).expand(len(forward), 4, 4).clone()
    extrinsics[:, 0, :3] = right
    extrinsics[:, 1, :3] = down
    extrinsics[:, 2, :3] = forward
    return extrinsics
