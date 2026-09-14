from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from orb.types.panorama import Panorama
from orb.types.rig import Rig


@dataclass(frozen=True, slots=True)
class Crops:
    images: torch.Tensor
    grids: torch.Tensor
    rig: Rig
    panorama_size: tuple[int, int]

    def __len__(self) -> int:
        return int(self.images.shape[0])

    @property
    def size(self) -> int:
        return int(self.images.shape[-1])


@dataclass(frozen=True, slots=True)
class Views:
    distance: torch.Tensor
    valid: torch.Tensor
    normal: torch.Tensor
    rig: Rig
    panorama_size: tuple[int, int]

    def __len__(self) -> int:
        return int(self.distance.shape[0])

    @property
    def size(self) -> int:
        return int(self.distance.shape[-1])

    @property
    def device(self) -> torch.device:
        return self.distance.device

    def with_distance(self, distance: torch.Tensor) -> Views:
        return replace(self, distance=distance)

    def to(self, device: torch.device | str) -> Views:
        return Views(
            self.distance.to(device), self.valid.to(device), self.normal.to(device), self.rig.to(device),
            self.panorama_size,
        )


@dataclass(frozen=True, slots=True)
class SkyMask:
    probability: torch.Tensor
    threshold: float

    @property
    def mask(self) -> torch.Tensor:
        return self.probability < self.threshold


@dataclass(frozen=True, slots=True)
class FusedDistance:
    distance: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True, slots=True)
class FusedScene:
    panorama: Panorama
    fused: FusedDistance
    sky: SkyMask
