from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True, slots=True)
class OrbOutput:
    rgb: torch.Tensor
    distance: torch.Tensor
    rays: torch.Tensor
    points: torch.Tensor
    normal: torch.Tensor
    mask: torch.Tensor
    sky_mask: torch.Tensor
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def geometry_mask(self) -> torch.Tensor:
        return self.mask & ~self.sky_mask

    def to(self, device: torch.device | str) -> OrbOutput:
        return OrbOutput(
            rgb=self.rgb.to(device), distance=self.distance.to(device), rays=self.rays.to(device),
            points=self.points.to(device), normal=self.normal.to(device), mask=self.mask.to(device),
            sky_mask=self.sky_mask.to(device), meta=self.meta,
        )
