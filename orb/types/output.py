from __future__ import annotations

import torch
from dataclasses import dataclass, field
from orb.types.erp import erp_directions


@dataclass(frozen=True, slots=True, kw_only=True)
class OrbOutput:
    rgb: torch.Tensor
    mask: torch.Tensor
    normal: torch.Tensor
    distance: torch.Tensor
    sky_mask: torch.Tensor
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def holes(self) -> torch.Tensor:
        return ~self.mask & ~self.sky_mask

    def rays(self) -> torch.Tensor:
        return erp_directions(self.width, self.height, self.distance.device)

    def points(self) -> torch.Tensor:
        return self.rays() * self.distance[..., None]

    def to(self, device: torch.device | str) -> OrbOutput:
        return OrbOutput(
            rgb=self.rgb.to(device), distance=self.distance.to(device), normal=self.normal.to(device),
            mask=self.mask.to(device), sky_mask=self.sky_mask.to(device), meta=self.meta,
        )
