from __future__ import annotations

import torch

from dataclasses import dataclass, field

from orb.types.erp import erp_directions


@dataclass(frozen=True, slots=True)
class OrbOutput:
    rgb: torch.Tensor
    distance: torch.Tensor
    normal: torch.Tensor
    mask: torch.Tensor
    sky_radius: float
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def sky_mask(self) -> torch.Tensor:
        return torch.isinf(self.distance)

    @property
    def geometry_mask(self) -> torch.Tensor:
        return self.mask & torch.isfinite(self.distance)

    def rays(self) -> torch.Tensor:
        return erp_directions(self.width, self.height, self.distance.device)

    def points(self, sky_radius: float | None = None) -> torch.Tensor:
        radius = self.sky_radius if sky_radius is None else sky_radius
        distance = torch.where(self.sky_mask, torch.full_like(self.distance, radius), self.distance)
        return self.rays() * distance[..., None]

    def to(self, device: torch.device | str) -> OrbOutput:
        return OrbOutput(
            rgb=self.rgb.to(device), distance=self.distance.to(device), normal=self.normal.to(device),
            mask=self.mask.to(device), sky_radius=self.sky_radius, meta=self.meta,
        )
