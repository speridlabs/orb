from __future__ import annotations

from orb.stages.base import Stage
from orb.stages.depth.moge3 import MoGe3
from orb.types.panorama import Panorama
from orb.types.views import SkyMask

SKY_THRESHOLD = 0.2


class Sky(Stage[Panorama, SkyMask]):
    def __init__(self, depth: MoGe3) -> None:
        super().__init__()
        self.depth = depth

    def forward(self, x: Panorama, threshold: float = SKY_THRESHOLD) -> SkyMask:
        return SkyMask(self.depth.surface_probability(x.chw), threshold)
