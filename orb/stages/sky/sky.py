from __future__ import annotations

from orb.stages.base import Stage
from orb.stages.depth.moge3 import MoGe3
from orb.stages.sky.components import filter_components

from orb.types.views import SkyMask
from orb.types.panorama import Panorama

SKY_THRESHOLD = 0.2


class Sky(Stage[Panorama, SkyMask]):
    def __init__(self, depth: MoGe3) -> None:
        super().__init__()
        self.depth = depth

    def forward(self, x: Panorama, threshold: float = SKY_THRESHOLD) -> SkyMask:
        probability = self.depth.surface_probability(x.chw)
        return SkyMask(probability, threshold, filter_components(probability < threshold, probability))
