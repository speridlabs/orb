from __future__ import annotations

from orb.stages.base import Stage
from orb.stages.depth.moge3 import MoGe3
from orb.stages.sky.components import filter_components
from orb.stages.sky.nadir import nadir_weight, rotate_panorama, unrotate_map

from orb.types.views import SkyMask
from orb.types.panorama import Panorama

SKY_THRESHOLD = 0.2


class Sky(Stage[Panorama, SkyMask]):
    def __init__(self, depth: MoGe3) -> None:
        super().__init__()
        self.depth = depth

    def forward(self, x: Panorama, threshold: float = SKY_THRESHOLD) -> SkyMask:
        upright = self.depth.surface_probability(x.chw)
        rotated = unrotate_map(self.depth.surface_probability(rotate_panorama(x.chw)))
        weight = nadir_weight(x.width, x.height, x.device)
        probability = (1 - weight) * upright + weight * rotated
        return SkyMask(probability, threshold, filter_components(probability < threshold, probability))
