from __future__ import annotations

import time
import torch

from pathlib import Path

from orb.stages.base import Stage
from orb.stages.depth import MoGe3
from orb.stages.fuse import Fusion
from orb.stages.split import Split
from orb.stages.surface import Surface
from orb.stages.align import ScaleAlign
from orb.stages.sky import SKY_THRESHOLD, Sky
from orb.stages.depth.loader import CHECKPOINT

from orb.types.output import OrbOutput
from orb.types.views import FusedScene, SkyMask
from orb.types.panorama import Panorama, PanoramaLike

MAX_SIZE = 4096
FUSION_SIZE = 4096

class Orb(Stage[PanoramaLike, OrbOutput]):
    def __init__(self, weights: str | Path = CHECKPOINT) -> None:
        super().__init__()
        self.split = Split()
        self.depth = MoGe3(checkpoint=weights)
        self.sky = Sky(self.depth)
        self.align = ScaleAlign()
        self.fuse = Fusion()
        self.surface = Surface()

    @classmethod
    def from_pretrained(cls, weights: str | Path) -> Orb:
        return cls(weights)

    @property
    def device(self) -> torch.device:
        return self.depth.device

    def load(self) -> None:
        self.depth.load()

    def unload(self) -> None:
        self.depth.unload()

    @torch.inference_mode()
    def sky_mask(self, x: PanoramaLike, max_size: int = MAX_SIZE, sky_threshold: float = SKY_THRESHOLD) -> SkyMask:
        panorama = Panorama.parse(x, self.device).limit(max_size)
        return self.sky(panorama, threshold=sky_threshold)

    @torch.inference_mode()
    def forward(
        self,
        x: PanoramaLike,
        max_size: int = MAX_SIZE,
        fusion_size: int = FUSION_SIZE,
        sky_threshold: float = SKY_THRESHOLD,
    ) -> OrbOutput:
        clock = Clock()
        panorama = Panorama.parse(x, self.device)
        work = panorama.limit(max_size)
        clock.tick("input")
        crops = self.split(work)
        crop_size, view_count = crops.size, len(crops)
        clock.tick("split")
        views = self.depth(crops)
        del crops
        clock.tick("depth")
        sky = self.sky(work, threshold=sky_threshold)
        clock.tick("sky")
        views = self.align(views)
        clock.tick("align")
        fused = self.fuse(views, width=min(fusion_size, work.width))
        del views
        clock.tick("fusion")
        out = self.surface(FusedScene(panorama, fused, sky))
        clock.tick("surface")
        out.meta.update(
            input_size=(panorama.height, panorama.width), work_size=(work.height, work.width), crop=crop_size,
            views=view_count, batch_size=self.depth.batch_size, timings_s=clock.timings,
        )
        return out


class Clock:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self.last = time.perf_counter()

    def tick(self, name: str) -> None:
        if torch.cuda.is_available(): torch.cuda.synchronize()
        now = time.perf_counter()
        self.timings[name] = round(now - self.last, 3)
        self.last = now
