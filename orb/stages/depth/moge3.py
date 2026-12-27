from __future__ import annotations

import torch
import torch.nn.functional as F

from pathlib import Path
from typing import TYPE_CHECKING

from orb.stages.base import Stage
from orb.stages.depth.batching import run_microbatched
from orb.stages.depth.loader import CHECKPOINT, input_dtype, load_moge3

from orb.types.views import Crops, Views

if TYPE_CHECKING:
    from moge.model.v3 import MoGeModel

REFINE_STEPS = 3
RESOLUTION_LEVEL = 9
SKY_PASS_WIDTH = 2048


class MoGe3(Stage[Crops, Views]):
    def __init__(self, refine_steps: int = REFINE_STEPS, checkpoint: str | Path = CHECKPOINT) -> None:
        super().__init__()
        self.refine_steps = refine_steps
        self.checkpoint = str(checkpoint)
        self.batch_size: int | None = None
        self.model: MoGeModel | None = None
        self.anchor: torch.Tensor
        self.register_buffer("anchor", torch.zeros(1), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def load(self) -> None:
        if self.model is None: self.model = load_moge3(self.device, self.checkpoint)

    def unload(self) -> None:
        self.model = None
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def forward(self, x: Crops) -> Views:
        model = self._loaded()
        fov = torch.full((len(x),), x.rig.fov_deg, dtype=torch.float32, device=model.device)
        distances: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []
        normals: list[torch.Tensor] = []

        def step(a: int, b: int) -> None:
            out = model.infer(
                x.images[a:b].to(model.device), fov_x=fov[a:b], apply_mask=False,
                resolution_level=RESOLUTION_LEVEL, refine_steps=self.refine_steps,
            )
            distances.append(out["points"].norm(dim=-1).float())
            valids.append(out["mask"].bool())
            normals.append(out["normal"].float())

        self.batch_size = run_microbatched(len(x), self.batch_size, step)
        rotations = x.rig.rotations.to(model.device)
        normal_world = torch.einsum("nhwj,nji->nhwi", torch.cat(normals), rotations)
        return Views(torch.cat(distances), torch.cat(valids), normal_world, x.rig, x.panorama_size)

    @torch.inference_mode()
    def surface_probability(self, chw: torch.Tensor) -> torch.Tensor:
        model = self._loaded()
        height, width = chw.shape[-2:]
        small = chw[None]
        if width > SKY_PASS_WIDTH:
            small = F.interpolate(small, size=(SKY_PASS_WIDTH // 2, SKY_PASS_WIDTH), mode="area")
        image = small.to(model.device, input_dtype(model))
        prob = model.forward(image, num_tokens=model.num_tokens_range[1], refine_steps=0)["mask"].float()
        prob = prob[:, 0] if prob.ndim == 4 else prob
        return F.interpolate(prob[:, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]

    def _loaded(self) -> MoGeModel:
        self.load()
        assert self.model is not None
        return self.model
