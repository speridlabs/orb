from __future__ import annotations

import torch

from pathlib import Path
from typing import TYPE_CHECKING
from huggingface_hub import hf_hub_download

from orb.errors import CudaRequiredError

if TYPE_CHECKING:
    from moge.model.v3 import MoGeModel

CHECKPOINT = "Ruicheng/moge-3-vitl"
NATIVE_BF16_CAPABILITY = (8, 0)


def load_moge3(device: torch.device, checkpoint: str = CHECKPOINT) -> MoGeModel:
    from moge.model.v3 import MoGeModel

    class MoGe3Model(MoGeModel):
        @property
        def dtype(self) -> torch.dtype:
            return next(self.neck.parameters()).dtype

    if device.type != "cuda": raise CudaRequiredError("MoGe-3")
    state = torch.load(checkpoint_path(checkpoint), map_location="cpu", weights_only=True)
    with torch.device("meta"), CpuLinspace():
        model = MoGe3Model(**state["model_config"])
    model.load_state_dict(state["model"], strict=False, assign=True)
    model = model.to(device).eval()
    if torch.cuda.get_device_capability(device) >= NATIVE_BF16_CAPABILITY:
        model.encoder.to(torch.bfloat16)
        model.enable_mixed_precision(torch.bfloat16)
    return model


def checkpoint_path(checkpoint: str) -> Path:
    path = Path(checkpoint)
    return path if path.exists() else Path(hf_hub_download(checkpoint, "model.pt"))


def input_dtype(model: MoGeModel) -> torch.dtype:
    return model.dtype


class CpuLinspace:
    def __enter__(self) -> None:
        self.original = torch.linspace
        torch.linspace = lambda *args, **kwargs: self.original(*args, **{**kwargs, "device": "cpu"})

    def __exit__(self, *exc: object) -> None:
        torch.linspace = self.original
