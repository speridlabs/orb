from __future__ import annotations

from typing import TYPE_CHECKING

import torch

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
    loaded = MoGe3Model.from_pretrained(checkpoint)
    if not isinstance(loaded, MoGe3Model): raise TypeError(f"not a MoGe-3 checkpoint: {type(loaded).__qualname__}")
    model = loaded.to(device).eval()
    if torch.cuda.get_device_capability(device) >= NATIVE_BF16_CAPABILITY:
        model.encoder.to(torch.bfloat16)
        model.enable_mixed_precision(torch.bfloat16)
    return model


def input_dtype(model: MoGeModel) -> torch.dtype:
    return model.dtype
