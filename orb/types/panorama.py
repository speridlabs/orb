from __future__ import annotations

import torch
import numpy as np
import torch.nn.functional as F

from PIL import Image
from pathlib import Path
from dataclasses import dataclass

from orb.errors import InvalidPanoramaError, UnsupportedInputError


@dataclass(frozen=True, slots=True)
class Panorama:
    rgb: torch.Tensor

    def __post_init__(self) -> None:
        shape = tuple(self.rgb.shape)
        if self.rgb.ndim != 3 or shape[2] != 3 or shape[1] != 2 * shape[0]: raise InvalidPanoramaError(shape)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def device(self) -> torch.device:
        return self.rgb.device

    @property
    def chw(self) -> torch.Tensor:
        return self.rgb.permute(2, 0, 1)

    @staticmethod
    def parse(source: object, device: torch.device | str) -> Panorama:
        if isinstance(source, Panorama): return Panorama(source.rgb.to(device))
        return Panorama(_to_rgb_tensor(source).to(device))

    def limit(self, max_width: int) -> Panorama:
        return self if self.width <= max_width else self.resized(max_width)

    def resized(self, width: int) -> Panorama:
        if width == self.width: return self
        resized = F.interpolate(self.chw[None], size=(width // 2, width), mode="bilinear", align_corners=False)[0]
        return Panorama(resized.permute(1, 2, 0).contiguous())

    def to_uint8(self) -> np.ndarray:
        return (self.rgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


type PanoramaLike = Panorama | str | Path | Image.Image | np.ndarray | torch.Tensor


def _to_rgb_tensor(source: object) -> torch.Tensor:
    if isinstance(source, str | Path): return _from_array(np.asarray(Image.open(source).convert("RGB")))
    if isinstance(source, Image.Image): return _from_array(np.asarray(source.convert("RGB")))
    if isinstance(source, np.ndarray): return _from_array(source)
    if isinstance(source, torch.Tensor): return _from_tensor(source)
    raise UnsupportedInputError(type(source))


def _from_array(array: np.ndarray) -> torch.Tensor:
    return _from_tensor(torch.from_numpy(np.array(array, copy=True)))


def _from_tensor(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.detach()
    if t.ndim == 4: t = t[0]
    if t.ndim == 3 and t.shape[0] == 3 and t.shape[2] != 3: t = t.permute(1, 2, 0)
    t = t.float()
    if t.max() > 1.5: t = t / 255.0
    return t.contiguous()
