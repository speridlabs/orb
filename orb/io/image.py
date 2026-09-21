from __future__ import annotations

import cv2
import torch
import numpy as np

from pathlib import Path
from collections.abc import Sequence

from orb.errors import ImageWriteError

JPEG_PARAMS = (cv2.IMWRITE_JPEG_QUALITY, 95)
PREVIEW_RANGE = (0.02, 0.98)
PREVIEW_SAMPLE = 1_000_000


def write_image(path: Path, array: np.ndarray, params: Sequence[int] = ()) -> None:
    if not cv2.imwrite(str(path), array, list(params)): raise ImageWriteError(str(path))


def write_rgb(path: Path, rgb: torch.Tensor) -> None:
    write_image(path, rgb_bytes(rgb), JPEG_PARAMS)


def write_float(path: Path, values: torch.Tensor) -> None:
    write_image(path, float_map(values))


def write_mask(path: Path, mask: torch.Tensor) -> None:
    write_image(path, mask_bytes(mask))


def write_normal(path: Path, normal: torch.Tensor) -> None:
    write_image(path, normal_bytes(normal))


def write_depth_preview(path: Path, distance: torch.Tensor, valid: torch.Tensor) -> None:
    write_image(path, depth_preview(distance, valid))


def rgb_bytes(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0, 1) * 255).round().to(torch.uint8)[..., [2, 1, 0]].numpy(force=True)


def float_map(values: torch.Tensor) -> np.ndarray:
    return values.float().numpy(force=True)


def mask_bytes(mask: torch.Tensor) -> np.ndarray:
    return (mask.to(torch.uint8) * 255).numpy(force=True)


def normal_bytes(normal: torch.Tensor) -> np.ndarray:
    return ((normal.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[..., [2, 1, 0]].numpy(force=True)


def depth_preview(distance: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    finite = valid & torch.isfinite(distance) & (distance > 0)
    lo, hi = _preview_range(distance[finite])
    index = (255 * (1 - ((distance - lo) / max(hi - lo, 1e-6)).clamp(0, 1))).to(torch.long)
    black = torch.zeros(3, dtype=torch.uint8, device=distance.device)
    return torch.where(finite[..., None], _turbo(distance.device)[index], black).numpy(force=True)


def _preview_range(sample: torch.Tensor) -> tuple[float, float]:
    if sample.numel() == 0: return 0.0, 1.0
    step = -(-sample.numel() // PREVIEW_SAMPLE)
    lo, hi = torch.quantile(sample[::step], torch.tensor(PREVIEW_RANGE, device=sample.device)).tolist()
    return float(lo), float(hi)


def _turbo(device: torch.device) -> torch.Tensor:
    ramp = np.arange(256, dtype=np.uint8)[None]
    return torch.from_numpy(cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)[0]).to(device)
