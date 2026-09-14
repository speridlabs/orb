from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def write_rgb(path: Path, rgb: torch.Tensor) -> None:
    array = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def write_float(path: Path, values: torch.Tensor) -> None:
    cv2.imwrite(str(path), values.float().cpu().numpy().astype(np.float32))


def write_mask(path: Path, mask: torch.Tensor) -> None:
    cv2.imwrite(str(path), mask.to(torch.uint8).cpu().numpy() * 255)


def write_normal(path: Path, normal: torch.Tensor) -> None:
    array = ((normal.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))


def write_depth_preview(path: Path, distance: torch.Tensor, valid: torch.Tensor) -> None:
    d = distance.float().cpu().numpy()
    v = valid.cpu().numpy() & np.isfinite(d) & (d > 0)
    lo, hi = (np.quantile(d[v], [0.02, 0.98]) if v.any() else (0.0, 1.0))
    normalized = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    preview = cv2.applyColorMap((255 * (1 - normalized)).astype(np.uint8), cv2.COLORMAP_TURBO)
    preview[~v] = 0
    cv2.imwrite(str(path), preview)
