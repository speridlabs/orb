from __future__ import annotations

import torch

POLE_BAND_RATIO = 0.05


def smooth_nadir(distance: torch.Tensor, ratio: float = POLE_BAND_RATIO) -> torch.Tensor:
    height = distance.shape[0]
    band = int(height * ratio)
    if band == 0: return distance
    out = distance.clone()
    reference = distance[-3:, :].reshape(-1) if band > 3 else distance[-1, :]
    reference = reference[torch.isfinite(reference) & (reference > 0)]
    if reference.numel() == 0: return out
    out[-1, :] = _trimmed_mean(reference, 0.1, 0.9)
    for i in range(1, band):
        y = height - 1 - i
        row = distance[y, :]
        valid = row[torch.isfinite(row) & (row > 0)]
        if valid.numel() == 0: continue
        weight = (band - i) / band
        out[y, :] = (1.0 - weight) * row + weight * _iqr_mean(valid)
    return out


def _trimmed_mean(values: torch.Tensor, lo_q: float, hi_q: float) -> torch.Tensor:
    lo, hi = torch.quantile(values, torch.tensor([lo_q, hi_q], device=values.device))
    kept = values[(values >= lo) & (values <= hi)]
    return kept.mean() if kept.numel() else values.median()


def _iqr_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 1: return values[0]
    q25, q75 = torch.quantile(values, torch.tensor([0.25, 0.75], device=values.device))
    iqr = q75 - q25
    inliers = values[(values >= q25 - 1.5 * iqr) & (values <= q75 + 1.5 * iqr)]
    return inliers.mean() if inliers.numel() else values.median()
