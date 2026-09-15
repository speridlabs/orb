from __future__ import annotations

import cv2
import torch
import numpy as np

SEED_PROBABILITY = 0.1
MIN_AREA_FRACTION = 0.0005
NEIGHBOUR_RADIUS_PX = 8


def filter_components(sky: torch.Tensor, probability: torch.Tensor) -> torch.Tensor:
    mask = sky.cpu().numpy().astype(np.uint8)
    prob = probability.float().cpu().numpy()
    count, raw_labels, raw_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1: return sky
    labels = np.asarray(raw_labels, dtype=np.int64)
    areas = np.asarray(raw_stats)[1:, cv2.CC_STAT_AREA]
    min_prob = np.full(count, np.inf, dtype=np.float32)
    np.minimum.at(min_prob, labels.reshape(-1), prob.reshape(-1))
    seeded = min_prob[1:] < SEED_PROBABILITY
    large = areas >= MIN_AREA_FRACTION * mask.size
    keep = np.concatenate([[False], seeded | large])
    kept = keep[labels]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEIGHBOUR_RADIUS_PX + 1,) * 2)
    near_kept = cv2.dilate(kept.astype(np.uint8), kernel).astype(bool)
    touching = np.zeros(count, dtype=bool)
    touching[np.unique(labels[near_kept & (mask > 0)])] = True
    keep |= touching
    keep[0] = False
    return torch.from_numpy(keep[labels]).to(sky.device)
