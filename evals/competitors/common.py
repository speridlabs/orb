import cv2
import numpy as np

from pathlib import Path
from typing import Final
from numpy.typing import NDArray
from dataclasses import asdict, dataclass

EVAL_SIZE: Final = (2560, 1280)
DEPTH_RANGE: Final = (0.3, 70.0)
@dataclass(frozen=True, slots=True)
class DepthScore:
    metric_absrel: float
    metric_delta1: float
    median_absrel: float
    median_delta1: float
    median_scale: float
    log_absrel: float
    log_delta1: float
    log_scale: float
    excluded_fraction: float
    valid_fraction: float

    def json(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AffineDisparityScore:
    absrel: float
    delta1: float
    scale: float
    shift: float

    def json(self) -> dict[str, float]:
        return asdict(self)


def resize_map(values: NDArray[np.generic]) -> NDArray[np.float32]:
    resized = cv2.resize(values.astype(np.float32), EVAL_SIZE, interpolation=cv2.INTER_NEAREST)
    return np.asarray(resized, dtype=np.float32)


def load_map(path: Path) -> NDArray[np.float32]:
    return resize_map(np.load(path))


def read_rgb(path: Path) -> NDArray[np.uint8]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None: raise FileNotFoundError(path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, EVAL_SIZE, interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def score_depth(
    pred: NDArray[np.float32], gt: NDArray[np.float32], excluded: NDArray[np.bool_]
) -> DepthScore:
    base_valid = np.isfinite(gt) & (gt > DEPTH_RANGE[0]) & (gt < DEPTH_RANGE[1])
    valid = base_valid & np.isfinite(pred) & (pred > 0) & ~excluded
    gt_valid = gt[valid].astype(np.float64)
    pred_valid = pred[valid].astype(np.float64)
    median_scale = float(np.median(gt_valid / pred_valid))
    log_scale = float(np.exp(np.median(np.log(gt_valid) - np.log(pred_valid))))
    metric_absrel, metric_delta1 = _error_metrics(pred_valid, gt_valid)
    median_absrel, median_delta1 = _error_metrics(pred_valid * median_scale, gt_valid)
    log_absrel, log_delta1 = _error_metrics(pred_valid * log_scale, gt_valid)
    return DepthScore(
        metric_absrel=metric_absrel,
        metric_delta1=metric_delta1,
        median_absrel=median_absrel,
        median_delta1=median_delta1,
        median_scale=median_scale,
        log_absrel=log_absrel,
        log_delta1=log_delta1,
        log_scale=log_scale,
        excluded_fraction=float(excluded.mean()),
        valid_fraction=float(valid.mean()),
    )


def affine_disparity_score(
    disparity: NDArray[np.float32], gt: NDArray[np.float32], excluded: NDArray[np.bool_]
) -> AffineDisparityScore:
    valid = (
        np.isfinite(gt)
        & (gt > DEPTH_RANGE[0])
        & (gt < DEPTH_RANGE[1])
        & np.isfinite(disparity)
        & ~excluded
    )
    disp_valid = disparity[valid].astype(np.float64)
    target = 1.0 / gt[valid].astype(np.float64)
    centered = disp_valid - disp_valid.mean()
    scale = float(np.dot(centered, target - target.mean()) / np.dot(centered, centered))
    shift = float(target.mean() - scale * disp_valid.mean())
    fitted_disparity = scale * disp_valid + shift
    positive = fitted_disparity > 0
    absrel, delta1 = _error_metrics(1.0 / fitted_disparity[positive], 1.0 / target[positive])
    return AffineDisparityScore(absrel=absrel, delta1=delta1, scale=scale, shift=shift)


def _error_metrics(pred: NDArray[np.float64], gt: NDArray[np.float64]) -> tuple[float, float]:
    absrel = float(np.mean(np.abs(pred - gt) / gt))
    ratio = np.maximum(pred / gt, gt / pred)
    return absrel, float(np.mean(ratio < 1.25))
