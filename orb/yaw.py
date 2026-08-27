"""Conservative yaw canonicalization for equirectangular panoramas."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class YawConfig:
    # Empirical defaults validated on indoor and outdoor panoramas.
    path_start_floor_heights: float = 0.35
    path_end_floor_heights: float = 3.0
    path_samples: int = 28
    footprint_samples: int = 5
    body_radius_floor_heights: float = 0.16
    support_radius_tolerance: float = 0.16
    support_height_tolerance: float = 0.18
    support_alignment_min: float = 0.72
    support_fraction_min: float = 0.86
    tube_radius_floor_heights: float = 0.14
    tube_levels_floor_heights: tuple[float, ...] = (-0.15, 0.15, 0.45, 0.72)
    required_clearance_floor_heights: float = 1.0
    structural_bin_deg: float = 0.5
    structural_refine_band_deg: float = 7.0
    structural_support_min: float = 0.08
    improvement_ratio: float = 1.2
    axis_confidence_min: float = 0.12
    no_op_deadband_deg: float = 1.0


@dataclass(frozen=True)
class HeadingScore:
    yaw_deg: float
    admissible: bool
    support_fraction: float
    normalized_height_error: float
    floor_alignment: float
    tube_clearance_floor_heights: float
    supported_reach_floor_heights: float
    score: float
    reason: str


@dataclass(frozen=True)
class CandidateScore:
    yaw_deg: float
    signed_yaw_deg: float
    combined_score: float
    low: HeadingScore
    high: HeadingScore


@dataclass(frozen=True)
class YawDecision:
    verdict: str
    reason: str
    axis_phase_deg: float
    yaw_deg: float
    shift_px: int
    applied_roll_deg: float
    axis_confidence: float
    structural_support: float
    current_score: float
    best_score: float
    candidates: tuple[CandidateScore, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def roll_panorama(array: np.ndarray, shift_px: int) -> np.ndarray:
    """Return an exact circular horizontal roll without mutating the input."""
    if array.ndim not in (2, 3):
        raise ValueError(f"Expected HW or HWC array, got {array.shape}")
    return np.roll(array, int(shift_px), axis=1).copy()


def yaw_to_shift(yaw_deg: float, width: int) -> int:
    """Convert a source yaw into the opposite pixel roll that centers it."""
    if width <= 0:
        raise ValueError("Width must be positive")
    return int(round(-float(yaw_deg) * width / 360.0))


def shift_to_degrees(shift_px: int, width: int) -> float:
    if width <= 0:
        raise ValueError("Width must be positive")
    return 360.0 * int(shift_px) / width


def select_yaw(
    low_distance: np.ndarray,
    high_distance: np.ndarray,
    width: int,
    config: YawConfig = YawConfig(),
) -> YawDecision:
    """Choose a canonical yaw from two scale-invariant ORB distance maps."""
    low = _normalize_distance(low_distance)
    high = _normalize_distance(high_distance)
    low_normals = _radial_normals(low)
    high_normals = _radial_normals(high)
    low_floor = _estimate_floor(low, low_normals)
    high_floor = _estimate_floor(high, high_normals)
    axis_phase_deg, structural_support = _structural_axis(high, high_normals, config)

    candidates = tuple(
        _score_candidate(
            low,
            high,
            low_normals,
            high_normals,
            low_floor,
            high_floor,
            (axis_phase_deg + 90.0 * index) % 360.0,
            config,
        )
        for index in range(4)
    )
    axes = []
    for first, second in ((0, 2), (1, 3)):
        members = (candidates[first], candidates[second])
        winner = max(
            members,
            key=lambda item: (item.combined_score, -abs(item.signed_yaw_deg)),
        )
        axes.append((max(item.combined_score for item in members), winner))
    axes.sort(key=lambda item: item[0], reverse=True)
    (best_score, chosen), (other_score, _) = axes
    axis_confidence = (
        (best_score - other_score) / max(best_score, 1e-8)
        if best_score > 0
        else 0.0
    )

    current_low = _score_heading(low, low_normals, low_floor, 0.0, config)
    current_high = _score_heading(high, high_normals, high_floor, 0.0, config)
    current_score = (
        min(current_low.score, current_high.score)
        if current_low.admissible and current_high.admissible
        else 0.0
    )
    improvement = best_score / max(current_score, 1e-8)
    yaw_deg = chosen.signed_yaw_deg

    if best_score <= 0:
        verdict, reason, yaw_deg = "refused", "no_admissible_axis", 0.0
    elif abs(yaw_deg) <= config.no_op_deadband_deg:
        verdict, reason, yaw_deg = "unchanged", "within_deadband", 0.0
    elif current_low.admissible and current_high.admissible and improvement < config.improvement_ratio:
        verdict, reason, yaw_deg = "unchanged", "minimum_intervention", 0.0
    elif axis_confidence < config.axis_confidence_min:
        verdict, reason, yaw_deg = "refused", "ambiguous_axis", 0.0
    else:
        verdict, reason = "canonicalized", "structural_supported_axis"

    shift_px = yaw_to_shift(yaw_deg, width)
    return YawDecision(
        verdict=verdict,
        reason=reason,
        axis_phase_deg=axis_phase_deg,
        yaw_deg=yaw_deg,
        shift_px=shift_px,
        applied_roll_deg=shift_to_degrees(shift_px, width),
        axis_confidence=axis_confidence,
        structural_support=structural_support,
        current_score=current_score,
        best_score=best_score,
        candidates=candidates,
    )


def refused_decision(reason: str) -> YawDecision:
    return YawDecision(
        verdict="refused",
        reason=reason,
        axis_phase_deg=0.0,
        yaw_deg=0.0,
        shift_px=0,
        applied_roll_deg=0.0,
        axis_confidence=0.0,
        structural_support=0.0,
        current_score=0.0,
        best_score=0.0,
        candidates=(),
    )


def _normalize_distance(distance: np.ndarray) -> np.ndarray:
    value = np.asarray(distance, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"Expected a 2D distance map, got {value.shape}")
    valid = np.isfinite(value) & (value > 1e-6)
    if valid.mean() < 0.5:
        raise ValueError("Distance map has insufficient valid support")
    output = value / float(np.median(value[valid]))
    output[~valid] = np.nan
    return output


def _erp_rays(height: int, width: int) -> np.ndarray:
    pitch = ((np.arange(height, dtype=np.float32) + 0.5) / height - 0.5) * np.pi
    yaw = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2 * np.pi
    sp, cp = np.sin(pitch)[:, None], np.cos(pitch)[:, None]
    sy, cy = np.sin(yaw)[None, :], np.cos(yaw)[None, :]
    return np.stack(
        (sy * cp, np.broadcast_to(sp, (height, width)), cy * cp),
        axis=-1,
    )


def _radial_normals(distance: np.ndarray) -> np.ndarray:
    points = _erp_rays(*distance.shape) * distance[..., None]
    tangent_v = np.gradient(points, axis=0)
    tangent_u = (np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)) * 0.5
    normals = np.cross(tangent_v, tangent_u)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    rays = _erp_rays(*distance.shape)
    normals[np.sum(normals * rays, axis=-1) > 0] *= -1
    invalid = ~np.isfinite(distance) | ~np.isfinite(normals).all(axis=-1)
    normals[invalid] = 0
    return normals.astype(np.float32)


def _structural_axis(
    distance: np.ndarray,
    normals: np.ndarray,
    config: YawConfig,
) -> tuple[float, float]:
    rays = _erp_rays(*distance.shape)
    valid = (
        np.isfinite(distance)
        & (distance > 0.02)
        & (np.abs(normals[..., 1]) < 0.35)
        & (np.abs(rays[..., 1]) < np.sin(np.deg2rad(50)))
        & (np.linalg.norm(normals, axis=-1) > 0.5)
    )
    if int(valid.sum()) < 1024:
        raise ValueError("Structural support is insufficient")
    selected_normals = normals[valid]
    yaw = np.degrees(
        np.arctan2(selected_normals[:, 0], selected_normals[:, 2])
    ) % 90.0
    bins = max(1, int(round(90.0 / config.structural_bin_deg)))
    histogram, edges = np.histogram(yaw, bins=bins, range=(0.0, 90.0))
    index = int(histogram.argmax())
    peak = 0.5 * (edges[index] + edges[index + 1])
    delta = (yaw - peak + 45.0) % 90.0 - 45.0
    selected = np.abs(delta) < config.structural_refine_band_deg
    support = float(selected.mean())
    if support < config.structural_support_min:
        raise ValueError(f"Structural yaw is weak: {support:.6f}")
    angle = np.deg2rad(yaw[selected] * 4.0)
    phase = (
        np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 4.0
    ) % 90.0
    return float(phase), support


def _estimate_floor(distance: np.ndarray, normals: np.ndarray) -> float:
    rays = _erp_rays(*distance.shape)
    points = rays * distance[..., None]
    valid = (
        np.isfinite(distance)
        & (rays[..., 1] > np.sin(np.deg2rad(50)))
        & (np.abs(normals[..., 1]) >= 0.72)
    )
    if int(valid.sum()) < 128:
        raise ValueError("Floor support is insufficient")
    heights = points[..., 1][valid]
    low, high = np.quantile(heights, (0.15, 0.85))
    trimmed = heights[(heights >= low) & (heights <= high)]
    floor_height = float(np.median(trimmed))
    if not np.isfinite(floor_height) or floor_height <= 1e-4:
        raise ValueError("Invalid floor height")
    return floor_height


def _sample_erp(image: np.ndarray, directions: np.ndarray) -> np.ndarray:
    value = np.asarray(image)
    yaw = np.arctan2(directions[..., 0], directions[..., 2])
    pitch = np.arcsin(np.clip(directions[..., 1], -1, 1))
    height, width = value.shape[:2]
    x = (yaw / (2 * np.pi) + 0.5) * width - 0.5
    y = np.clip((pitch / np.pi + 0.5) * height - 0.5, 0, height - 1)
    x0f, y0f = np.floor(x), np.floor(y)
    x0, y0 = x0f.astype(np.int64) % width, y0f.astype(np.int64)
    x1, y1 = (x0 + 1) % width, np.minimum(y0 + 1, height - 1)
    wx, wy = x - x0f, y - y0f
    tail = (1,) * max(value.ndim - 2, 0)
    wx = wx.reshape(wx.shape + tail)
    wy = wy.reshape(wy.shape + tail)
    return (
        value[y0, x0] * (1 - wx) * (1 - wy)
        + value[y0, x1] * wx * (1 - wy)
        + value[y1, x0] * (1 - wx) * wy
        + value[y1, x1] * wx * wy
    )


def _score_candidate(
    low: np.ndarray,
    high: np.ndarray,
    low_normals: np.ndarray,
    high_normals: np.ndarray,
    low_floor: float,
    high_floor: float,
    yaw_deg: float,
    config: YawConfig,
) -> CandidateScore:
    low_score = _score_heading(low, low_normals, low_floor, yaw_deg, config)
    high_score = _score_heading(high, high_normals, high_floor, yaw_deg, config)
    combined = (
        min(low_score.score, high_score.score)
        if low_score.admissible and high_score.admissible
        else 0.0
    )
    return CandidateScore(
        yaw_deg=yaw_deg,
        signed_yaw_deg=float((yaw_deg + 180.0) % 360.0 - 180.0),
        combined_score=combined,
        low=low_score,
        high=high_score,
    )


def _score_heading(
    distance: np.ndarray,
    normals: np.ndarray,
    floor_height: float,
    yaw_deg: float,
    config: YawConfig,
) -> HeadingScore:
    yaw = np.deg2rad(yaw_deg)
    forward = np.array((np.sin(yaw), 0.0, np.cos(yaw)), np.float32)
    lateral = np.array((np.cos(yaw), 0.0, -np.sin(yaw)), np.float32)
    distances = np.linspace(
        config.path_start_floor_heights * floor_height,
        config.path_end_floor_heights * floor_height,
        config.path_samples,
    )
    offsets = np.linspace(
        -config.body_radius_floor_heights * floor_height,
        config.body_radius_floor_heights * floor_height,
        config.footprint_samples,
    )
    centers = distances[:, None, None] * forward + offsets[None, :, None] * lateral
    targets = centers.copy()
    targets[..., 1] = floor_height
    target_radius = np.linalg.norm(targets, axis=-1)
    directions = targets / np.maximum(target_radius[..., None], 1e-8)
    surface_radius = _sample_erp(distance, directions)
    surface_normals = _sample_erp(normals, directions)
    surface_points = directions * surface_radius[..., None]
    known = np.isfinite(surface_radius) & (surface_radius > 1e-6)
    radius_error = np.abs(surface_radius - target_radius) / np.maximum(
        target_radius,
        1e-6,
    )
    height_error = np.abs(surface_points[..., 1] - floor_height) / floor_height
    floor_alignment = np.abs(surface_normals[..., 1])
    supported = (
        known
        & (radius_error <= config.support_radius_tolerance)
        & (height_error <= config.support_height_tolerance)
        & (floor_alignment >= config.support_alignment_min)
    )
    per_step = supported.mean(axis=1)
    support_fraction = float(per_step.mean())
    prefix = np.cumprod(per_step >= config.support_fraction_min)
    supported_reach = (
        float(distances[int(prefix.sum()) - 1] / floor_height)
        if prefix.sum()
        else 0.0
    )

    tube_offsets = np.linspace(
        -config.tube_radius_floor_heights * floor_height,
        config.tube_radius_floor_heights * floor_height,
        3,
    )
    levels = np.asarray(config.tube_levels_floor_heights, np.float32) * floor_height
    tube = distances[:, None, None, None] * forward
    tube = tube + tube_offsets[None, :, None, None] * lateral
    tube = np.broadcast_to(
        tube,
        (len(distances), len(tube_offsets), len(levels), 3),
    ).copy()
    tube[..., 1] = levels[None, None, :]
    tube_radius = np.linalg.norm(tube, axis=-1)
    tube_directions = tube / np.maximum(tube_radius[..., None], 1e-8)
    obstacle_radius = _sample_erp(distance, tube_directions)
    tube_known = np.isfinite(obstacle_radius) & (obstacle_radius > 1e-6)
    collision = tube_known & (tube_radius >= obstacle_radius * 0.98)
    blocked = collision.any(axis=(1, 2)) | ~tube_known.all(axis=(1, 2))
    first_block = int(np.argmax(blocked)) if blocked.any() else len(distances)
    tube_clearance = (
        float(distances[max(first_block - 1, 0)] / floor_height)
        if first_block
        else 0.0
    )

    normalized_height_error = (
        float(np.nanmedian(height_error)) if known.any() else float("inf")
    )
    alignment = float(np.nanmedian(floor_alignment)) if known.any() else 0.0
    admissible = (
        support_fraction >= config.support_fraction_min
        and supported_reach >= config.required_clearance_floor_heights
        and tube_clearance >= config.required_clearance_floor_heights
    )
    reason = "ok" if admissible else (
        "support" if support_fraction < config.support_fraction_min else "clearance"
    )
    score = (
        min(supported_reach, tube_clearance) * support_fraction * alignment
        if admissible
        else 0.0
    )
    return HeadingScore(
        yaw_deg=float(yaw_deg % 360.0),
        admissible=admissible,
        support_fraction=support_fraction,
        normalized_height_error=normalized_height_error,
        floor_alignment=alignment,
        tube_clearance_floor_heights=tube_clearance,
        supported_reach_floor_heights=supported_reach,
        score=float(score),
        reason=reason,
    )
