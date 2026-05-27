"""
Metric scale anchoring for ORB panorama depth.

ORB's SphereViT outputs scale-invariant distance (98th-percentile normalized
to ~1.0). This module recovers a metric scale by running MoGe v2 on a
front-facing perspective crop of the panorama and aligning the two predictions
over the overlap.

Pipeline (matches PaGeR's global-scale approach and MoGe-2's tangent-crop
convention, simplified to a single view):

    1. Sample a 90° front-view perspective crop from the panorama RGB.
    2. Run MoGe v2 on the crop → METRIC depth + validity mask.
    3. Sample the ORB scale-invariant distance map at the same crop region.
    4. Convert pano distance (radius from origin) → perspective depth (Z) via
       ``depth_Z = distance / ||ray_unnormalized||`` where
       ``ray_unnormalized = ((u - cx)/f, (v - cy)/f, 1)``.
    5. Compute ``scale = median(moge_depth / orb_persp_depth)`` over the valid
       overlap. Scale-only (no shift) is correct because ORB's output is
       strictly scale-invariant (no additive bias, see
       ``orb/model/vit_w_esphere.py:223``).
    6. Multiply the full ORB distance map by the scale → metric distance map.

All failures (MoGe import error, inference error, insufficient overlap,
out-of-range scale) fall back to scale=1.0 with a warning so the caller can
always trust the return value.

References:
    - PaGeR (ETH Zurich, 2026): single global log-scale head.
    - MoGe-2 (Microsoft, 2025): tangent-image fusion (we use just the front view).
"""

from __future__ import annotations

import os
import warnings
from typing import Tuple

import cv2
import numpy as np
import torch

from .colmap._read_write_model import Camera
from .colmap.utils import (
    compute_auto_image_size_from_pano,
    compute_camera_intrinsics,
    get_virtual_camera_rays,
    sample_panorama_perspective,
)

# Front-facing tangent-crop FOV. Matches MoGe-2's 90° icosahedron tangent
# convention. Hardcoded because changing it requires retesting the alignment.
_FRONT_FOV_DEG = 90.0
# Minimum number of valid overlap pixels for a trustworthy scale estimate.
_MIN_VALID_PIXELS = 1000
# Reasonable bounds for the metric scale factor. Anything outside means the
# overlap is degenerate (e.g., sky-only, mirror, near-zero predictions) so we
# fall back to 1.0 instead of trusting a wild value.
_SCALE_MIN = 1e-2
_SCALE_MAX = 1e2
# Drop pixels above this percentile of MoGe depth (sky / very-far outliers).
_FAR_PERCENTILE = 95.0
# HuggingFace ID for the biggest MoGe-2 variant (ViT-L + normals, 331M params).
DEFAULT_MOGE_MODEL_ID = "Ruicheng/moge-2-vitl-normal"


def load_moge_model(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    verbose: bool = False,
):
    """Load MoGe v2 from HuggingFace Hub.

    Args:
        model_id: HF model ID (default ``DEFAULT_MOGE_MODEL_ID``).
        device: Target device (e.g., ``accelerator.device``).
        dtype: Cast to ``torch.float16`` if requested; otherwise leave default.
        verbose: Print loading progress.

    Raises:
        ImportError: If the ``moge`` package is not installed.
    """
    # Force MoGe's vendored DINOv2 onto PyTorch's native SDPA instead of
    # xFormers' memory_efficient_attention. The precompiled xFormers kernels
    # cap at sm_90 (Hopper); on Blackwell (sm_120, RTX 50-series) the op
    # raises NotImplementedError. MoGe checks this env var at module-import
    # time, so it must be set BEFORE the import below to take effect.
    # ORB's own DINOv2 reads xFormers differently and is unaffected.
    os.environ.setdefault("XFORMERS_DISABLED", "1")

    try:
        from moge.model.v2 import MoGeModel  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(
            "MoGe v2 not installed. Install with:\n"
            "  pip install git+https://github.com/microsoft/MoGe.git\n"
            "Or pass `metric=False` to Orb(...) to skip metric anchoring."
        ) from e

    if verbose:
        print(f"Loading MoGe-2 '{model_id}' (first run downloads weights)...")

    model = MoGeModel.from_pretrained(model_id).to(device)
    if dtype == torch.float16:
        model = model.half()
    model.eval()

    if verbose:
        print(f"MoGe-2 ready on {device} ({dtype}).")

    return model


def _front_camera_for_pano(pano_h: int, pano_w: int) -> Tuple[Camera, np.ndarray]:
    """Build a SIMPLE_PINHOLE camera + ray grid for a 90° front-facing crop."""
    img_w, img_h = compute_auto_image_size_from_pano(pano_w, pano_h, _FRONT_FOV_DEG)
    intrinsics = compute_camera_intrinsics(img_w, img_h, _FRONT_FOV_DEG, _FRONT_FOV_DEG)
    camera = Camera(
        id=1,
        model="SIMPLE_PINHOLE",
        width=img_w,
        height=img_h,
        params=np.array(
            [intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]],
            dtype=np.float64,
        ),
    )
    rays_in_cam = get_virtual_camera_rays(camera)
    return camera, rays_in_cam


def _moge_metric_depth(
    crop_rgb: np.ndarray, moge_model, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Run MoGe v2 on an RGB crop.

    Args:
        crop_rgb: ``(H, W, 3)`` uint8 RGB.
        moge_model: Loaded ``MoGeModel`` instance.
        device: Target device for the input tensor.

    Returns:
        ``(depth_meters, valid_mask)`` where depth is ``(H, W)`` float32 in
        meters and ``valid_mask`` is ``(H, W)`` bool.
    """
    if crop_rgb.dtype != np.uint8:
        # Defensive: if caller passed float [0,1] keep as-is, else clip+cast.
        if crop_rgb.max() <= 1.0 + 1e-3:
            crop_rgb_u8 = np.clip(crop_rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            crop_rgb_u8 = np.clip(crop_rgb, 0, 255).astype(np.uint8)
    else:
        crop_rgb_u8 = crop_rgb

    crop = torch.from_numpy(crop_rgb_u8).to(device).float() / 255.0
    crop = crop.permute(2, 0, 1).contiguous()  # (3, H, W)

    use_fp16 = next(moge_model.parameters()).dtype == torch.float16
    output = moge_model.infer(
        crop,
        fov_x=_FRONT_FOV_DEG,
        use_fp16=use_fp16,
        resolution_level=9,
        apply_mask=True,
    )

    depth = output["depth"].detach().float().cpu().numpy()
    mask = output["mask"].detach().cpu().numpy().astype(bool)
    return depth, mask


def _pano_distance_to_persp_depth(
    pano_distance: np.ndarray, camera: Camera, rays_in_cam: np.ndarray
) -> np.ndarray:
    """Sample the panorama distance map at a front crop and convert to depth.

    Distance is the Euclidean radius from camera origin along each ray.
    For a perspective camera with unnormalized ray
    ``r = ((u - cx)/f, (v - cy)/f, 1)``, the surface point is ``distance * r̂``
    where ``r̂ = r / ||r||``. The depth (Z along optical axis) is therefore
    ``distance * r̂_z = distance * (1 / ||r||) = distance / ||r||``.
    """
    pano_2d = pano_distance[..., np.newaxis] if pano_distance.ndim == 2 else pano_distance
    persp_distance = sample_panorama_perspective(
        pano_image=pano_2d.astype(np.float32),
        camera=camera,
        cam_from_pano_r=np.eye(3, dtype=np.float64),
        rays_in_cam=rays_in_cam,
        interpolation=cv2.INTER_LINEAR,
    )
    if persp_distance.ndim == 3:
        persp_distance = persp_distance[..., 0]

    H, W = camera.height, camera.width
    f, cx, cy = (
        float(camera.params[0]),
        float(camera.params[1]),
        float(camera.params[2]),
    )
    ys, xs = np.indices((H, W), dtype=np.float64)
    xs += 0.5
    ys += 0.5
    x_n = (xs - cx) / f
    y_n = (ys - cy) / f
    ray_norm = np.sqrt(x_n * x_n + y_n * y_n + 1.0).astype(np.float32)

    return persp_distance / ray_norm


def compute_metric_scale_factor(
    pano_rgb: np.ndarray,
    pano_distance: np.ndarray,
    moge_model,
    device: torch.device,
    verbose: bool = False,
) -> float:
    """Estimate the scalar that converts ORB scale-invariant pano distance to metric.

    Returns:
        Multiplicative scale factor. ``metric_distance = pano_distance * scale``.
        On any failure (bad input, MoGe error, insufficient overlap, out-of-range
        scale) returns 1.0 with a warning.
    """
    if pano_rgb.ndim != 3 or pano_rgb.shape[2] != 3:
        warnings.warn(
            f"Metric anchor: pano_rgb must be (H, W, 3); got {pano_rgb.shape}. "
            "Falling back to scale=1.0."
        )
        return 1.0

    pano_h, pano_w = pano_distance.shape[:2]
    if pano_w != pano_h * 2:
        warnings.warn(
            f"Metric anchor: pano distance shape {pano_distance.shape} is not 2:1. "
            "Falling back to scale=1.0."
        )
        return 1.0

    if pano_rgb.shape[:2] != (pano_h, pano_w):
        # Downstream sampling needs matching shapes; if the RGB pano is at a
        # different resolution, resize it to the distance-map grid.
        pano_rgb = cv2.resize(pano_rgb, (pano_w, pano_h), interpolation=cv2.INTER_AREA)

    camera, rays_in_cam = _front_camera_for_pano(pano_h, pano_w)

    # ORB side: sample distance map at the front crop, convert to perspective depth.
    orb_depth = _pano_distance_to_persp_depth(pano_distance, camera, rays_in_cam)

    # MoGe side: sample RGB at the same crop, run MoGe, get metric depth.
    persp_rgb = sample_panorama_perspective(
        pano_image=pano_rgb,
        camera=camera,
        cam_from_pano_r=np.eye(3, dtype=np.float64),
        rays_in_cam=rays_in_cam,
        interpolation=cv2.INTER_LINEAR,
    )
    try:
        moge_depth, moge_mask = _moge_metric_depth(persp_rgb, moge_model, device)
    except Exception as e:  # noqa: BLE001 - MoGe is third-party; any failure is non-fatal
        warnings.warn(
            f"Metric anchor: MoGe inference failed ({type(e).__name__}: {e}). "
            "Falling back to scale=1.0."
        )
        return 1.0

    # Overlap mask: both sides finite + positive, MoGe valid, drop sky/far outliers.
    valid = (
        moge_mask
        & np.isfinite(moge_depth)
        & np.isfinite(orb_depth)
        & (moge_depth > 0.0)
        & (orb_depth > 0.0)
    )
    if valid.any():
        far_cutoff = np.percentile(moge_depth[valid], _FAR_PERCENTILE)
        valid &= moge_depth < far_cutoff

    n_valid = int(valid.sum())
    if n_valid < _MIN_VALID_PIXELS:
        warnings.warn(
            f"Metric anchor: only {n_valid} valid overlap pixels (< {_MIN_VALID_PIXELS}). "
            "Falling back to scale=1.0."
        )
        return 1.0

    ratios = moge_depth[valid] / orb_depth[valid]
    scale = float(np.median(ratios))

    if not np.isfinite(scale) or not (_SCALE_MIN <= scale <= _SCALE_MAX):
        warnings.warn(
            f"Metric anchor: computed scale {scale!r} out of bounds "
            f"[{_SCALE_MIN}, {_SCALE_MAX}]. Falling back to scale=1.0."
        )
        return 1.0

    if verbose:
        print(
            f"Metric anchor: scale={scale:.4f} from {n_valid} overlap pixels "
            f"(median over {len(ratios)} ratios)."
        )

    return scale
