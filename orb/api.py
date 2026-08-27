"""
Simple API for ORB depth prediction.

Usage:
    from orb import OrbPredictor

    # Context manager (automatic cleanup)
    with OrbPredictor() as predictor:
        distance = predictor.predict('panorama.png')

    # Explicit cleanup
    predictor = OrbPredictor()
    distance = predictor.predict('panorama.png')
    predictor.unload()

    # One-liner
    from orb import predict_pano_depth
    distance = predict_pano_depth('panorama.png')

    # Save depth and normal maps
    with OrbPredictor() as predictor:
        results = predictor.predict_and_save(
            'panorama.png',
            output_dir='outputs',
            save_depth_image=True,      # Float32 TIFF for geometry (original scale)
            save_normal_image=True,     # RGB normal map
            save_visualization=True,    # Colored visualization
            save_pointcloud=True        # 3D point cloud (.ply)
        )
        print(f"Depth saved to: {results['depth_image_path']}")
        print(f"Normal map saved to: {results['normal_image_path']}")
"""

import os
import torch
import numpy as np
from PIL import Image
from datetime import timedelta
from typing import Union, Optional, Tuple, Dict

from contextlib import nullcontext
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed

from .model.spherevit import SphereViT

from .metric import DEFAULT_MOGE_MODEL_ID, compute_metric_scale_factor, load_moge_model
from .utils.vis import colorize_distance
from .utils.meta import ModelLifecycleMeta
from .utils.io import read_cv2_image, torch_transform, tensorize, read_mask
from .utils.distance import distance_to_points, points_to_normal, points_to_ply
from .yaw import refused_decision, roll_panorama, select_yaw


class Orb(metaclass=ModelLifecycleMeta):
    """Simple wrapper for ORB 360° panorama depth prediction with memory management."""

    # Type hints for methods injected by ModelLifecycleMeta
    # These are implemented by the metaclass but declared here for type checkers
    def unload(self) -> None: ...
    def reload(self) -> None: ...
    def is_loaded(self) -> bool: ...
    def get_memory_usage(self) -> dict: ...
    def __enter__(self) -> "Orb": ...
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool: ...

    def __init__(
        self,
        min_pixels: int = 580000,
        max_pixels: int = 620000,
        mixed_precision: str = "fp16",
        seed: int = 42,
        verbose: bool = False,
        metric: bool = True,
        moge_model_id: str = DEFAULT_MOGE_MODEL_ID,
        lazy_load_moge: bool = False,
        canonicalize_yaw: bool = False,
    ):
        """
        Initialize ORB panorama geometry predictor.

        Args:
            min_pixels: Minimum image pixels for processing (default: 580000)
            max_pixels: Maximum image pixels for processing (default: 620000)
            mixed_precision: Mixed precision mode ('fp16', 'bf16', 'no')
                           Use 'fp16' for GPU, 'no' for CPU
            seed: Random seed for reproducibility
            verbose: Print initialization info
            metric: If True (default), rescale the predicted scale-invariant
                distance map to metric scale (meters) using a MoGe v2 reference
                on a front-view crop of the panorama. Per-call control is
                available via the `metric` kwarg on `predict()` and
                `predict_multiple()`.
            moge_model_id: HuggingFace ID of the MoGe v2 checkpoint used as the
                metric reference. Defaults to `Ruicheng/moge-2-vitl-normal`
                (the biggest variant, 331M params, ViT-L + normals).
            lazy_load_moge: If False (default), MoGe is loaded eagerly here so
                the first `predict(metric=True)` call has no extra latency. If
                True, MoGe is loaded on first metric inference - saves VRAM
                when the user mostly calls `metric=False`.
            canonicalize_yaw: If True, align a supported structural axis with
                panorama front before the final prediction.
        """
        self.verbose = verbose
        self.config = self._create_config(min_pixels, max_pixels, mixed_precision)
        self.accelerator = self._init_accelerator()
        self.model = self._load_model()
        self.metric = metric
        self.canonicalize_yaw = canonicalize_yaw
        self.moge_model_id = moge_model_id
        self.lazy_load_moge = lazy_load_moge
        self.moge_model = None
        if metric and not lazy_load_moge:
            self._ensure_moge_loaded()
        self._is_loaded = True
        set_seed(seed)

        if self.verbose:
            device_name = self.accelerator.device
            print(f"ORB initialized on device: {device_name}")
            print(f"Model dtype: {self.config['spherevit']['dtype']}")
            print(f"Image size range: {min_pixels} - {max_pixels} pixels")
            print(f"Approx. panorama size range: {int(np.sqrt(min_pixels*2))} x {int(np.sqrt(min_pixels))} to {int(np.sqrt(max_pixels*2))} x {int(np.sqrt(max_pixels))}")
            print(f"Metric anchoring: {'enabled' if metric else 'disabled'}"
                  f"{' (lazy MoGe load)' if metric and lazy_load_moge else ''}")

    def _create_config(self, min_pixels: int, max_pixels: int, mixed_precision: str) -> Dict:
        return {
            'env': {
                'seed': 42,
                'verbose': self.verbose
            },
            'accelerator': {
                'mixed_precision': mixed_precision,
                'accumulation_nsteps': 1,
                'timeout': 36000
            },
            'inference': {
                'min_pixels': min_pixels,
                'max_pixels': max_pixels
            },
            'spherevit': {
                'vit_w_esphere': {
                    'input_dims': [1024, 1024, 1024, 1024],
                    'hidden_dim': 512,
                    'num_heads': 8,
                    'expansion': 4,
                    'num_layers_head': [2, 2, 2],
                    'dropout': 0.0,
                    'layer_scale': 0.0001,
                    'out_dim': 64,
                    'kernel_size': 3,
                    'num_prompt_blocks': 1,
                    'use_norm': False
                },
                'sphere': {
                    'width': 1092,
                    'height': 546,
                    'hfov': 6.2832,  # 2π radians = 360°
                    'vfov': 3.1416   # π radians = 180°
                }
            }
        }

    def _init_accelerator(self) -> Accelerator:
        kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=self.config['accelerator']['timeout']))
        accelerator = Accelerator(mixed_precision=self.config['accelerator']['mixed_precision'], kwargs_handlers=[kwargs])
        return accelerator

    def _load_model(self) -> SphereViT:
        if self.verbose:
            print("Loading ORB model from HuggingFace...")

        model = SphereViT.from_pretrained('speridlabs/orb', config=self.config)
        model = model.to(self.accelerator.device)

        if torch.cuda.is_available(): torch.cuda.empty_cache()
        model = self.accelerator.prepare(model)
        if self.accelerator.num_processes > 1: model = model.module

        model.eval()
        self.config['spherevit']['dtype'] = next(model.parameters()).dtype

        return model

    def _ensure_moge_loaded(self) -> None:
        """Load MoGe v2 on demand. Idempotent."""
        if self.moge_model is not None:
            return
        self.moge_model = load_moge_model(
            model_id=self.moge_model_id,
            device=self.accelerator.device,
            dtype=self.config['spherevit']['dtype'],
            verbose=self.verbose,
        )

    def _apply_metric_scale(self, distance: np.ndarray, pano_rgb: np.ndarray) -> np.ndarray:
        """Rescale the predicted distance map to metric using a MoGe reference.

        Returns the input unchanged on any failure (the metric helper logs a
        warning and returns scale=1.0 internally).
        """
        # Free cached SphereViT activations so the MoGe load + forward pass
        # fits on cards where the two models' working sets compound (e.g. 8 GB).
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._ensure_moge_loaded()
        scale = compute_metric_scale_factor(
            pano_rgb=pano_rgb,
            pano_distance=distance,
            moge_model=self.moge_model,
            device=self.accelerator.device,
            verbose=self.verbose,
        )
        return distance * scale

    def _unload_impl(self) -> None:
        """
        Default unload: move model to CPU, drop references to model
        and accelerator so CUDA memory can actually be freed.
        """
        if self.model is not None:
            if self.model.module: self.model = self.model.module
            if self.model.to: self.model.to("cpu")
            del self.model

        if self.moge_model is not None:
            try:
                self.moge_model.to("cpu")
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            del self.moge_model
            self.moge_model = None

        if self.accelerator is not None:
            if self.accelerator.free_memory is not None: self.accelerator.free_memory()
            del self.accelerator

    def _decode_inputs(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if isinstance(image, str):
            rgb = read_cv2_image(image)
        elif isinstance(image, np.ndarray):
            rgb = image.copy()
        elif isinstance(image, Image.Image):
            rgb = np.array(image)
        else:
            raise TypeError(f"Unsupported image type: {type(image)!r}")

        if mask is None:
            mask_array = np.ones(rgb.shape[:2], dtype=bool)
        elif isinstance(mask, str):
            mask_array = read_mask(mask)
        elif isinstance(mask, np.ndarray):
            mask_array = mask > 0
        else:
            raise TypeError(f"Unsupported mask type: {type(mask)!r}")
        if mask_array.shape != rgb.shape[:2]:
            raise ValueError("Mask shape must match panorama shape")
        return rgb, mask_array

    @torch.no_grad()
    def _forward_distance(
        self,
        rgb: np.ndarray,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
    ) -> np.ndarray:
        image = tensorize(
            torch_transform(rgb),
            self.config['spherevit']['dtype'],
            self.accelerator.device,
        )
        autocast_ctx = torch.autocast(self.accelerator.device.type)
        if torch.backends.mps.is_available():
            autocast_ctx = nullcontext()
        with autocast_ctx:
            distance = self.model(
                image,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        return distance.detach().cpu().numpy()[0]

    def _prepare_prediction(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]],
        canonicalize_yaw: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict]]:
        rgb, mask_array = self._decode_inputs(image, mask)
        metadata = None
        if canonicalize_yaw:
            analysis = np.array(
                Image.fromarray(rgb).resize((1024, 512), Image.Resampling.LANCZOS)
            )
            low = self._forward_distance(analysis, 145000, 155000)
            high = self._forward_distance(analysis, 580000, 620000)
            try:
                decision = select_yaw(low, high, rgb.shape[1])
            except ValueError as error:
                decision = refused_decision(str(error))
            rgb = roll_panorama(rgb, decision.shift_px)
            mask_array = roll_panorama(mask_array, decision.shift_px)
            metadata = decision.to_dict()
        return self._forward_distance(rgb), rgb, mask_array, metadata

    @torch.no_grad()
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None,
        metric: Optional[bool] = None,
        canonicalize_yaw: Optional[bool] = None,
        return_metadata: bool = False,
    ):
        """
        Predict depth/distance from a single 360° panorama.

        Args:
            image: Input panorama image (path, numpy array, or PIL Image)
            mask: Optional mask for invalid pixels (e.g., sky mask)
            metric: Override the instance-level metric setting.
            canonicalize_yaw: Override the instance-level yaw setting.
            return_metadata: Return `(distance, yaw_metadata)` when True.

        Returns:
            Distance map `(H, W)`, optionally paired with yaw metadata.
        """
        if not self._is_loaded: self.reload()
        if self.model is None: raise ValueError("Something bad happened in prediction")

        use_metric = self.metric if metric is None else bool(metric)
        use_yaw = (
            self.canonicalize_yaw
            if canonicalize_yaw is None
            else bool(canonicalize_yaw)
        )

        if self.verbose:
            print("Starting prediction...")

        distance, rgb, _, metadata = self._prepare_prediction(image, mask, use_yaw)
        if use_metric:
            distance = self._apply_metric_scale(distance, rgb)

        if self.verbose:
            print("Prediction completed.")

        if return_metadata:
            return distance, metadata or {"verdict": "disabled"}
        return distance

    def predict_multiple(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None,
        output_dir: Optional[str] = None,
        pointcloud: bool = False,
        depth_image: bool = True,
        normal_image: bool = True,
        visualization: bool = False,
        metric: Optional[bool] = None,
        canonicalize_yaw: Optional[bool] = None,
    ) -> Dict:
        """
        Predict and save results to disk.

        Args:
            image: Input panorama image
            mask: Optional mask for invalid pixels
            output_dir: Directory to save outputs
            pointcloud: Save 3D point cloud as .ply file (original scale)
            depth_image: Save depth as float32 TIFF (original scale, no quantization)
            normal_image: Save normal map as RGB PNG image
            visualization: Save colored distance visualization as .png
            metric: Override the instance-level metric setting.
            canonicalize_yaw: Override the instance-level yaw setting.

        Returns:
            Dictionary containing:
                - 'image': PIL Image of input
                - 'distance': numpy array of predicted distances
                - 'pointcloud': PlyData obj
                - 'depth_image': Image.Image
                - 'normal_image': Image.Image
                - 'visualization': Image.Image
                - 'output_paths': Only if output_dir is not none, contains the paths of the resources saved

        Note:
            - With `metric=True` (default), outputs are in meters via MoGe v2 anchoring.
            - With `metric=False`, the model emits scale-invariant distance
              (98th percentile normalized to ~1.0, typically in [0, ~1.5]).
        """
        if not self._is_loaded: self.reload()
        if self.model is None: raise ValueError("Something bad happened in prediction")

        use_metric = self.metric if metric is None else bool(metric)
        use_yaw = (
            self.canonicalize_yaw
            if canonicalize_yaw is None
            else bool(canonicalize_yaw)
        )

        if self.verbose:
            print("Starting prediction...")

        results = {}
        results["output_paths"] = {}

        distance, cv2_image, mask_array, metadata = self._prepare_prediction(
            image, mask, use_yaw,
        )
        if metadata is not None:
            results["yaw_canonicalization"] = metadata

        if use_metric:
            distance = self._apply_metric_scale(distance, cv2_image)

        points = None
        if output_dir: os.makedirs(output_dir, exist_ok=True)
        join = lambda name: os.path.join(str(output_dir), name)
        getPoints = lambda: points if points is not None else distance_to_points(distance)

        results['distance'] = distance
        results['image'] = Image.fromarray(cv2_image)
        if output_dir: np.save(join("distance.npy"), distance)

        if visualization:
            vis_img = colorize_distance(distance, mask_array)
            results["visualization"] = vis_img
            if output_dir: 
                vis_img.save(join("visualization.png"))
                results["output_paths"]["visualization"] = join("visualization.png")

        if normal_image:
            normal_img = points_to_normal(getPoints(), mask_array)
            results["normal_image"] = normal_img
            if output_dir: 
                normal_img.save(join("normal.png"))
                results["output_paths"]["normal_image"] = join("normal.png")

        if depth_image:
            depth_pil = Image.fromarray(distance.astype(np.float32), mode='F')
            results["depth_image"] = depth_pil
            if output_dir: 
                depth_pil.save(join("depth.tif"))
                results["output_paths"]["depth_image"] = join("depth.tif")

        if pointcloud:
            ply = points_to_ply(getPoints(), cv2_image, mask_array)
            results["pointcloud"] = ply
            if output_dir: 
                ply.write(join("pointcloud.ply"))
                results["output_paths"]["pointcloud"] = join("pointcloud.ply")

        if self.verbose:
            print("Prediction completed.")

        return results

def predict_pano_depth(
    image: Union[str, np.ndarray, Image.Image],
    mask: Optional[Union[str, np.ndarray]] = None,
    metric: bool = True,
    canonicalize_yaw: bool = False,
    return_metadata: bool = False,
):
    """
    One-line depth prediction for 360° panoramas.
    Model is automatically loaded and unloaded.

    Args:
        image: Input panorama image (path, numpy array, or PIL Image)
        mask: Optional mask for invalid pixels
        metric: Rescale to metric units with MoGe v2 when True.
        canonicalize_yaw: Align a supported structural axis with panorama front.
        return_metadata: Return `(distance, yaw_metadata)` when True.

    Returns:
        Distance map `(H, W)`, optionally paired with yaw metadata.
    """
    predictor = Orb(metric=metric, canonicalize_yaw=canonicalize_yaw)
    try:
        return predictor.predict(image, mask, return_metadata=return_metadata)
    finally:
        predictor.unload()
