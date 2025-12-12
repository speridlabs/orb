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

from .utils.vis import colorize_distance
from .utils.meta import ModelLifecycleMeta
from .utils.io import read_cv2_image, torch_transform, tensorize, read_mask
from .utils.distance import distance_to_points, points_to_normal, points_to_ply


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

    def __init__(self, min_pixels: int = 580000, max_pixels: int = 620000, mixed_precision: str = "fp16", seed: int = 42, verbose: bool = False):
        """
        Initialize ORB panorama geometry predictor.

        Args:
            min_pixels: Minimum image pixels for processing (default: 580000)
            max_pixels: Maximum image pixels for processing (default: 620000)
            mixed_precision: Mixed precision mode ('fp16', 'bf16', 'no')
                           Use 'fp16' for GPU, 'no' for CPU
            seed: Random seed for reproducibility
            verbose: Print initialization info
        """
        self.verbose = verbose
        self.config = self._create_config(min_pixels, max_pixels, mixed_precision)
        self.accelerator = self._init_accelerator()
        self.model = self._load_model()
        self._is_loaded = True
        set_seed(seed)

        if self.verbose:
            device_name = self.accelerator.device
            print(f"ORB initialized on device: {device_name}")
            print(f"Model dtype: {self.config['spherevit']['dtype']}")
            print(f"Image size range: {min_pixels} - {max_pixels} pixels")
            print(f"Approx. panorama size range: {int(np.sqrt(min_pixels*2))} x {int(np.sqrt(min_pixels))} to {int(np.sqrt(max_pixels*2))} x {int(np.sqrt(max_pixels))}")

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

    def _unload_impl(self) -> None:
        """
        Default unload: move model to CPU, drop references to model
        and accelerator so CUDA memory can actually be freed.
        """
        if self.model is not None:
            if self.model.module: self.model = self.model.module
            if self.model.to: self.model.to("cpu")
            del self.model

        if self.accelerator is not None:
            if self.accelerator.free_memory is not None: self.accelerator.free_memory()
            del self.accelerator

    def _preprocess_image(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:

        if isinstance(image, str): cv2_image = read_cv2_image(image)
        elif isinstance(image, np.ndarray): cv2_image = image.copy()
        elif isinstance(image, Image.Image): cv2_image = np.array(image)

        torch_image = torch_transform(cv2_image)

        if mask is None: mask_array = np.ones(torch_image.shape[1:], dtype=bool)
        elif isinstance(mask, str): mask_array = read_mask(mask)
        elif isinstance(mask, np.ndarray): mask_array = mask > 0

        torch_image = tensorize(torch_image, self.config['spherevit']['dtype'], self.accelerator.device)

        return torch_image, cv2_image, mask_array

    @torch.no_grad()
    def predict(self, image: Union[str, np.ndarray, Image.Image], mask: Optional[Union[str, np.ndarray]] = None) -> np.ndarray:
        """
        Predict depth/distance from a single 360° panorama.

        Args:
            image: Input panorama image (path, numpy array, or PIL Image)
            mask: Optional mask for invalid pixels (e.g., sky mask)

        Returns:
            Distance map as numpy array with shape (H, W)
        """
        if not self._is_loaded: self.reload()
        if self.model is None: raise ValueError("Something bad happened in prediction")

        if self.verbose:
            print("Starting prediction...")

        torch_image, _, _ = self._preprocess_image(image, mask)

        autocast_ctx = torch.autocast(self.accelerator.device.type)
        if torch.backends.mps.is_available(): autocast_ctx = nullcontext()
        with autocast_ctx: distance = self.model(torch_image).detach().cpu().numpy()[0]

        if self.verbose:
            print("Prediction completed.")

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
            - The model outputs scale-invariant distance (98th percentile normalized to ~1.0)
            - All outputs use the original model scale (typically values in range [0, ~1.5])
            - For metric reconstruction, users should align to known scene dimensions
        """
        if not self._is_loaded: self.reload()
        if self.model is None: raise ValueError("Something bad happened in prediction")

        if self.verbose:
            print("Starting prediction...")

        results = {}
        results["output_paths"] = {}

        autocast_ctx = torch.autocast(self.accelerator.device.type)
        if torch.backends.mps.is_available(): autocast_ctx = nullcontext()

        torch_image, cv2_image, mask_array = self._preprocess_image(image, mask)
        with autocast_ctx:
            distance = self.model(torch_image).detach().cpu().numpy()[0]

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

def predict_pano_depth(image: Union[str, np.ndarray, Image.Image], mask: Optional[Union[str, np.ndarray]] = None) -> np.ndarray:
    """
    One-line depth prediction for 360° panoramas.
    Model is automatically loaded and unloaded.

    Args:
        image: Input panorama image (path, numpy array, or PIL Image)
        mask: Optional mask for invalid pixels

    Returns:
        Distance map as numpy array (H, W)
    """
    with Orb() as predictor:
        output = predictor.predict(image, mask)
    return output # pyright: ignore
