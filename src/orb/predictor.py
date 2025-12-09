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
    with OrbPredictor(device='cuda') as predictor:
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
import gc
import torch
import numpy as np
from PIL import Image
from contextlib import nullcontext
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed
from datetime import timedelta
from typing import Union, Optional, Tuple, Dict

from .model.spherevit import SphereViT
from .utils.io import read_cv2_image, torch_transform, tensorize, read_mask
from .utils.vis import colorize_distance
from .utils.d2pc import distance2pointcloud


class OrbPredictor:
    """Simple wrapper for ORB 360° panorama depth prediction with memory management."""

    def __init__(
        self,
        device: Optional[str] = None,
        min_pixels: int = 580000,
        max_pixels: int = 620000,
        mixed_precision: str = "fp16",
        seed: int = 42,
        verbose: bool = False
    ):
        """
        Initialize ORB panorama geometry predictor.

        Args:
            device: Device to run on ('cuda', 'cpu', 'mps', 'cuda:0', etc.)
                   If None, auto-detects best available device
            min_pixels: Minimum image pixels for processing (default: 580000)
            max_pixels: Maximum image pixels for processing (default: 620000)
            mixed_precision: Mixed precision mode ('fp16', 'bf16', 'no')
                           Use 'fp16' for GPU, 'no' for CPU
            seed: Random seed for reproducibility
            verbose: Print initialization info
        """
        self.verbose = verbose
        self.device = self._resolve_device(device)
        self.config = self._create_config(min_pixels, max_pixels, mixed_precision)
        self.accelerator = self._init_accelerator()
        self.model = self._load_model()
        self._is_loaded = True
        set_seed(seed)

        if self.verbose:
            device_name = self.accelerator.device
            print(f"ORB initialized on device: {device_name}")
            print(f"Model dtype: {self.config['spherevit']['dtype']}")

    def _resolve_device(self, device: Optional[str] = None) -> str:
        if device is not None:
            return device

        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'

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
        kwargs = InitProcessGroupKwargs(
            timeout=timedelta(seconds=self.config['accelerator']['timeout'])
        )

        accelerator = Accelerator(
            mixed_precision=self.config['accelerator']['mixed_precision'],
            kwargs_handlers=[kwargs]
        )

        return accelerator

    def _load_model(self) -> SphereViT:
        if self.verbose:
            print("Loading ORB model from HuggingFace...")

        model = SphereViT.from_pretrained('speridlabs/orb', config=self.config)
        model = model.to(self.accelerator.device)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model = self.accelerator.prepare(model)

        if self.accelerator.num_processes > 1:
            model = model.module

        model.eval()
        self.config['spherevit']['dtype'] = next(model.parameters()).dtype

        if self.verbose:
            print("Model loaded successfully!")

        return model

    def _preprocess_image(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:

        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image file not found: {image}")
            cv2_image = read_cv2_image(image)
        elif isinstance(image, np.ndarray):
            cv2_image = image.copy()
        elif isinstance(image, Image.Image):
            cv2_image = np.array(image)

        torch_image = torch_transform(cv2_image)

        if mask is None:
            mask_array = np.ones(torch_image.shape[1:], dtype=bool)
        elif isinstance(mask, str):
            if not os.path.exists(mask):
                raise FileNotFoundError(f"Mask file not found: {mask}")
            mask_array = read_mask(mask, torch_image.shape)
        elif isinstance(mask, np.ndarray):
            mask_array = mask > 0

        torch_image = tensorize(
            torch_image,
            self.config['spherevit']['dtype'],
            self.accelerator.device
        )

        return torch_image, cv2_image, mask_array

    @torch.no_grad()
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Predict depth/distance from a single 360° panorama.

        Args:
            image: Input panorama image (path, numpy array, or PIL Image)
            mask: Optional mask for invalid pixels (e.g., sky mask)

        Returns:
            Distance map as numpy array with shape (H, W)

        Raises:
            RuntimeError: If model is not loaded
            FileNotFoundError: If image/mask file doesn't exist
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call reload() first.")

        assert self.model is not None, "Model should be loaded"

        torch_image, _, _ = self._preprocess_image(image, mask)

        if torch.backends.mps.is_available():
            autocast_ctx = nullcontext()
        else:
            autocast_ctx = torch.autocast(self.accelerator.device.type)

        # Inference
        with autocast_ctx:
            distance = self.model(torch_image).cpu().numpy()[0]

        return distance

    def predict_and_save(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray]] = None,
        output_dir: str = "outputs",
        save_pointcloud: bool = False,
        save_distance_npy: bool = True,
        save_visualization: bool = False,
        save_normal_image: bool = True,
        save_depth_image: bool = True,
        output_name: str = "result",
    ) -> Dict:
        """
        Predict and save results to disk.

        Args:
            image: Input panorama image
            mask: Optional mask for invalid pixels
            output_dir: Directory to save outputs
            save_pointcloud: Save 3D point cloud as .ply file (original scale)
            save_visualization: Save colored distance visualization as .png
            save_distance_npy: Save raw distance array as .npy (original model output)
            save_depth_image: Save depth as float32 TIFF (original scale, no quantization)
            save_normal_image: Save normal map as RGB PNG image
            output_name: Base name for output files

        Returns:
            Dictionary containing:
                - 'distance': numpy array of predicted distances (original model output)
                - 'pointcloud_path': path to saved .ply file (if save_pointcloud=True)
                - 'visualization_path': path to saved visualization (if save_visualization=True)
                - 'distance_npy_path': path to saved .npy file (if save_distance_npy=True)
                - 'depth_image_path': path to saved depth TIFF (if save_depth_image=True)
                - 'normal_image_path': path to saved normal map (if save_normal_image=True)

        Note:
            - The model outputs scale-invariant distance (98th percentile normalized to ~1.0)
            - All outputs use the original model scale (typically values in range [0, ~1.5])
            - For metric reconstruction, users should align to known scene dimensions
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call reload() first.")

        assert self.model is not None, "Model should be loaded"

        torch_image, cv2_image, mask_array = self._preprocess_image(image, mask)

        if torch.backends.mps.is_available():
            autocast_ctx = nullcontext()
        else:
            autocast_ctx = torch.autocast(self.accelerator.device.type)

        with autocast_ctx:
            distance = self.model(torch_image).cpu().numpy()[0]

        os.makedirs(output_dir, exist_ok=True)

        results = {'distance': distance}
        normal_image = None

        if save_pointcloud or save_normal_image:
            pc_path = os.path.join(output_dir, f'{output_name}_pointcloud.ply') if save_pointcloud else None

            normal_image = distance2pointcloud(
                distance,
                cv2_image,
                mask_array,
                save_path=pc_path,
                return_normal=save_normal_image,
                save_distance=False
            )

            if save_pointcloud and pc_path is not None:
                results['pointcloud_path'] = pc_path
                if self.verbose:
                    print(f"Point cloud saved to: {pc_path}")

        if save_distance_npy:
            npy_path = os.path.join(output_dir, f'{output_name}_distance.npy')
            np.save(npy_path, distance)
            results['distance_npy_path'] = npy_path

            if self.verbose:
                print(f"Distance array saved to: {npy_path}")

        if save_visualization:
            vis_path = os.path.join(output_dir, f'{output_name}_distance_vis.png')
            distance_vis = colorize_distance(distance, mask_array)
            distance_vis.save(vis_path)
            results['visualization_path'] = vis_path

            if self.verbose:
                print(f"Visualization saved to: {vis_path}")

        if save_normal_image:
            if normal_image is None:
                normal_image = distance2pointcloud(
                    distance,
                    cv2_image,
                    mask_array,
                    save_path=None,
                    return_normal=True,
                    save_distance=False
                )

            assert normal_image is not None, "Normal image should be computed"
            normal_path = os.path.join(output_dir, f'{output_name}_normal.png')
            # normal_image is already a PIL Image with uint8 values [0, 255]
            normal_image.save(normal_path)
            results['normal_image_path'] = normal_path

            if self.verbose:
                print(f"Normal map saved to: {normal_path}")

        if save_depth_image:
            depth_path = os.path.join(output_dir, f'{output_name}_depth.tif')

            # Save as float32 TIFF with original scale (no quantization loss)
            depth_pil = Image.fromarray(distance.astype(np.float32), mode='F')
            depth_pil.save(depth_path)

            results['depth_image_path'] = depth_path

            if self.verbose:
                print(f"Depth image (float32 TIFF) saved to: {depth_path}")
                print(f"  Values are scale-invariant (98th percentile ≈ 1.0)")
                print(f"  Depth range: {distance.min():.3f} - {distance.max():.3f}")

        return results

    def unload(self):
        """
        Explicitly unload model from memory (VRAM/RAM).
        Call this when you're done with predictions to free memory.
        The model can be reloaded later with reload().
        """
        if not self._is_loaded:
            if self.verbose:
                print("Model already unloaded.")
            return

        if self.verbose:
            print("Unloading model from memory...")

        # Move model to CPU first (if on GPU)
        if self.model is not None and hasattr(self.model, 'cpu'):
            self.model.cpu()

        # Delete model
        del self.model
        self.model = None

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Force garbage collection
        gc.collect()

        self._is_loaded = False

        if self.verbose:
            print("Model unloaded successfully.")

    def reload(self):
        """
        Reload model if it was previously unloaded.
        This allows you to free memory temporarily and reload when needed.
        """
        if self._is_loaded:
            if self.verbose:
                print("Model already loaded.")
            return

        if self.verbose:
            print("Reloading model...")

        self.model = self._load_model()
        self._is_loaded = True

    def is_loaded(self) -> bool:
        """
        Check if model is currently loaded in memory.

        Returns:
            True if model is loaded, False otherwise
        """
        return self._is_loaded

    def get_memory_usage(self) -> Dict:
        """
        Get current memory usage statistics.

        Returns:
            Dictionary with memory statistics:
                - 'model_loaded': whether model is loaded
                - 'gpu_allocated_mb': GPU memory allocated (if CUDA available)
                - 'gpu_reserved_mb': GPU memory reserved (if CUDA available)
                - 'gpu_max_allocated_mb': Max GPU memory allocated (if CUDA available)
                - 'ram_mb': RAM usage of current process
        """
        stats: Dict = {'model_loaded': self._is_loaded}

        if torch.cuda.is_available():
            stats['gpu_allocated_mb'] = torch.cuda.memory_allocated() / 1024**2
            stats['gpu_reserved_mb'] = torch.cuda.memory_reserved() / 1024**2
            stats['gpu_max_allocated_mb'] = torch.cuda.max_memory_allocated() / 1024**2

        try:
            import psutil
            process = psutil.Process()
            stats['ram_mb'] = process.memory_info().rss / 1024**2
        except ImportError:
            pass  # psutil not installed

        return stats

    def __del__(self):
        """Cleanup when object is garbage collected."""
        try:
            if hasattr(self, '_is_loaded'):
                self.unload()
        except:
            pass  # Avoid errors during shutdown

    def __enter__(self):
        """Context manager entry - returns self."""
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        """Context manager exit - automatic cleanup."""
        self.unload()
        return False

    def __repr__(self):
        """String representation of the predictor."""
        status = "loaded" if self._is_loaded else "unloaded"
        device = self.accelerator.device if hasattr(self, 'accelerator') else "unknown"
        return f"OrbPredictor(device={device}, status={status})"


# Convenience function for one-line prediction
def predict_pano_depth(
    image: Union[str, np.ndarray, Image.Image],
    mask: Optional[Union[str, np.ndarray]] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    One-line depth prediction for 360° panoramas.
    Model is automatically loaded and unloaded.

    Args:
        image: Input panorama image (path, numpy array, or PIL Image)
        mask: Optional mask for invalid pixels
        device: Device to run on ('cuda', 'cpu', 'mps', etc.). If None, auto-detects

    Returns:
        Distance map as numpy array (H, W)

    Example:
        >>> distance = predict_pano_depth('panorama.png')
        >>> print(distance.shape)
        (546, 1092)
        >>> # Force CPU execution
        >>> distance = predict_pano_depth('panorama.png', device='cpu')
    """
    with OrbPredictor(device=device) as predictor:
        return predictor.predict(image, mask)

