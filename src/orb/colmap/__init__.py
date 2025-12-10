import cv2
import pycolmap
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, Optional

from .utils import _load_image_input, _load_mask_input, _load_normal_input
from .utils import compute_camera_intrinsics, get_virtual_rotations, get_virtual_camera_rays, sample_panorama_perspective, compute_auto_image_size_from_pano


def export_to_colmap(
    panorama_rgb: Union[str, Path, np.ndarray, Image.Image],
    panorama_depth: Union[str, Path, np.ndarray, Image.Image],
    output_dir: Union[str, Path],
    panorama_mask: Optional[Union[str, Path, np.ndarray]] = None,
    panorama_normal: Optional[Union[str, Path, np.ndarray, Image.Image]] = None,
    num_views: int = 12,
    fov_deg: float = 90.0,
    verbose: bool = True,
) -> dict:
    """
    Export panorama predictions to COLMAP format with perspective views.

    Creates a COLMAP-compatible dataset with:
        - images/           - Perspective RGB images
        - depths/           - Depth maps for each image (TIFF float32)
        - masks/            - Masks for each image (if provided)
        - normals/          - Normal maps for each image (if provided)
        - pointcloud.ply    - Point clouds can be generated with COLMAP
        - sparse/0/         - Camera poses and reconstruction

    Args:
        panorama_rgb: Input panorama RGB image (path, PIL Image, or numpy array).
        panorama_depth: Depth/distance map (path to TIFF float32, PIL Image, or numpy array) - REQUIRED.
        output_dir: Output directory for COLMAP dataset.
        panorama_mask: Optional mask (path or array).
        panorama_normal: Optional normal map (path to RGB PNG, PIL Image, or numpy array with shape HxWx3).
        num_views: Total number of perspective views to generate (must be 3k, k >= 2).
        fov_deg: Field of view (both horizontal and vertical) in degrees.
        verbose: Print progress information.

    Returns:
        Dictionary with:
            - 'output_dir': Path to output directory.
            - 'num_views': Total number of generated views.
            - 'image_size': (width, height) of each perspective image.
            - 'fov_deg': Field of view used.
            - 'intrinsics': Intrinsics dict (fx, fy, cx, cy, width, height).
            - 'reconstruction': pycolmap.Reconstruction instance.

    Raises:
        ValueError: If panorama_depth is None or num_views is incompatible.
    """
    if panorama_depth is None:
        raise ValueError("panorama_depth is required and cannot be None")

    output_dir = Path(output_dir)

    # Create output directories
    images_dir = output_dir / "images"
    depths_dir = output_dir / "depths"
    masks_dir = output_dir / "masks"
    normals_dir = output_dir / "normals"
    sparse_dir = output_dir / "sparse" / "0"

    images_dir.mkdir(parents=True, exist_ok=True)
    depths_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    if panorama_mask is not None:
        masks_dir.mkdir(parents=True, exist_ok=True)
    if panorama_normal is not None:
        normals_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Exporting to COLMAP format: {output_dir}")

    pano_rgb = _load_image_input(panorama_rgb)
    pano_depth = _load_image_input(panorama_depth)
    pano_mask = _load_mask_input(panorama_mask) if panorama_mask is not None else None
    pano_normal = _load_normal_input(panorama_normal) if panorama_normal is not None else None

    pano_height, pano_width = pano_rgb.shape[:2]
    if pano_width != pano_height * 2: raise ValueError("image is not a panorama")
    if pano_depth.shape[:2] != (pano_height, pano_width): raise ValueError(f"Depth shape does not match pano shape")

    image_width, image_height = compute_auto_image_size_from_pano(
        pano_width=pano_width,
        pano_height=pano_height,
        fov_deg=fov_deg,
    )

    image_size = (image_width, image_height)

    if verbose:
        print(f"Panorama size: {pano_width}x{pano_height}")
        print(f"FOV: {fov_deg:.1f}°")
        print(f"Output size (auto): {image_width}x{image_height}")

    rotations = get_virtual_rotations(num_views=num_views)

    if verbose:
        print(f"Generating {len(rotations)} perspective views in 3 levels...")

    intrinsics = compute_camera_intrinsics(
        image_width=image_width,
        image_height=image_height,
        hfov_deg=fov_deg,
        vfov_deg=fov_deg,
    )

    camera = pycolmap.Camera(
        model="SIMPLE_PINHOLE",
        width=image_width,
        height=image_height,
        params=[intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]],
    )

    rays_in_cam = get_virtual_camera_rays(camera)

    reconstruction = pycolmap.Reconstruction()
    camera_id = reconstruction.add_camera(camera)

    if verbose:
        print(f"Camera model: {camera.model_name}")
        print(
            f"Intrinsics: f={intrinsics['fx']:.2f}, "
            f"cx={intrinsics['cx']:.2f}, cy={intrinsics['cy']:.2f}"
        )

    # --- Main loop: sample RGB/depth/mask/normal and add to reconstruction ---
    for view_idx, cam_from_pano_r in enumerate(rotations):

        persp_rgb = sample_panorama_perspective(
            pano_image=pano_rgb,
            camera=camera,
            cam_from_pano_r=cam_from_pano_r,
            rays_in_cam=rays_in_cam,
            interpolation=cv2.INTER_LINEAR,
        )

        if pano_depth.ndim == 2:
            depth_for_sampling = pano_depth[..., np.newaxis]
        else:
            depth_for_sampling = pano_depth

        persp_depth = sample_panorama_perspective(
            pano_image=depth_for_sampling,
            camera=camera,
            cam_from_pano_r=cam_from_pano_r,
            rays_in_cam=rays_in_cam,
            interpolation=cv2.INTER_LINEAR,
        )

        if persp_depth.ndim == 3:
            persp_depth = persp_depth[..., 0]

        persp_mask_array = None
        if pano_mask is not None:
            mask_for_sampling = pano_mask.astype(np.uint8)[..., np.newaxis]
            persp_mask_array = sample_panorama_perspective(
                pano_image=mask_for_sampling,
                camera=camera,
                cam_from_pano_r=cam_from_pano_r,
                rays_in_cam=rays_in_cam,
                interpolation=cv2.INTER_NEAREST,
            )
            if persp_mask_array.ndim == 3:
                persp_mask_array = persp_mask_array[..., 0]
            persp_mask_array = (persp_mask_array > 0).astype(np.uint8)

        persp_normal_array = None
        if pano_normal is not None:
            persp_normal_array = sample_panorama_perspective(
                pano_image=pano_normal,
                camera=camera,
                cam_from_pano_r=cam_from_pano_r,
                rays_in_cam=rays_in_cam,
                interpolation=cv2.INTER_LINEAR,
            )

        # --- Save outputs ----------------------------------------------------
        image_name = f"{view_idx:03d}.png"
        image_path = images_dir / image_name
        Image.fromarray(persp_rgb).save(image_path)

        depth_path = depths_dir / f"{view_idx:03d}.tiff"
        Image.fromarray(persp_depth.astype(np.float32)).save(depth_path)

        if persp_mask_array is not None:
            mask_path = masks_dir / f"{view_idx:03d}.png"
            Image.fromarray(persp_mask_array * 255).save(mask_path)

        if persp_normal_array is not None:
            normal_path = normals_dir / f"{view_idx:03d}.png"
            # Normal map is already in RGB format [0, 255] as uint8
            # If it's already uint8, save directly; otherwise convert
            if persp_normal_array.dtype == np.uint8:
                persp_normal_uint8 = persp_normal_array
            else:
                if persp_normal_array.max() <= 1.0:
                    persp_normal_uint8 = (persp_normal_array * 255).astype(np.uint8)
                else:
                    persp_normal_uint8 = persp_normal_array.astype(np.uint8)
            Image.fromarray(persp_normal_uint8).save(normal_path)

        # --- Add image to reconstruction ------------------------------------
        translation = np.array([0.0, 0.0, 0.0])

        image = pycolmap.Image(
            name=image_name,
            camera_id=camera_id,
            rotmat=cam_from_pano_r,
            tvec=translation,
        )
        reconstruction.add_image(image)

    reconstruction.write_binary(sparse_dir)

    if verbose:
        print(f"✓ Saved {num_views} images to {images_dir}")
        print(f"✓ Saved {num_views} depth maps to {depths_dir}")
        if pano_mask is not None:
            print(f"✓ Saved {num_views} masks to {masks_dir}")
        if pano_normal is not None:
            print(f"✓ Saved {num_views} normal maps to {normals_dir}")
        print(f"✓ Saved reconstruction to {sparse_dir}")

    return {
        "output_dir": output_dir,
        "num_views": num_views,
        "image_size": image_size,
        "fov_deg": fov_deg,
        "intrinsics": intrinsics,
        "reconstruction": reconstruction,
    }
