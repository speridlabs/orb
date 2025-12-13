import cv2
import shutil
import pycolmap
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, Optional
from multiprocessing import cpu_count
from concurrent.futures import ProcessPoolExecutor

from .utils import _load_image_input, _load_mask_input, _load_normal_input
from .utils import compute_camera_intrinsics, get_virtual_rotations, get_virtual_camera_rays, sample_panorama_perspective, compute_auto_image_size_from_pano
from ..utils.distance import distance_to_points, points_to_ply


def export_to_colmap(
    panorama_rgb: Union[str, Path, np.ndarray, Image.Image],
    panorama_depth: Union[str, Path, np.ndarray, Image.Image],
    output_dir: Union[str, Path],
    panorama_mask: Optional[Union[str, Path, np.ndarray]] = None,
    panorama_normal: Optional[Union[str, Path, np.ndarray, Image.Image]] = None,
    num_views: int = 15,
    fov_deg: float = 90.0,
    verbose: bool = False,
    scene_scale: float = 1,
) -> dict:
    """
    Export panorama predictions to COLMAP format with perspective views.

    Creates a COLMAP-compatible dataset with:
        - images/           - Perspective RGB images
        - depths/           - Depth maps for each image (TIFF float32)
        - masks/            - Masks for each image (if provided)
        - normals/          - Normal maps for each image (if provided)
        - pointcloud.ply    - Point cloud of the geometry of the scene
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
    if output_dir.exists(): shutil.rmtree(output_dir)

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

    pano_rgb = _load_image_input(panorama_rgb)
    pano_depth = _load_image_input(panorama_depth)
    pano_mask = _load_mask_input(panorama_mask) if panorama_mask is not None else None
    pano_normal = _load_normal_input(panorama_normal) if panorama_normal is not None else None

    pano_height, pano_width = pano_rgb.shape[:2]
    if pano_width != pano_height * 2: raise ValueError("image is not a panorama")
    if pano_depth.shape[:2] != (pano_height, pano_width): raise ValueError(f"Depth shape does not match pano shape")

    pano_depth *= scene_scale

    image_width, image_height = compute_auto_image_size_from_pano(
        pano_width=pano_width,
        pano_height=pano_height,
        fov_deg=fov_deg,
    )

    image_size = (image_width, image_height)

    if verbose:
        print(f"")
        print(f"Exporting to COLMAP:")
        print(f"    - Exporting to : {output_dir}")
        print(f"    - Panorama size: {pano_width}x{pano_height}")
        print(f"    - FOV: {fov_deg:.1f}°")
        print(f"    - Output size per Image (auto): {image_width}x{image_height}")

    if verbose:
        print(f"    - Generating point cloud from panorama...")

    pointcloud_path = output_dir / "pointcloud.ply"
    mask_for_pc = pano_mask if pano_mask is not None else np.ones(pano_depth.shape[:2], dtype=bool)

    points = distance_to_points(pano_depth)
    ply_data = points_to_ply(points, pano_rgb, mask_for_pc)
    ply_data.write(str(pointcloud_path))

    Image.fromarray(pano_rgb).save(output_dir / "panorama.png")

    if verbose:
        print(f"    - ✓ Saved point cloud to {pointcloud_path}")

    rotations = get_virtual_rotations(num_views=num_views)
    intrinsics = compute_camera_intrinsics(image_width=image_width, image_height=image_height, hfov_deg=fov_deg, vfov_deg=fov_deg)

    reconstruction = pycolmap.Reconstruction()
    camera = pycolmap.Camera(model="SIMPLE_PINHOLE", camera_id=1 ,width=image_width, height=image_height, params=[intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]])
    reconstruction.add_camera(camera)

    rays_in_cam = get_virtual_camera_rays(camera)
    camera_id = camera.camera_id

    camera_params = {
        'width': image_width,
        'height': image_height,
        'params': [intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]]
    }

    output_paths = {
        'images': images_dir,
        'depths': depths_dir,
        'masks': masks_dir,
        'normals': normals_dir,
    }

    worker_args = [
        (view_idx, cam_from_pano_r, pano_rgb, pano_depth, pano_mask, pano_normal,
         camera_params, rays_in_cam, output_paths)
        for view_idx, cam_from_pano_r in enumerate(rotations)
    ]

    if verbose:
        print(f"    - Generating {num_views} perspective views in parallel...")

    with ProcessPoolExecutor(max_workers=cpu_count()) as executor:
        results = list(executor.map(_generate_single_view, worker_args))

    for view_idx, cam_from_pano_r, image_name in results:
        rotation = pycolmap.Rotation3d(cam_from_pano_r.astype(np.float64))
        translation = np.zeros(3, dtype=np.float64)
        cam_from_world = pycolmap.Rigid3d(rotation, translation)  # pyright: ignore

        image = pycolmap.Image(
            name=image_name,
            camera_id=camera_id,
            image_id=view_idx + 1,
            cam_from_world=cam_from_world
        )

        reconstruction.add_image(image)

    if verbose:
        print(f"    - ✓ Generated all {num_views} views")

    if verbose:
        print(f"    - Adding 3D points to reconstruction...")

    points_3d = points.reshape(-1, 3)
    colors = pano_rgb.reshape(-1, 3)
    mask_flat = mask_for_pc.reshape(-1)

    num_points_added = 0
    for i in range(len(points_3d)):
        if mask_flat[i]:
            xyz = points_3d[i].astype(np.float64).reshape(3, 1)
            color = colors[i].astype(np.uint8).reshape(3, 1)
            track = pycolmap.Track()
            reconstruction.add_point3D(xyz=xyz, track=track, color=color)
            num_points_added += 1

    if verbose:
        print(f"    - ✓ Added {num_points_added} 3D points to reconstruction")

    reconstruction.write_binary(str(sparse_dir))

    return {
        "output_dir": output_dir,
        "num_views": num_views,
        "image_size": image_size,
        "fov_deg": fov_deg,
        "intrinsics": intrinsics,
        "reconstruction": reconstruction,
    }

def _generate_single_view(args):
    """
    Worker function to generate a single perspective view from panorama.

    Args:
        args: Tuple containing (view_idx, cam_from_pano_r, pano_rgb, pano_depth,
              pano_mask, pano_normal, camera_params, rays_in_cam, output_paths)

    Returns:
        Tuple of (view_idx, cam_from_pano_r, image_name)
    """
    (view_idx, cam_from_pano_r, pano_rgb, pano_depth, pano_mask, pano_normal,
     camera_params, rays_in_cam, output_paths) = args

    camera = pycolmap.Camera(
        model="SIMPLE_PINHOLE",
        camera_id=1,
        width=camera_params['width'],
        height=camera_params['height'],
        params=camera_params['params']
    )

    persp_rgb = sample_panorama_perspective(
        pano_image=pano_rgb,
        camera=camera,
        cam_from_pano_r=cam_from_pano_r,
        rays_in_cam=rays_in_cam,
        interpolation=cv2.INTER_LINEAR,
    )

    depth_for_sampling = pano_depth[..., np.newaxis] if pano_depth.ndim == 2 else pano_depth
    persp_depth = sample_panorama_perspective(
        pano_image=depth_for_sampling,
        camera=camera,
        cam_from_pano_r=cam_from_pano_r,
        rays_in_cam=rays_in_cam,
        interpolation=cv2.INTER_LINEAR,
    )
    persp_depth = persp_depth[..., 0] if persp_depth.ndim == 3 else persp_depth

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
        persp_mask_array = persp_mask_array[..., 0] if persp_mask_array.ndim == 3 else persp_mask_array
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

    image_name = f"{view_idx:03d}.png"
    Image.fromarray(persp_rgb).save(output_paths['images'] / image_name)
    Image.fromarray(persp_depth.astype(np.float32)).save(output_paths['depths'] / f"{view_idx:03d}.tiff")

    if persp_mask_array is not None:
        Image.fromarray(persp_mask_array * 255).save(output_paths['masks'] / f"{view_idx:03d}.png")

    if persp_normal_array is not None:
        if persp_normal_array.dtype == np.uint8:
            persp_normal_uint8 = persp_normal_array
        else:
            persp_normal_uint8 = (persp_normal_array * 255).astype(np.uint8) if persp_normal_array.max() <= 1.0 else persp_normal_array.astype(np.uint8)
        Image.fromarray(persp_normal_uint8).save(output_paths['normals'] / f"{view_idx:03d}.png")

    return (view_idx, cam_from_pano_r, image_name)
