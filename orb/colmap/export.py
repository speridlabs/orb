import cv2
import math
import shutil
import numpy as np
from PIL import Image as PILImage
from pathlib import Path
from typing import Union, Optional
from multiprocessing import cpu_count
from concurrent.futures import ProcessPoolExecutor

from .rectify import rectify_panorama_depth
from .utils import _load_image_input, _load_mask_input, _load_normal_input
from .utils import compute_camera_intrinsics, get_virtual_rotations, get_virtual_camera_rays, sample_panorama_perspective, compute_auto_image_size_from_pano, get_cube_face_rotations
from ._read_write_model import Camera, Image, Point3D, rotmat2qvec, write_model
from ..utils.distance import distance_to_points, points_to_ply


_COLMAP_NO_ERROR = -1.0
_EMPTY_XYS = np.empty((0, 2), dtype=np.float64)
_EMPTY_POINT3D_IDS = np.empty((0,), dtype=np.int64)
_EMPTY_IMAGE_IDS = np.empty((0,), dtype=np.int32)
_EMPTY_POINT2D_IDXS = np.empty((0,), dtype=np.int32)


def export_to_colmap(
    panorama_rgb: Union[str, Path, np.ndarray, PILImage.Image],
    panorama_depth: Union[str, Path, np.ndarray, PILImage.Image],
    output_dir: Union[str, Path],
    panorama_mask: Optional[Union[str, Path, np.ndarray]] = None,
    panorama_normal: Optional[Union[str, Path, np.ndarray, PILImage.Image]] = None,
    num_views: int = 15,
    fov_deg: float = 90.0,
    verbose: bool = False,
    scene_scale: float = 1,
    max_points: Optional[int] = None,
    rectify: bool = True,
) -> dict:
    """
    Export panorama predictions to COLMAP format with perspective views.

    Creates a COLMAP-compatible dataset with:
        - images/               - Perspective RGB images
        - depths/               - Depth maps for each image (TIFF float32)
        - masks/                - Masks for each image (if provided)
        - normals/              - Normal maps for each image (if provided)
        - sparse/0/             - Camera poses and reconstruction
        - pointcloud.ply        - Point cloud of the geometry of the scene
        - panorama.png          - Original panorama RGB image
        - panorama_depth.tiff   - Original panorama depth map (float32 TIFF)

    Args:
        panorama_rgb: Input panorama RGB image (path, PIL Image, or numpy array).
        panorama_depth: Depth/distance map (path to TIFF float32, PIL Image, or numpy array) - REQUIRED.
        output_dir: Output directory for COLMAP dataset.
        panorama_mask: Optional mask (path or array).
        panorama_normal: Optional normal map (path to RGB PNG, PIL Image, or numpy array with shape HxWx3).
        num_views: Total number of perspective views to generate (must be 3k, k >= 2).
        fov_deg: Field of view (both horizontal and vertical) in degrees.
        verbose: Print progress information.
        scene_scale: Scale factor to apply to depth values.
        max_points: Maximum number of points to include in pointcloud and COLMAP reconstruction. If None, all points are used.
        rectify: Square the panorama's geometry before deriving anything from it (see rectify.py).
            Scenes without a readable floor are refused and pass through untouched.

    Returns:
        Dictionary with:
            - 'output_dir': Path to output directory.
            - 'num_views': Total number of generated views.
            - 'image_size': (width, height) of each perspective image.
            - 'fov_deg': Field of view used.
            - 'intrinsics': Intrinsics dict (fx, fy, cx, cy, width, height).
            - 'cameras':  dict[int, orb.colmap._read_write_model.Camera].
            - 'images':   dict[int, orb.colmap._read_write_model.Image].
            - 'points3D': dict[int, orb.colmap._read_write_model.Point3D].
            - 'rectification': Stats of the rectification solve, or its refusal.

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

    # Before anything derives from the depth: the point cloud, the TIFF, the per-view depth maps
    # and the sparse points all come from pano_depth, so correcting it here is what keeps them
    # consistent with each other. A correction applied afterwards has to patch each artifact.
    rectification = {"verdict": "disabled"}
    if rectify:
        pano_depth, rectification = rectify_panorama_depth(pano_depth, verbose=verbose)

    if verbose:
        print(f"    - Generating point cloud from panorama...")

    pointcloud_path = output_dir / "pointcloud.ply"
    mask_for_pc = pano_mask if pano_mask is not None else np.ones(pano_depth.shape[:2], dtype=bool)

    downsample_factor = _compute_downsample_factor(pano_height, pano_width, mask_for_pc, max_points)

    if downsample_factor > 1.0:
        new_w = int(pano_width / downsample_factor)
        new_h = int(pano_height / downsample_factor)

        pano_rgb_pc = cv2.resize(pano_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pano_depth_pc = cv2.resize(pano_depth, (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask_for_pc_ds = cv2.resize(mask_for_pc.astype(np.uint8), (new_w, new_h),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)

        if verbose:
            original_points = int(mask_for_pc.sum())
            downsampled_points = int(mask_for_pc_ds.sum())
            print(f"    - Downsampling point cloud: {original_points:,} -> {downsampled_points:,} points (factor: {downsample_factor:.2f}x)")

        points = distance_to_points(pano_depth_pc)
        ply_data = points_to_ply(points, pano_rgb_pc, mask_for_pc_ds)

        rgb_for_reconstruction = pano_rgb_pc
        mask_for_reconstruction = mask_for_pc_ds
    else:
        points = distance_to_points(pano_depth)
        ply_data = points_to_ply(points, pano_rgb, mask_for_pc)

        rgb_for_reconstruction = pano_rgb
        mask_for_reconstruction = mask_for_pc

    ply_data.write(str(pointcloud_path))

    PILImage.fromarray(pano_rgb).save(output_dir / "panorama.png")
    PILImage.fromarray(pano_depth.astype(np.float32)).save(output_dir / "panorama_depth.tiff")

    export_cube_refs(pano_rgb, output_dir, fov_deg=90.0)

    if verbose:
        print(f"    - ✓ Saved point cloud to {pointcloud_path}")
        print(f"    - ✓ Saved panorama RGB and depth")
        print(f"    - ✓ Saved 6 cube-face refs to {output_dir / 'cube_refs'}")

    rotations = get_virtual_rotations(num_views=num_views)
    intrinsics = compute_camera_intrinsics(image_width=image_width, image_height=image_height, hfov_deg=fov_deg, vfov_deg=fov_deg)

    camera_id = 1
    camera = Camera(
        id=camera_id,
        model="SIMPLE_PINHOLE",
        width=image_width,
        height=image_height,
        params=np.array([intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]], dtype=np.float64),
    )
    cameras = {camera_id: camera}

    rays_in_cam = get_virtual_camera_rays(camera)

    camera_params = {
        'width': image_width,
        'height': image_height,
        'params': [intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]],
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

    images = {}
    for view_idx, cam_from_pano_r, image_name in results:
        image_id = view_idx + 1
        qvec = rotmat2qvec(cam_from_pano_r.astype(np.float64))
        tvec = np.zeros(3, dtype=np.float64)
        images[image_id] = Image(
            id=image_id,
            qvec=qvec,
            tvec=tvec,
            camera_id=camera_id,
            name=image_name,
            xys=_EMPTY_XYS,
            point3D_ids=_EMPTY_POINT3D_IDS,
        )

    if verbose:
        print(f"    - ✓ Generated all {num_views} views")

    if verbose:
        print(f"    - Adding 3D points to reconstruction...")

    points_3d = points.reshape(-1, 3)
    colors = rgb_for_reconstruction.reshape(-1, 3)
    mask_flat = mask_for_reconstruction.reshape(-1)

    points3D = {}
    next_point_id = 1
    for i in range(len(points_3d)):
        if mask_flat[i]:
            points3D[next_point_id] = Point3D(
                id=next_point_id,
                xyz=points_3d[i].astype(np.float64),
                rgb=colors[i].astype(np.uint8),
                error=_COLMAP_NO_ERROR,
                image_ids=_EMPTY_IMAGE_IDS,
                point2D_idxs=_EMPTY_POINT2D_IDXS,
            )
            next_point_id += 1

    num_points_added = len(points3D)
    if verbose:
        print(f"    - ✓ Added {num_points_added} 3D points to reconstruction")

    write_model(cameras, images, points3D, str(sparse_dir), ext=".bin")

    return {
        "output_dir": output_dir,
        "num_views": num_views,
        "image_size": image_size,
        "fov_deg": fov_deg,
        "intrinsics": intrinsics,
        "cameras": cameras,
        "images": images,
        "points3D": points3D,
        "rectification": rectification,
    }

def export_cube_refs(
    panorama_rgb: Union[str, Path, np.ndarray, PILImage.Image],
    output_dir: Union[str, Path],
    fov_deg: float = 90.0,
) -> Path:
    """Sample the 6 exact cube faces into ``output_dir/cube_refs/`` (downstream
    inpaint references). Not registered in the COLMAP model, so reconstruction
    training never sees them."""
    pano_rgb = _load_image_input(panorama_rgb)
    pano_height, pano_width = pano_rgb.shape[:2]
    if pano_width != pano_height * 2:
        raise ValueError("image is not a panorama")

    image_width, image_height = compute_auto_image_size_from_pano(
        pano_width=pano_width, pano_height=pano_height, fov_deg=fov_deg)
    intrinsics = compute_camera_intrinsics(
        image_width=image_width, image_height=image_height, hfov_deg=fov_deg, vfov_deg=fov_deg)
    camera = Camera(
        id=1, model="SIMPLE_PINHOLE", width=image_width, height=image_height,
        params=np.array([intrinsics["fx"], intrinsics["cx"], intrinsics["cy"]], dtype=np.float64))
    rays_in_cam = get_virtual_camera_rays(camera)

    cube_dir = Path(output_dir) / "cube_refs"
    cube_dir.mkdir(parents=True, exist_ok=True)
    for name, cam_from_pano_r in get_cube_face_rotations().items():
        face = sample_panorama_perspective(
            pano_image=pano_rgb, camera=camera, cam_from_pano_r=cam_from_pano_r,
            rays_in_cam=rays_in_cam, interpolation=cv2.INTER_LINEAR)
        PILImage.fromarray(face).save(cube_dir / f"cube_{name}.png")
    return cube_dir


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

    camera = Camera(
        id=1,
        model="SIMPLE_PINHOLE",
        width=camera_params['width'],
        height=camera_params['height'],
        params=np.asarray(camera_params['params'], dtype=np.float64),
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
    PILImage.fromarray(persp_rgb).save(output_paths['images'] / image_name)
    PILImage.fromarray(persp_depth.astype(np.float32)).save(output_paths['depths'] / f"{view_idx:03d}.tiff")

    if persp_mask_array is not None:
        PILImage.fromarray(persp_mask_array * 255).save(output_paths['masks'] / f"{view_idx:03d}.png")

    if persp_normal_array is not None:
        if persp_normal_array.dtype == np.uint8:
            persp_normal_uint8 = persp_normal_array
        else:
            persp_normal_uint8 = (persp_normal_array * 255).astype(np.uint8) if persp_normal_array.max() <= 1.0 else persp_normal_array.astype(np.uint8)
        PILImage.fromarray(persp_normal_uint8).save(output_paths['normals'] / f"{view_idx:03d}.png")

    return (view_idx, cam_from_pano_r, image_name)


def _compute_downsample_factor(
    pano_height: int,
    pano_width: int,
    mask: Optional[np.ndarray],
    max_points: Optional[int]
) -> float:
    """
    Compute the downsample factor needed to achieve approximately max_points.

    The panorama is downsampled by this factor to limit the number of points
    while preserving the relative density (closer objects have more points).

    Args:
        pano_height: Height of the panorama.
        pano_width: Width of the panorama.
        mask: Optional boolean mask of valid pixels.
        max_points: Maximum number of points desired. If None, returns 1.0.

    Returns:
        Downsample factor >= 1.0. A value of 1.0 means no downsampling.
    """
    if max_points is None:
        return 1.0

    if mask is not None:
        num_valid_points = int(mask.sum())
    else:
        num_valid_points = pano_height * pano_width

    if num_valid_points <= max_points:
        return 1.0

    # f² = N / M  →  f = sqrt(N / M)
    factor = math.sqrt(num_valid_points / max_points)

    return factor
