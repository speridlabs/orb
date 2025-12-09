import cv2
import pycolmap
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, Optional, Tuple, Sequence


def compute_camera_intrinsics(
    image_width: int,
    image_height: int,
    hfov_deg: float,
    vfov_deg: Optional[float] = None
) -> dict:
    """
    Compute camera intrinsics for perspective projection.

    Args:
        image_width: Output image width in pixels
        image_height: Output image height in pixels
        hfov_deg: Horizontal field of view in degrees
        vfov_deg: Vertical FOV (if None, uses hfov_deg)

    Returns:
        Dictionary with fx, fy, cx, cy, width, height
    """
    hfov_rad = np.deg2rad(hfov_deg)
    fx = (image_width / 2.0) / np.tan(hfov_rad / 2.0)

    if vfov_deg is None:
        fy = fx
    else:
        vfov_rad = np.deg2rad(vfov_deg)
        fy = (image_height / 2.0) / np.tan(vfov_rad / 2.0)

    cx = image_width / 2.0
    cy = image_height / 2.0

    return {
        'fx': fx,
        'fy': fy,
        'cx': cx,
        'cy': cy,
        'width': image_width,
        'height': image_height
    }


def get_virtual_rotations(
    num_views: int,
    num_vertical_levels: int = 1,
    pitch_angles_deg: Optional[Sequence[float]] = None
) -> Sequence[np.ndarray]:
    """
    Generate camera rotations for dividing panorama into perspective views.

    Args:
        num_views: Number of horizontal views (e.g., 8 or 12)
        num_vertical_levels: Number of vertical levels (1, 2, or 3)
        pitch_angles_deg: Custom pitch angles in degrees (overrides num_vertical_levels)

    Returns:
        List of 3x3 rotation matrices (camera-from-panorama)

    Examples:
        # 8 views in a horizontal ring
        rotations = get_virtual_rotations(8)

        # 12 views in 3 levels (top, middle, bottom)
        rotations = get_virtual_rotations(4, num_vertical_levels=3)

        # Custom pitch angles
        rotations = get_virtual_rotations(8, pitch_angles_deg=[-30, 0, 30])
    """
    from scipy.spatial.transform import Rotation

    if pitch_angles_deg is None:
        if num_vertical_levels == 1:
            pitch_angles_deg = [0.0]
        elif num_vertical_levels == 2:
            pitch_angles_deg = [-20.0, 20.0]
        elif num_vertical_levels == 3:
            pitch_angles_deg = [-35.0, 0.0, 35.0]
        else:
            raise ValueError(f"Unsupported num_vertical_levels: {num_vertical_levels}")

    cams_from_pano_r = []
    yaws = np.linspace(0, 360, num_views, endpoint=False)

    for pitch_deg in pitch_angles_deg:
        # Offset yaw for upper/lower levels to create checkerboard pattern
        yaw_offset = (360 / num_views / 2) if pitch_deg != 0 else 0
        for yaw_deg in yaws + yaw_offset:
            # Camera looks in -Z direction initially
            # Rotate to look at the panorama direction
            cam_from_pano_r = Rotation.from_euler(
                "XY", [-pitch_deg, -yaw_deg], degrees=True
            ).as_matrix()
            cams_from_pano_r.append(cam_from_pano_r)

    return cams_from_pano_r


def get_virtual_camera_rays(camera: pycolmap.Camera) -> np.ndarray:
    """
    Generate 3D rays for each pixel in the virtual camera.

    Args:
        camera: pycolmap.Camera object

    Returns:
        Array of shape (width*height, 3) with normalized ray directions
    """
    size = (camera.width, camera.height)
    x, y = np.indices(size).astype(np.float32)
    xy = np.column_stack([x.ravel(), y.ravel()])

    # Center of upper-left pixel is at (0.5, 0.5)
    xy += 0.5

    # Unproject to normalized camera coordinates
    xy_norm = camera.cam_from_img(xy)

    # Create 3D rays (x, y, 1) and normalize
    rays = np.concatenate([xy_norm, np.ones_like(xy_norm[:, :1])], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)

    return rays


def spherical_img_from_cam(
    image_size: Tuple[int, int],
    rays_in_cam: np.ndarray
) -> np.ndarray:
    """
    Project 3D rays into 360° panorama (equirectangular) coordinates.

    Args:
        image_size: (width, height) of panorama image
        rays_in_cam: Array of shape (N, 3) with normalized ray directions

    Returns:
        Array of shape (N, 2) with (u, v) coordinates in panorama
    """
    if image_size[0] != image_size[1] * 2:
        raise ValueError("Only 360° panoramas (width=2*height) are supported.")

    if rays_in_cam.ndim != 2 or rays_in_cam.shape[1] != 3:
        raise ValueError(f"{rays_in_cam.shape=} but expected (N, 3).")

    # Convert rays to spherical coordinates
    r = rays_in_cam.T
    yaw = np.arctan2(r[0], r[2])  # Horizontal angle
    pitch = -np.arctan2(r[1], np.linalg.norm(r[[0, 2]], axis=0))  # Vertical angle

    # Convert to UV coordinates [0, 1]
    u = (1 + yaw / np.pi) / 2
    v = (1 - pitch * 2 / np.pi) / 2

    # Convert to pixel coordinates
    return np.stack([u, v], -1) * image_size


def sample_panorama_perspective(
    pano_image: np.ndarray,
    camera: pycolmap.Camera,
    cam_from_pano_r: np.ndarray,
    rays_in_cam: np.ndarray
) -> np.ndarray:
    """
    Sample a perspective view from an equirectangular panorama.

    Args:
        pano_image: Panorama image array (H, W, C) or (H, W)
        camera: Virtual camera
        cam_from_pano_r: 3x3 rotation matrix
        rays_in_cam: Precomputed camera rays

    Returns:
        Perspective image array
    """
    pano_height, pano_width = pano_image.shape[:2]
    pano_size = (pano_width, pano_height)

    # Transform rays from camera to panorama coordinates
    rays_in_pano = rays_in_cam @ cam_from_pano_r

    # Project to panorama UV coordinates
    xy_in_pano = spherical_img_from_cam(pano_size, rays_in_pano)
    xy_in_pano = xy_in_pano.reshape(camera.width, camera.height, 2).astype(np.float32)

    # OpenCV uses different pixel origin convention
    xy_in_pano -= 0.5

    # Remap from panorama to perspective view
    # Transpose to (height, width, 2) for cv2.remap
    xy_in_pano = np.moveaxis(xy_in_pano, [0, 1, 2], [1, 0, 2])

    image = cv2.remap(
        pano_image,
        xy_in_pano[..., 0],
        xy_in_pano[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP
    )

    return image


# TODO: calc image size dynamically
# TODO: input only max number of views, assume always vertical levels 3, scale latitude is true, and min number of images is x and input should be multiple of z
# TODO: pitch angles cant be changed also
# TODO: export points also
# TODO: tests

def export_to_colmap(
    panorama_rgb: Union[str, Path, np.ndarray, Image.Image],
    panorama_depth: Union[str, Path, np.ndarray],
    output_dir: Union[str, Path],
    panorama_mask: Optional[Union[str, Path, np.ndarray]] = None,
    panorama_normal: Optional[Union[str, Path, np.ndarray]] = None,
    num_views: int = 8,
    num_vertical_levels: int = 1,
    pitch_angles_deg: Optional[Sequence[float]] = None,
    image_size: Tuple[int, int] = (512, 512),
    fov_deg: float = 90.0,
    verbose: bool = True
) -> dict:
    # TODO: Add automatic image_size calculation mode
    #
    # Future enhancement: Support image_size="auto" or "balanced" modes
    #
    # Current: User must specify explicit (width, height) tuple
    #
    # Proposed options:
    #   - "auto": FOV-based calculation (preserves pixel density per degree)
    #       → output_size = (pano_width / 360) × fov_deg
    #       → Independent of num_views, consistent quality per view
    #       → Example: 4K pano (3840×1920), 90° FOV → 960×960 per view
    #       → Pros: Simple, predictable, maintains quality
    #       → Cons: May store redundant information with high overlap
    #
    #   - "balanced": Budget-based calculation (accounts for overlap/redundancy)
    #       → Distributes panorama's total pixels across all views
    #       → Adjusts for overlap: more views → lower resolution per view
    #       → Example: 4K pano, 90° FOV, 4 views → ~1350×1350 each
    #                  4K pano, 90° FOV, 12 views → ~780×780 each
    #       → Pros: Efficient storage, scales better with many views
    #       → Cons: More complex, individual views lower quality with more cameras
    #
    #   - "high" / "low": Multipliers on "auto" (e.g., 1.5x, 0.5x)
    #
    # Implementation sketch:
    #   if isinstance(image_size, str):
    #       ppd = pano_width / 360.0  # pixels per degree
    #       if image_size == "auto":
    #           size = int(ppd * fov_deg)
    #       elif image_size == "balanced":
    #           total_views = len(rotations)
    #           horizontal_spacing = 360.0 / num_views
    #           overlap_ratio = max(0, (fov_deg - horizontal_spacing) / fov_deg)
    #           efficiency_factor = 1.0 - (overlap_ratio * 0.5)
    #           size = int(ppd * fov_deg * efficiency_factor)
    #       image_size = (size, size)
    #
    # Design decision needed:
    #   - Which mode should be default? ("auto" recommended for simplicity)
    #   - Should we validate/clamp output sizes? (e.g., 128 ≤ size ≤ 4096)
    #   - Support non-square outputs in auto modes?
    """
    Export panorama predictions to COLMAP format with perspective views.

    Creates a COLMAP-compatible dataset with:
    - images/ - Perspective RGB images
    - depths/ - Depth maps for each image (TIFF format)
    - masks/ - Masks for each image (if provided)
    - normals/ - Normal maps for each image (if provided)
    - sparse/0/ - Camera poses and reconstruction

    Args:
        panorama_rgb: Input panorama RGB image (path or array)
        panorama_depth: Depth/distance map (path to .npy or array) - REQUIRED
        output_dir: Output directory for COLMAP dataset
        panorama_mask: Optional mask (path or array)
        panorama_normal: Optional normal map (path or array with shape HxWx3)
        num_views: Number of horizontal views (e.g., 4, 8, or 12)
        num_vertical_levels: Number of vertical levels (1, 2, or 3)
        pitch_angles_deg: Custom pitch angles (overrides num_vertical_levels)
        image_size: Output image size (width, height)
        fov_deg: Field of view in degrees
        verbose: Print progress information

    Returns:
        Dictionary with paths and statistics

    Examples:
        # Export 8 horizontal views
        export_to_colmap('pano.png', 'depth.npy', 'output', num_views=8)

        # Export with mask and normal maps
        export_to_colmap(
            'pano.png', 'depth.npy', 'output',
            panorama_mask='mask.png',
            panorama_normal='normal.npy',
            num_views=8
        )

        # Export 12 views with 3 vertical levels (4x3 grid)
        export_to_colmap(
            'pano.png', 'depth.npy', 'output',
            num_views=4, num_vertical_levels=3
        )

        # Custom configuration
        export_to_colmap(
            'pano.png', 'depth.npy', 'output',
            panorama_normal='normal.png',
            num_views=6,
            pitch_angles_deg=[-45, 0, 45],
            image_size=(1024, 1024),
            fov_deg=100.0
        )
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

    # Load panorama RGB
    if isinstance(panorama_rgb, (str, Path)):
        pano_rgb = np.array(Image.open(panorama_rgb))
    elif isinstance(panorama_rgb, Image.Image):
        pano_rgb = np.array(panorama_rgb)
    else:
        pano_rgb = panorama_rgb

    # Load panorama depth
    if isinstance(panorama_depth, (str, Path)):
        pano_depth = np.load(panorama_depth)
    else:
        pano_depth = panorama_depth

    # Load panorama mask (optional)
    if panorama_mask is not None:
        if isinstance(panorama_mask, (str, Path)):
            pano_mask = np.array(Image.open(panorama_mask))
            if pano_mask.ndim == 3:
                pano_mask = pano_mask[..., 0]
            pano_mask = pano_mask > 0
        else:
            pano_mask = panorama_mask > 0
    else:
        pano_mask = None

    # Load panorama normal (optional)
    if panorama_normal is not None:
        if isinstance(panorama_normal, (str, Path)):
            pano_normal = np.load(panorama_normal) if str(panorama_normal).endswith('.npy') else np.array(Image.open(panorama_normal))
        else:
            pano_normal = panorama_normal
        # Ensure normal map has 3 channels
        if pano_normal.ndim != 3 or pano_normal.shape[2] != 3:
            raise ValueError(f"Normal map must have shape (H, W, 3), got {pano_normal.shape}")
    else:
        pano_normal = None

    # Validate dimensions
    pano_height, pano_width = pano_rgb.shape[:2]
    if pano_width != pano_height * 2:
        raise ValueError(
            f"Panorama must be 360° (width=2*height), got {pano_width}x{pano_height}"
        )

    if pano_depth.shape[:2] != (pano_height, pano_width):
        raise ValueError(
            f"Depth shape {pano_depth.shape} doesn't match RGB {pano_rgb.shape}"
        )

    if verbose:
        print(f"Panorama size: {pano_width}x{pano_height}")
        print(f"Output size: {image_size[0]}x{image_size[1]}")

    rotations = get_virtual_rotations(
        num_views=num_views,
        num_vertical_levels=num_vertical_levels,
        pitch_angles_deg=pitch_angles_deg
    )

    total_views = len(rotations)
    if verbose:
        print(f"Generating {total_views} perspective views...")

    intrinsics = compute_camera_intrinsics(
        image_width=image_size[0],
        image_height=image_size[1],
        hfov_deg=fov_deg,
        vfov_deg=fov_deg
    )

    camera = pycolmap.Camera(
        model="SIMPLE_PINHOLE",
        width=image_size[0],
        height=image_size[1],
        params=[intrinsics['fx'], intrinsics['cx'], intrinsics['cy']]
    )

    rays_in_cam = get_virtual_camera_rays(camera)

    reconstruction = pycolmap.Reconstruction()
    camera_id = reconstruction.add_camera(camera)

    if verbose:
        print(f"Camera model: {camera.model_name}")
        print(f"Intrinsics: f={intrinsics['fx']:.2f}, cx={intrinsics['cx']:.2f}, cy={intrinsics['cy']:.2f}")

    for view_idx, cam_from_pano_r in enumerate(rotations):
        persp_rgb = sample_panorama_perspective(
            pano_rgb, camera, cam_from_pano_r, rays_in_cam
        )

        if pano_depth.ndim == 2:
            depth_for_sampling = pano_depth[..., np.newaxis]
        else:
            depth_for_sampling = pano_depth

        persp_depth = sample_panorama_perspective(
            depth_for_sampling, camera, cam_from_pano_r, rays_in_cam
        )

        if persp_depth.ndim == 3:
            persp_depth = persp_depth[..., 0]

        persp_mask_array = None
        if pano_mask is not None:
            mask_for_sampling = pano_mask.astype(np.uint8)[..., np.newaxis]
            persp_mask_array = sample_panorama_perspective(
                mask_for_sampling, camera, cam_from_pano_r, rays_in_cam
            )
            if persp_mask_array.ndim == 3:
                persp_mask_array = persp_mask_array[..., 0]
            persp_mask_array = (persp_mask_array > 0).astype(np.uint8)

        persp_normal_array = None
        if pano_normal is not None:
            persp_normal_array = sample_panorama_perspective(
                pano_normal, camera, cam_from_pano_r, rays_in_cam
            )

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
            # Convert normal from float to uint8 for saving
            # Assuming normals are in range [-1, 1] or [0, 1]
            if persp_normal_array.min() < 0:
                # Map from [-1, 1] to [0, 255]
                persp_normal_uint8 = ((persp_normal_array + 1) * 127.5).astype(np.uint8)
            else:
                # Map from [0, 1] to [0, 255]
                persp_normal_uint8 = (persp_normal_array * 255).astype(np.uint8)
            Image.fromarray(persp_normal_uint8).save(normal_path)

        # Add image to reconstruction
        # Camera is at origin, looking in different directions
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
        print(f"✓ Saved {total_views} images to {images_dir}")
        print(f"✓ Saved {total_views} depth maps to {depths_dir}")
        if pano_mask is not None:
            print(f"✓ Saved {total_views} masks to {masks_dir}")
        if pano_normal is not None:
            print(f"✓ Saved {total_views} normal maps to {normals_dir}")
        print(f"✓ Saved reconstruction to {sparse_dir}")
        print(f"\nCOLMAP dataset structure:")
        print(f"  {output_dir}/")
        print(f"    ├── images/       ({total_views} perspective views)")
        print(f"    ├── depths/       ({total_views} depth maps)")
        if pano_mask is not None:
            print(f"    ├── masks/        ({total_views} masks)")
        if pano_normal is not None:
            print(f"    ├── normals/      ({total_views} normal maps)")
        print(f"    └── sparse/0/     (cameras.bin, images.bin, points3D.bin)")

    return {
        'output_dir': output_dir,
        'num_views': total_views,
        'image_size': image_size,
        'fov_deg': fov_deg,
        'intrinsics': intrinsics,
        'reconstruction': reconstruction
    }

