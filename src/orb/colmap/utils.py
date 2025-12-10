import cv2
import pycolmap
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.spatial.transform import Rotation
from typing import Optional, Tuple, Sequence, List, Union


def compute_camera_intrinsics(
    image_width: int,
    image_height: int,
    hfov_deg: float,
    vfov_deg: Optional[float] = None,
) -> dict:
    """
    Compute camera intrinsics for perspective projection.

    Args:
        image_width: Output image width in pixels.
        image_height: Output image height in pixels.
        hfov_deg: Horizontal field of view in degrees.
        vfov_deg: Vertical FOV in degrees. If None, uses hfov_deg.

    Returns:
        Dictionary with fx, fy, cx, cy, width, height.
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
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": image_width,
        "height": image_height,
    }


def get_virtual_rotations(num_views: int) -> Sequence[np.ndarray]:
    """
    Generate camera rotations for dividing a panorama into perspective views.

    Compatibility:
        - num_views must be >= 6
        - num_views must be a multiple of 3

        For num_views = 3k (k >= 2), we assign:
            top    = k - 1
            center = k + 2
            bottom = k - 1

        So each level has at least 1 camera and the center has strictly more.

    Args:
        num_views: Total number of perspective views to generate.

    Returns:
        List of 3x3 rotation matrices (camera-from-panorama).

    Raises:
        ValueError: If num_views is not compatible.
    """
    if num_views < 6 or num_views % 3 != 0:
        raise ValueError(
            f"num_views={num_views} is not compatible. "
            "It must be a multiple of 3 and >= 6 (3k, k >= 2)."
        )

    # Fixed pitch angles (degrees): bottom, center, top
    pitches_deg = [-35.0, 0.0, 35.0]

    k = num_views // 3
    counts = [k - 1, k + 2, k - 1]
    assert sum(counts) == num_views, "Internal view distribution bug"

    cams_from_pano_r: List[np.ndarray] = []

    for pitch_deg, n_yaws in zip(pitches_deg, counts):
        # Evenly spaced yaws around 360°
        yaws = np.linspace(0.0, 360.0, n_yaws, endpoint=False)

        # Offset upper/lower levels for checkerboard pattern
        yaw_offset = (360.0 / n_yaws / 2.0) if pitch_deg != 0.0 else 0.0

        for yaw_deg in yaws + yaw_offset:
            # Camera looks in -Z direction initially; rotate to look at pano direction.
            cam_from_pano_r = Rotation.from_euler(
                "XY", [-pitch_deg, -yaw_deg], degrees=True
            ).as_matrix()
            cams_from_pano_r.append(cam_from_pano_r)

    return cams_from_pano_r


def get_virtual_camera_rays(camera: pycolmap.Camera) -> np.ndarray:
    """
    Generate 3D rays for each pixel in the virtual camera.

    Args:
        camera: pycolmap.Camera object.

    Returns:
        Array of shape (width * height, 3) with normalized ray directions.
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
    rays_in_cam: np.ndarray,
) -> np.ndarray:
    """
    Project 3D rays into 360° panorama (equirectangular) coordinates.

    Args:
        image_size: (width, height) of panorama image.
        rays_in_cam: Array of shape (N, 3) with normalized ray directions.

    Returns:
        Array of shape (N, 2) with (u, v) coordinates in panorama pixel space.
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
    rays_in_cam: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Sample a perspective view from an equirectangular panorama.

    Args:
        pano_image: Panorama image array (H, W, C) or (H, W).
        camera: Virtual camera.
        cam_from_pano_r: 3x3 rotation matrix (camera-from-panorama).
        rays_in_cam: Precomputed camera rays.
        interpolation: OpenCV interpolation flag (e.g., INTER_LINEAR, INTER_NEAREST).

    Returns:
        Perspective image array.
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
        interpolation,
        borderMode=cv2.BORDER_WRAP,
    )

    return image


def compute_auto_image_size_from_pano(
    pano_width: int,
    pano_height: int,
    fov_deg: float,
) -> Tuple[int, int]:
    """
    Compute perspective image size from panorama size and FOV, keeping pixels/degree constant.

    Uses the standard COLMAP rule:
        image_width  = pano_width  * fov_deg / 360
        image_height = pano_height * fov_deg / 180

    Args:
        pano_width: Panorama width in pixels.
        pano_height: Panorama height in pixels.
        fov_deg: Field of view (horizontal and vertical) in degrees.

    Returns:
        (image_width, image_height) as integers.
    """
    image_width = int(round(pano_width * fov_deg / 360.0))
    image_height = int(round(pano_height * fov_deg / 180.0))
    return image_width, image_height


def _load_image_input(
    image_input: Union[str, Path, np.ndarray, Image.Image],
) -> np.ndarray:
    if isinstance(image_input, (str, Path)):
        return np.array(Image.open(image_input))
    elif isinstance(image_input, Image.Image):
        return np.array(image_input)
    else:
        return image_input


def _load_mask_input(
    mask_input: Union[str, Path, np.ndarray]
) -> np.ndarray:
    if isinstance(mask_input, (str, Path)):
        mask = np.array(Image.open(mask_input))
        if mask.ndim == 3:
            mask = mask[..., 0]
        return mask > 0
    else:
        return mask_input > 0


def _load_normal_input(
    normal_input: Union[str, Path, np.ndarray, Image.Image]
) -> np.ndarray:
    if isinstance(normal_input, (str, Path)):
        normal = np.array(Image.open(normal_input))
    elif isinstance(normal_input, Image.Image):
        normal = np.array(normal_input)
    else:
        normal = normal_input

    if normal.ndim != 3 or normal.shape[2] != 3:
        raise ValueError(
            f"Normal map must have shape (H, W, 3), got {normal.shape}"
        )

    return normal


