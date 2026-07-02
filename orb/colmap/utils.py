import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.spatial.transform import Rotation
from typing import Optional, Tuple, Sequence, List, Union

from ._read_write_model import Camera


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

def get_virtual_rotations(num_views: int):
    """
    Generate world-from-camera rotations for `num_views` virtual perspective
    cameras evenly distributed around a panorama (3 pitch rings × N yaw steps).

    Args:
        num_views: Total number of virtual cameras (must be a multiple of 3 and >= 6).

    Returns:
        List of (3, 3) rotation matrices (world-from-camera, COLMAP y-down).
    """

    if num_views < 6 or num_views % 3 != 0:
        raise ValueError("num_views must be multiple of 3 and >= 6")

    pitches_deg = [-35.0, 0.0, 35.0]   # negative = up, positive = down (COLMAP y-down)
    k = num_views // len(pitches_deg)

    down_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # world "down" (COLMAP camera y-down)
    rots = []

    def normalize(v):
        return v / (np.linalg.norm(v) + 1e-9)

    for pitch_deg in pitches_deg:
        pitch = np.deg2rad(pitch_deg)
        for yaw_deg in np.linspace(0.0, 360.0, k, endpoint=False):
            yaw = np.deg2rad(yaw_deg)

            # forward direction in pano/world coords (matches your spherical_img_from_cam)
            z_w = normalize(np.array([
                np.sin(yaw) * np.cos(pitch),
                np.sin(pitch),
                np.cos(yaw) * np.cos(pitch),
            ], dtype=np.float64))

            x_w = normalize(np.cross(down_w, z_w))
            y_w = np.cross(z_w, x_w)

            # cam->world rotation (rows are cam axes expressed in world)
            R_wc = np.stack([x_w, y_w, z_w], axis=0).astype(np.float32)

            # sanity: center cam ray [0,0,1] -> world forward
            # [0,0,1] @ R_wc == z_w
            rots.append(R_wc)

    return rots


_CUBE_FACE_NAMES = ("y000", "y090", "y180", "y270", "up", "down")


def get_cube_face_rotations() -> dict:
    """The 6 exact cube-face rotations (world-from-camera, COLMAP y-down), same
    sampling convention as `get_virtual_rotations`. Poles use a fixed frame — the
    yaw formula degenerates at pitch ±90. Keys: y000/y090/y180/y270/up/down."""
    down_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def horizontal(yaw_deg: float) -> np.ndarray:
        yaw = np.deg2rad(yaw_deg)
        z_w = np.array([np.sin(yaw), 0.0, np.cos(yaw)], dtype=np.float64)
        x_w = np.cross(down_w, z_w)
        x_w /= np.linalg.norm(x_w) + 1e-9
        y_w = np.cross(z_w, x_w)
        return np.stack([x_w, y_w, z_w], axis=0).astype(np.float32)

    return {
        "y000": horizontal(0.0),
        "y090": horizontal(90.0),
        "y180": horizontal(180.0),
        "y270": horizontal(270.0),
        "up": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32),
        "down": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),
    }


def get_virtual_camera_rays(camera: Camera) -> np.ndarray:
    """
    Generate 3D rays for each pixel in the virtual camera.

    Args:
        camera: SIMPLE_PINHOLE camera (params = [f, cx, cy]).

    Returns:
        Array of shape (width * height, 3) with normalized ray directions.
    """
    if camera.model != "SIMPLE_PINHOLE":
        raise NotImplementedError(
            f"get_virtual_camera_rays only supports SIMPLE_PINHOLE, got {camera.model}"
        )

    H, W = camera.height, camera.width
    ys, xs = np.indices((H, W), dtype=np.float64)
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    xy += 0.5

    f, cx, cy = float(camera.params[0]), float(camera.params[1]), float(camera.params[2])
    xy_norm = np.column_stack([(xy[:, 0] - cx) / f, (xy[:, 1] - cy) / f])

    rays = np.concatenate([xy_norm, np.ones_like(xy_norm[:, :1])], axis=-1)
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
    camera: Camera,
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
    pano_h, pano_w = pano_image.shape[:2]
    pano_size = (pano_w, pano_h)

    # With row-vectors: cam ray -> world ray uses R_wc
    rays_in_pano = rays_in_cam @ cam_from_pano_r

    xy_in_pano = spherical_img_from_cam(pano_size, rays_in_pano)
    xy_in_pano = xy_in_pano.reshape(camera.height, camera.width, 2).astype(np.float32)

    xy_in_pano -= 0.5

    return cv2.remap(
        pano_image,
        xy_in_pano[..., 0],
        xy_in_pano[..., 1],
        interpolation,
        borderMode=cv2.BORDER_WRAP,
    )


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


