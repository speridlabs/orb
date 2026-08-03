import utils3d
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

def distance_to_points(distance: np.ndarray) -> np.ndarray:
    if distance.ndim == 3:
        distance = distance[..., 0]
    distance = distance.astype(np.float32)

    H, W = distance.shape
    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    v = (np.arange(H, dtype=np.float32) + 0.5) / H
    uu, vv = np.meshgrid(u, v)

    yaw   = (uu - 0.5) * (2.0 * np.pi)   # -pi..pi
    pitch = (vv - 0.5) * (np.pi)         # -pi/2..pi/2

    x = np.sin(yaw) * np.cos(pitch)
    y = np.sin(pitch)
    z = np.cos(yaw) * np.cos(pitch)

    dirs = np.stack([x, y, z], axis=-1)
    return dirs * distance[..., None]

def grid_normals(points: np.ndarray) -> np.ndarray:
    """Unit normals of an ERP point map, from finite differences on the grid itself.

    Geometry in the sparse frame, not a visualisation: no sign flips, no channel swaps, and the
    azimuth difference wraps. points_to_normal is the colorised variant and is not interchangeable.
    """
    dr = np.gradient(points, axis=0)
    dc = (np.roll(points, -1, 1) - np.roll(points, 1, 1)) * 0.5
    n = np.cross(dr, dc)
    return n / np.maximum(np.linalg.norm(n, axis=-1), 1e-12)[..., None]

def points_to_normal(points: np.ndarray, mask: np.ndarray) -> Image.Image:

    # utils3d.numpy uses lazy __getattr__; static type checkers can't resolve the
    # real signature, but at runtime this accepts (point, mask) and returns
    # (normal, normal_mask) when `mask` is provided. See utils3d/numpy/maps.py.
    normal, normal_mask = utils3d.numpy.point_map_to_normal_map(points, mask)  # pyright: ignore[reportCallIssue]
    normal = normal * np.array([-1, -1, 1])

    normal_norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal_norm[normal_norm < 1e-6] = 1e-6
    normal = normal / normal_norm

    normal_1 = normal[..., 0]
    normal_2 = normal[..., 1]
    normal_3 = normal[..., 2]
    normal = np.stack([normal_1, normal_3, normal_2], axis=-1)

    # TODO: colorizing normal might be problematic
    normal_rgb = (((normal + 1) * 0.5) * 255).astype(np.uint8)
    normal_mask = np.repeat(np.expand_dims(normal_mask, axis=-1), 3, axis=-1)
    normal_mask = normal_mask.astype(np.uint8)
    normal_img = normal_rgb * normal_mask

    return Image.fromarray(normal_img)

def points_to_ply(points: np.ndarray, colors: np.ndarray, mask: np.ndarray) -> PlyData:
    pts = points.reshape(-1, 3).astype(np.float32)
    cols = colors.reshape(-1, 3)
    m = mask.reshape(-1).astype(bool)

    pts = pts[m]
    cols = cols[m]

    if cols.dtype != np.uint8: cols = np.clip(cols, 0, 255).astype(np.uint8)
    n_verts = pts.shape[0]

    vertex_data = np.empty(
        n_verts,
        dtype=[
            ('x', 'f4'),
            ('y', 'f4'),
            ('z', 'f4'),
            ('red',  'u1'),
            ('green','u1'),
            ('blue', 'u1'),
        ],
    )

    vertex_data['x'] = pts[:, 0]
    vertex_data['y'] = pts[:, 1]
    vertex_data['z'] = pts[:, 2]
    vertex_data['red']   = cols[:, 0]
    vertex_data['green'] = cols[:, 1]
    vertex_data['blue']  = cols[:, 2]

    vertex_element = PlyElement.describe(
        vertex_data,
        'vertex',
        comments=['vertices with color'],
    )

    return PlyData([vertex_element], text=False)
