import utils3d
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

def distance_to_points(distance: np.ndarray) -> np.ndarray:
    if distance.ndim >= 3: distance = distance.squeeze()

    height, width = distance.shape[:2]

    uv = utils3d.numpy.image_uv(width=width, height=height)
    theta, phi = (1 - uv[..., 0]) * (2 * np.pi), uv[..., 1] * np.pi
    directions = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)

    points = distance[:, :, None] * directions

    return points

def points_to_normal(points: np.ndarray, mask: np.ndarray) -> Image.Image:

    normal, normal_mask = utils3d.numpy.points_to_normals(points, mask)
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
    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3)
    mask = mask.reshape(-1, 1)

    vertex_data = np.empty(mask.sum(), dtype=[
        ('x', 'f4'),
        ('y', 'f4'),
        ('z', 'f4'),
        ('red', 'u1'),
        ('green', 'u1'),
        ('blue', 'u1'),
    ])
    vertex_data['x'] = [a for i, a in enumerate(points[:, 0]) if mask[i]]
    vertex_data['y'] = [a for i, a in enumerate(points[:, 1]) if mask[i]]
    vertex_data['z'] = [a for i, a in enumerate(points[:, 2]) if mask[i]]
    vertex_data['red'] = [a for i, a in enumerate(colors[:, 0]) if mask[i]]
    vertex_data['green'] = [a for i, a in enumerate(colors[:, 1]) if mask[i]]
    vertex_data['blue'] = [a for i, a in enumerate(colors[:, 2]) if mask[i]]

    vertex_element = PlyElement.describe(vertex_data, 'vertex', comments=['vertices with color'])
    return PlyData([vertex_element], text=True)
