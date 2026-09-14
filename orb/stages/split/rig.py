from __future__ import annotations

import torch

from orb.types.rig import Rig

ICOSPHERE_LEVELS = {12: 0, 42: 1, 162: 2, 642: 3}


def icosphere_rig(views: int = 42, fov_deg: float = 90.0) -> Rig:
    return Rig.look_at(icosphere_vertices(ICOSPHERE_LEVELS[views]), fov_deg)


def icosphere_vertices(subdivisions: int) -> torch.Tensor:
    vertices, faces = _icosahedron()
    points = list(vertices)
    for _ in range(subdivisions): faces = _subdivide(points, faces)
    return torch.stack(points)


def _subdivide(points: list[torch.Tensor], faces: list[list[int]]) -> list[list[int]]:
    midpoints: dict[tuple[int, int], int] = {}

    def midpoint(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in midpoints:
            midpoints[key] = len(points)
            points.append(torch.nn.functional.normalize((points[i] + points[j]) / 2, dim=0))
        return midpoints[key]

    next_faces: list[list[int]] = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        next_faces += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return next_faces


def _icosahedron() -> tuple[torch.Tensor, list[list[int]]]:
    t = (1.0 + 5.0**0.5) / 2.0
    vertices = torch.tensor(
        [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
         [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]],
        dtype=torch.float64,
    )
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
        [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
        [8, 6, 7], [9, 8, 1],
    ]
    return torch.nn.functional.normalize(vertices, dim=-1), faces
