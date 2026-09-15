import torch
import pytest

from pathlib import Path

from orb.errors import ExportNotImplementedError

from orb.io.pointcloud import depth_edges, point_selection
from orb.io import ViewSet, export_mesh, export_to_colmap, save

from orb.stages.split import erp_directions

from orb.types import OrbOutput


def synthetic_output() -> OrbOutput:
    height, width = 32, 64
    rays = erp_directions(width, height, "cpu")
    distance = torch.full((height, width), 2.0)
    distance[:8] = 6.0
    sky = torch.zeros(height, width, dtype=torch.bool)
    sky[:4] = True
    mask = torch.ones(height, width, dtype=torch.bool)
    return OrbOutput(torch.rand(height, width, 3), distance, rays, rays * distance[..., None], rays, mask, sky)


def test_depth_edges_flag_the_jump() -> None:
    out = synthetic_output()
    edges = depth_edges(out.distance)
    assert bool(edges[7:9].any())
    assert not bool(edges[16:].any())
    assert int(point_selection(out, "geometry").sum()) == 28 * 64


def test_save_writes_the_dataset(tmp_path: Path) -> None:
    views = ViewSet(count=12, fov_deg=100.0, size=32)
    root = save(synthetic_output(), tmp_path / "scene", views=views, pointcloud="geometry")
    assert (root / "pano_depth.tiff").exists()
    assert (root / "pointcloud.ply").exists()
    assert len(list((root / "images").glob("*.jpg"))) == 12
    assert (root / "meta.json").exists()


def test_colmap_writes_only_binaries(tmp_path: Path) -> None:
    root = export_to_colmap(synthetic_output(), tmp_path / "scene", views=ViewSet(count=12, size=32))
    assert sorted(p.name for p in root.iterdir()) == ["cameras.bin", "images.bin", "points3D.bin"]


def test_mesh_is_not_implemented(tmp_path: Path) -> None:
    with pytest.raises(ExportNotImplementedError): export_mesh(synthetic_output(), tmp_path)
    with pytest.raises(ExportNotImplementedError): point_selection(synthetic_output(), "hole_free")
