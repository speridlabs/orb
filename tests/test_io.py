import torch
import pytest

from pathlib import Path

from orb.errors import ExportNotImplementedError

from orb.io import ViewSet, export_mesh, export_to_colmap, save
from orb.io.pointcloud import depth_edges, point_selection, shelled

from orb.types import OrbOutput
from orb.types import erp_directions


def synthetic_output() -> OrbOutput:
    height, width = 32, 64
    rays = erp_directions(width, height, "cpu")
    distance = torch.full((height, width), 2.0)
    distance[:8] = 6.0
    distance[:4] = float("inf")
    mask = torch.ones(height, width, dtype=torch.bool)
    return OrbOutput(torch.rand(height, width, 3), distance, rays, mask, sky_radius=20.0)


def test_depth_edges_flag_the_jump() -> None:
    out = synthetic_output()
    edges = depth_edges(shelled(out))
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


def test_sky_is_infinite_and_points_use_the_shell() -> None:
    out = synthetic_output()
    assert int(out.sky_mask.sum()) == 4 * 64
    assert torch.isinf(out.distance[out.sky_mask]).all()
    radii = out.points().norm(dim=-1)
    assert torch.allclose(radii[out.sky_mask], torch.full((4 * 64,), 20.0))
    assert torch.allclose(radii[8:], torch.full_like(radii[8:], 2.0), atol=1e-4)
