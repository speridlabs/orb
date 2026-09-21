import json
import torch
import pytest
import numpy as np

from pathlib import Path

from orb.errors import ExportNotImplementedError, SkyShellRequiredError

from orb.io.pointcloud import depth_edges, export_pointcloud, point_selection
from orb.io import ViewSet, export_mesh, export_to_colmap, save, sky_radius, with_sky

from orb.types import OrbOutput
from orb.types import erp_directions


def synthetic_output() -> OrbOutput:
    height, width = 32, 64
    rays = erp_directions(width, height, "cpu")
    distance = torch.full((height, width), 2.0)
    distance[:8] = 6.0
    distance[:4] = float("inf")
    distance[20:22, 10:12] = float("inf")
    sky = torch.zeros(height, width, dtype=torch.bool)
    sky[:4] = True
    rgb = torch.rand(height, width, 3)
    return OrbOutput(rgb=rgb, distance=distance, normal=rays, mask=torch.isfinite(distance), sky_mask=sky)


def test_masks_partition_the_panorama() -> None:
    out = synthetic_output()
    assert int(out.mask.sum()) == 28 * 64 - 4
    assert int(out.sky_mask.sum()) == 4 * 64
    assert int(out.holes.sum()) == 4
    assert not bool((out.mask & out.sky_mask).any())
    assert torch.isinf(out.distance[~out.mask]).all()


def test_sky_shell_is_a_consumer_choice() -> None:
    out = synthetic_output()
    assert sky_radius(out, 3.0) == pytest.approx(18.0)
    shelled = with_sky(out, 18.0)
    assert torch.all(shelled[:4] == 18.0)
    assert torch.isinf(shelled[20, 10])
    assert torch.equal(shelled[4:20], out.distance[4:20])


def test_depth_edges_flag_the_jump() -> None:
    out = synthetic_output()
    edges = depth_edges(with_sky(out, 20.0))
    assert bool(edges[7:9].any())
    assert not bool(edges[24:].any())
    assert int(point_selection(out, "geometry").sum()) == 28 * 64 - 4
    assert int(point_selection(out, "full").sum()) == 32 * 64 - 4


def test_pointcloud_kinds_with_sky_need_a_shell(tmp_path: Path) -> None:
    out = synthetic_output()
    with pytest.raises(SkyShellRequiredError): export_pointcloud(out, tmp_path / "sky.ply", "sky", sky_shell=None)
    assert export_pointcloud(out, tmp_path / "geometry.ply", "geometry", sky_shell=None) == 28 * 64 - 4
    assert export_pointcloud(out, tmp_path / "full.ply", "full", sky_shell=3.0) == 32 * 64 - 4


def test_save_writes_the_dataset(tmp_path: Path) -> None:
    views = ViewSet(count=12, fov_deg=100.0, size=32)
    root = save(synthetic_output(), tmp_path / "scene", views=views, pointcloud="geometry")
    assert (root / "pano_depth.tiff").exists()
    assert (root / "pano_depth_with_sky.tiff").exists()
    assert (root / "pointcloud.ply").exists()
    assert len(list((root / "images").glob("*.jpg"))) == 12
    assert (root / "meta.json").exists()


def test_save_without_shell_keeps_sky_infinite(tmp_path: Path) -> None:
    root = save(synthetic_output(), tmp_path / "scene", views=ViewSet(count=0), sky_shell=None)
    assert not (root / "pano_depth_with_sky.tiff").exists()
    assert (root / "pointcloud.ply").exists()


def test_colmap_writes_only_binaries(tmp_path: Path) -> None:
    root = export_to_colmap(synthetic_output(), tmp_path / "scene", views=ViewSet(count=12, size=32))
    assert sorted(p.name for p in root.iterdir()) == ["cameras.bin", "images.bin", "points3D.bin"]


def test_mesh_is_not_implemented(tmp_path: Path) -> None:
    with pytest.raises(ExportNotImplementedError): export_mesh(synthetic_output(), tmp_path)


def test_save_writes_one_ply_per_kind(tmp_path: Path) -> None:
    out = synthetic_output()
    root = save(out, tmp_path / "scene", views=ViewSet(count=0), pointcloud=["geometry", "sky", "full_no_edge"])
    assert not (root / "pointcloud.ply").exists()
    meta = json.loads((root / "meta.json").read_text())
    files = {entry["kind"]: entry for entry in meta["pointclouds"]}
    assert set(files) == {"geometry", "sky", "full_no_edge"}
    assert all((root / entry["file"]).exists() for entry in files.values())
    assert files["geometry"]["points"] == 28 * 64 - 4
    assert files["sky"]["points"] == 4 * 64
    assert (root / "pointcloud_sky.ply").stat().st_size > 4 * 64 * 27


def test_ply_records_match_the_header(tmp_path: Path) -> None:
    out = synthetic_output()
    count = export_pointcloud(out, tmp_path / "g.ply", "geometry", budget=100)
    data = (tmp_path / "g.ply").read_bytes()
    header, body = data.split(b"end_header\n", 1)
    assert count == 100
    assert b"element vertex 100" in header
    assert len(body) == 100 * (12 + 12 + 3)
    record = np.frombuffer(body, dtype=np.uint8).reshape(100, 27)
    radii = np.linalg.norm(record[:, :12].copy().view(np.float32), axis=1)
    assert np.all(np.isclose(radii, 2.0, atol=1e-4) | np.isclose(radii, 6.0, atol=1e-4))
    assert np.allclose(np.linalg.norm(record[:, 12:24].copy().view(np.float32), axis=1), 1.0, atol=1e-4)
    assert record[:, 24:].max() <= 255


def test_points_are_geometry_only() -> None:
    out = synthetic_output()
    radii = out.points().norm(dim=-1)
    assert torch.isinf(radii[:4]).all()
    assert torch.allclose(radii[8:20], torch.full_like(radii[8:20], 2.0), atol=1e-4)
