from __future__ import annotations

import json

from pathlib import Path

from orb.io.render import ViewSet, render_views
from orb.io.pointcloud import PointCloudKind, export_pointcloud, shelled
from orb.io.image import write_depth_preview, write_float, write_mask, write_normal, write_rgb

from orb.types.output import OrbOutput


def save(
    out: OrbOutput,
    path: str | Path,
    views: ViewSet | None = None,
    pointcloud: PointCloudKind | None = "geometry",
    budget: int | None = None,
) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    views = ViewSet() if views is None else views
    write_rgb(root / "pano.jpg", out.rgb)
    write_float(root / "pano_depth.tiff", shelled(out))
    write_depth_preview(root / "pano_depth.png", out.distance, out.geometry_mask)
    write_normal(root / "pano_normal.png", out.normal)
    write_mask(root / "pano_sky.png", out.sky_mask)
    write_mask(root / "pano_mask.png", out.mask)
    meta = dict(out.meta, sky_radius=round(out.sky_radius, 3))
    if views.count > 0: meta["views"] = save_views(out, root, views)
    if pointcloud is not None:
        count = export_pointcloud(out, root / "pointcloud.ply", pointcloud, budget)
        meta["pointcloud"] = {"kind": pointcloud, "points": count}
    (root / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return root


def save_views(out: OrbOutput, root: Path, views: ViewSet) -> dict[str, object]:
    for name in ("images", "depths", "normals", "masks"): (root / name).mkdir(exist_ok=True)
    rig, rendered = render_views(out, views)
    for index, view in enumerate(rendered):
        stem = f"{index:03d}"
        write_rgb(root / "images" / f"{stem}.jpg", view.rgb)
        write_float(root / "depths" / f"{stem}.tiff", view.depth)
        write_normal(root / "normals" / f"{stem}.png", view.normal)
        write_mask(root / "masks" / f"{stem}.png", view.mask & ~view.sky)
    return {"count": len(rig), "fov_deg": rig.fov_deg, "size": views.resolve_size(out.width)}
