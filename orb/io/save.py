from __future__ import annotations

import json

from pathlib import Path

from orb.io.render import ViewSet, render_views
from orb.io.shell import SKY_SHELL, sky_radius, with_sky
from orb.io.pointcloud import PointCloudKind, export_pointcloud
from orb.io.image import write_depth_preview, write_float, write_mask, write_normal, write_rgb

from orb.types.output import OrbOutput


def save(
    out: OrbOutput,
    path: str | Path,
    views: ViewSet | None = None,
    pointcloud: PointCloudKind | None = "geometry",
    budget: int | None = None,
    *,
    sky_shell: float | None = SKY_SHELL,
) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    views = ViewSet() if views is None else views
    radius = None if sky_shell is None else sky_radius(out, sky_shell)
    write_rgb(root / "pano.jpg", out.rgb)
    write_float(root / "pano_depth.tiff", out.distance)
    write_depth_preview(root / "pano_depth.png", out.distance, out.mask)
    write_normal(root / "pano_normal.png", out.normal)
    write_mask(root / "pano_sky.png", out.sky_mask)
    write_mask(root / "pano_mask.png", out.mask)
    meta: dict[str, object] = dict(out.meta)
    if radius is not None:
        write_float(root / "pano_depth_with_sky.tiff", with_sky(out, radius))
        meta["sky_shell"] = sky_shell
        meta["sky_radius_m"] = round(radius, 3)
    if views.count > 0: meta["views"] = save_views(out, root, views, radius)
    if pointcloud is not None:
        count = export_pointcloud(out, root / "pointcloud.ply", pointcloud, budget, sky_shell=sky_shell)
        meta["pointcloud"] = {"kind": pointcloud, "points": count}
    (root / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return root


def save_views(out: OrbOutput, root: Path, views: ViewSet, sky_radius: float | None) -> dict[str, object]:
    for name in ("images", "depths", "normals", "masks"): (root / name).mkdir(exist_ok=True)
    rig, rendered = render_views(out, views, sky_radius)
    for index, view in enumerate(rendered):
        stem = f"{index:03d}"
        write_rgb(root / "images" / f"{stem}.jpg", view.rgb)
        write_float(root / "depths" / f"{stem}.tiff", view.depth)
        write_normal(root / "normals" / f"{stem}.png", view.normal)
        write_mask(root / "masks" / f"{stem}.png", view.mask)
    return {"count": len(rig), "fov_deg": rig.fov_deg, "size": views.resolve_size(out.width)}
