from __future__ import annotations

import json
import threading
import numpy as np

from pathlib import Path
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor

from orb.io.shell import SKY_SHELL, sky_radius, with_sky
from orb.io.render import ViewSet, render_views
from orb.io.pointcloud import PointCloudKind, pointcloud_ply, write_ply_file
from orb.io.image import JPEG_PARAMS, depth_preview, float_map, mask_bytes, normal_bytes, rgb_bytes, write_image

from orb.types.output import OrbOutput

type PointClouds = PointCloudKind | Sequence[PointCloudKind]

WRITE_THREADS = 8
PENDING_WRITES = 16


class Writer:
    def __init__(self, pool: ThreadPoolExecutor, pending: int = PENDING_WRITES) -> None:
        self.pool = pool
        self.slots = threading.BoundedSemaphore(pending)
        self.jobs: list[Future[None]] = []

    def image(self, path: Path, array: np.ndarray, params: Sequence[int] = ()) -> None:
        self.slots.acquire()
        job = self.pool.submit(write_image, path, array, params)
        job.add_done_callback(lambda _: self.slots.release())
        self.jobs.append(job)

    def wait(self) -> None:
        for job in self.jobs: job.result()


def save(
    out: OrbOutput,
    path: str | Path,
    views: ViewSet | None = None,
    pointcloud: PointClouds | None = "geometry",
    budget: int | None = None,
    *,
    sky_shell: float | None = SKY_SHELL,
) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    views = ViewSet() if views is None else views
    radius = None if sky_shell is None else sky_radius(out, sky_shell)
    meta: dict[str, object] = dict(out.meta)
    with ThreadPoolExecutor(WRITE_THREADS) as pool:
        writer = Writer(pool)
        writer.image(root / "pano.jpg", rgb_bytes(out.rgb), JPEG_PARAMS)
        writer.image(root / "pano_depth.tiff", float_map(out.distance))
        writer.image(root / "pano_depth.png", depth_preview(out.distance, out.mask))
        writer.image(root / "pano_normal.png", normal_bytes(out.normal))
        writer.image(root / "pano_sky.png", mask_bytes(out.sky_mask))
        writer.image(root / "pano_mask.png", mask_bytes(out.mask))
        if radius is not None:
            writer.image(root / "pano_depth_with_sky.tiff", float_map(with_sky(out, radius)))
            meta["sky_shell"], meta["sky_radius_m"] = sky_shell, round(radius, 3)
        if views.count > 0: meta["views"] = save_views(out, root, views, radius, writer)
        if pointcloud is not None: meta["pointclouds"] = save_pointclouds(out, root, pointcloud, budget, sky_shell)
        writer.wait()
    (root / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return root


def save_views(
    out: OrbOutput, root: Path, views: ViewSet, sky_radius: float | None, writer: Writer
) -> dict[str, object]:
    for name in ("images", "depths", "normals", "masks"): (root / name).mkdir(exist_ok=True)
    rig, rendered = render_views(out, views, sky_radius)
    for index, view in enumerate(rendered):
        stem = f"{index:03d}"
        writer.image(root / "images" / f"{stem}.jpg", rgb_bytes(view.rgb), JPEG_PARAMS)
        writer.image(root / "depths" / f"{stem}.tiff", float_map(view.depth))
        writer.image(root / "normals" / f"{stem}.png", normal_bytes(view.normal))
        writer.image(root / "masks" / f"{stem}.png", mask_bytes(view.mask))
    return {"count": len(rig), "fov_deg": rig.fov_deg, "size": views.resolve_size(out.width)}


def save_pointclouds(
    out: OrbOutput, root: Path, pointcloud: PointClouds, budget: int | None, sky_shell: float | None
) -> list[dict[str, object]]:
    kinds: list[PointCloudKind] = [pointcloud] if isinstance(pointcloud, str) else list(pointcloud)
    written: list[dict[str, object]] = []
    for kind in kinds:
        name = "pointcloud.ply" if isinstance(pointcloud, str) else f"pointcloud_{kind}.ply"
        header, records = pointcloud_ply(out, kind, budget, sky_shell)
        write_ply_file(root / name, header, records)
        written.append({"kind": kind, "file": name, "points": len(records)})
    return written
