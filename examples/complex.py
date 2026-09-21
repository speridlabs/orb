import sys

from orb import Panorama, save

from orb.io import ViewSet

from orb.stages.split import icosphere_rig
from orb.stages import Fusion, MoGe3, ScaleAlign, Sky, Split, Surface

from orb.types import FusedScene


def main(panorama: str, out: str = "results/orb") -> None:
    depth = MoGe3(refine_steps=1).cuda()
    split = Split(icosphere_rig(views=42, fov_deg=90.0))

    sky = Sky(depth)
    surface = Surface()
    align = ScaleAlign()
    fuse = Fusion(use_normals=True)

    full = Panorama.parse(panorama, depth.device)
    work = full.limit(4096)
    views = align(depth(split(work)))
    fused = fuse(views, width=2048)
    result = surface(FusedScene(full, fused, sky(work, threshold=0.25)))

    views = ViewSet(count=42, fov_deg=90.0, size=1024)
    save(result, out, views=views, pointcloud="geometry_no_edge", budget=4_000_000)


if __name__ == "__main__":
    main(*sys.argv[1:])
