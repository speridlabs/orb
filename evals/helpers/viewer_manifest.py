import cv2
import sys
import json
import torch
import numpy as np

from pathlib import Path

from orb.io.pointcloud import depth_edges, write_ply

from orb.types.erp import erp_directions

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = DATA / "out"
VIEWER = DATA / "viewer"
CLOUDS = VIEWER / "clouds"
MAX_POINTS = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
SKY_MIN = 5_000
VARIANTS = ("full", "nosky", "sky", "noedge_depth")


def main() -> None:
    CLOUDS.mkdir(parents=True, exist_ok=True)
    scenes: dict[str, dict[str, object]] = {}
    for scene_dir in sorted(p for p in OUT.iterdir() if (p / "meta").is_dir()):
        configs: dict[str, dict[str, object]] = {}
        for meta_path in sorted((scene_dir / "meta").glob("*.json"), key=config_rank):
            cfg = meta_path.stem
            if not is_listed(cfg): continue
            meta = json.loads(meta_path.read_text())
            description = CONFIGS.get(cfg, meta.get("description", f"earlier version of final ({cfg})"))
            entry: dict[str, object] = {"meta": meta, "description": description}
            for key, ext in (("depth", "png"), ("depth_raw", "tiff"), ("normal", "png"), ("sky", "png")):
                path = scene_dir / key / f"{cfg}.{ext}"
                if path.exists(): entry[key] = rel(path)
            depth_raw = scene_dir / "depth_raw" / f"{cfg}.tiff"
            if depth_raw.exists(): entry["clouds"] = build_clouds(scene_dir, cfg, depth_raw)
            configs[cfg] = entry
        if configs:
            scenes[scene_dir.name] = {"rgb": rel(scene_dir / "rgb" / "input.png"), "summary": None, "configs": configs}
        print(f"{scene_dir.name}: {len(configs)} configs")
    (VIEWER / "manifest.json").write_text(json.dumps({"scenes": scenes}, indent=1, allow_nan=False))
    print(f"wrote {rel(VIEWER / 'manifest.json')} ({len(scenes)} scenes)")


CONFIGS = {
    "final": "ours, current (v4): MoGe-3 (3 refine steps) on 42 crops, per-view scale alignment, fusion with "
             "vertical-only normal rows (w=10), sky = MoGe mask < 0.2 (upright ERP pass, nadir cap from a "
             "poles-rotated pass) + component filter",
    "final_v5": "4K fusion, 2K sky passes and a 2K crop cap (1024 px crops at 4K working width)",
    "final_nonormals": "v2 WITHOUT any normal rows. Flat clean walls, but poles/door frames/torii bow more",
    "final_normals_smooth": "v2 with MoGe normals averaged over 31 px before the (x+y) normal rows",
    "moge3_s3_base": "MoGe-3 (3 refine steps) + plain HY-World fusion: no alignment, no normals, no fidelity. "
                     "Same depth network as final -> shows what our fusion stack adds",
    "moge3_base": "MoGe-3 base network (0 refine steps) + plain HY-World fusion",
    "moge2_base": "MoGe-2 ViT-L + plain HY-World fusion = the standard 'MoGe panorama' everyone uses",
    "orig": "previous ORB (one SphereViT network on the whole panorama, commit 2b97ea8), metric via MoGe-2 front crop",
}


def config_rank(meta_path: Path) -> tuple[int, str]:
    name = meta_path.stem
    if name in CONFIGS: return (list(CONFIGS).index(name), name)
    if name.startswith("final_v") and name[7:].isdigit(): return (len(CONFIGS), f"{1000 - int(name[7:]):04d}")
    if name.startswith("x_rig_"): return (len(CONFIGS) + 1, name)
    return (len(CONFIGS) + 2, name)


def is_listed(name: str) -> bool:
    return name in CONFIGS or name.startswith("x_rig_") or (name.startswith("final_v") and name[7:].isdigit())


def build_clouds(scene_dir: Path, cfg: str, depth_raw: Path) -> dict[str, str]:
    scene = scene_dir.name
    targets = {v: CLOUDS / f"{scene}__{cfg}__{v}.ply" for v in VARIANTS}
    fresh = depth_raw.stat().st_mtime
    if all(t.exists() and t.stat().st_mtime >= fresh for t in targets.values()):
        return {v: rel(t) for v, t in targets.items() if t.exists()}
    distance = torch.from_numpy(read_image(depth_raw, cv2.IMREAD_UNCHANGED).astype(np.float32))
    height, width = distance.shape
    size = (width, height)
    rgb = cv2.resize(read_image(scene_dir / "rgb" / "input.png"), size, interpolation=cv2.INTER_AREA)
    rgb = torch.from_numpy(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).float() / 255
    finite = torch.isfinite(distance) & (distance > 0)
    sky = finite & (distance >= distance[finite].max() * 0.999)
    sky_path = scene_dir / "sky" / f"{cfg}.png"
    if sky_path.exists():
        sky_image = cv2.resize(read_image(sky_path, cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_NEAREST)
        sky = torch.from_numpy(sky_image > 0)
    geometry = finite & ~sky
    masks = {"full": finite, "nosky": geometry, "sky": finite & sky, "noedge_depth": geometry & ~depth_edges(distance)}
    points = erp_directions(width, height, "cpu") * distance[..., None]
    written: dict[str, str] = {}
    for variant, mask in masks.items():
        count = int(mask.sum())
        if count == 0 or (variant == "sky" and count < SKY_MIN): continue
        target = targets[variant]
        if not (target.exists() and target.stat().st_mtime >= fresh):
            index = torch.nonzero(mask.reshape(-1)).squeeze(1)
            index = index[torch.randperm(index.numel(), generator=torch.Generator().manual_seed(0))[:MAX_POINTS]]
            kept = write_ply(target, points.reshape(-1, 3)[index], rgb.reshape(-1, 3)[index])
            print(f"  {scene}/{cfg}/{variant} -> {kept:,} pts")
        written[variant] = rel(target)
    return written


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None: raise FileNotFoundError(path)
    return image


def rel(path: Path) -> str:
    return str(path.relative_to(DATA))


if __name__ == "__main__":
    main()
