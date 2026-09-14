import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from orb.io.pointcloud import depth_edges, write_ply
from orb.stages.split.gnomonic import erp_directions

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
        for meta_path in sorted((scene_dir / "meta").glob("*.json")):
            cfg = meta_path.stem
            entry: dict[str, object] = {"meta": json.loads(meta_path.read_text())}
            for key, ext in (("depth", "png"), ("depth_raw", "tiff"), ("normal", "png"), ("sky", "png")):
                path = scene_dir / key / f"{cfg}.{ext}"
                if path.exists(): entry[key] = rel(path)
            depth_raw = scene_dir / "depth_raw" / f"{cfg}.tiff"
            if depth_raw.exists(): entry["clouds"] = build_clouds(scene_dir, cfg, depth_raw)
            configs[cfg] = entry
        if configs:
            scenes[scene_dir.name] = {"rgb": rel(scene_dir / "rgb" / "input.png"), "summary": None, "configs": configs}
        print(f"{scene_dir.name}: {len(configs)} configs")
    (VIEWER / "manifest.json").write_text(json.dumps({"scenes": scenes}, indent=1))
    print(f"wrote {rel(VIEWER / 'manifest.json')} ({len(scenes)} scenes)")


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
