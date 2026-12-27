import json
import time
import torch
import psutil
import argparse

from pathlib import Path

from orb import Orb

from orb.io import sky_radius, with_sky
from orb.io.image import write_depth_preview, write_float, write_mask, write_normal, write_rgb

from orb.model import FUSION_SIZE, MAX_SIZE

ROOT = Path(__file__).resolve().parents[2]
PANOS = ROOT / "data" / "panos_4k"
OUT = ROOT / "data" / "out"
RESULTS = ROOT / "data" / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--max-size", type=int, default=MAX_SIZE)
    parser.add_argument("--fusion-size", type=int, default=FUSION_SIZE)
    parser.add_argument("--sky-threshold", type=float, default=0.2)
    parser.add_argument("--sky-shell", type=float, default=3.0)
    parser.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args()

    process = psutil.Process()
    t0 = time.perf_counter()
    model = Orb().cuda()
    model.load()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    scenes: dict[str, dict[str, object]] = {}
    rows = {
        "tag": args.tag, "max_size": args.max_size, "fusion_size": args.fusion_size, "sky_shell": args.sky_shell,
        "load_s": round(load_s, 2),
        "scenes": scenes,
    }
    panos = sorted(p for p in PANOS.iterdir() if args.scenes is None or p.stem in args.scenes)
    for pano in panos:
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        out = model(pano, max_size=args.max_size, fusion_size=args.fusion_size, sky_threshold=args.sky_threshold)
        torch.cuda.synchronize()
        total = time.perf_counter() - t
        scene = OUT / pano.stem
        for sub in ("depth_raw", "depth", "normal", "sky", "meta", "rgb"):
            (scene / sub).mkdir(parents=True, exist_ok=True)
        radius = sky_radius(out, args.sky_shell)
        write_float(scene / "depth_raw" / f"{args.tag}.tiff", with_sky(out, radius))
        write_depth_preview(scene / "depth" / f"{args.tag}.png", out.distance, out.mask)
        write_normal(scene / "normal" / f"{args.tag}.png", out.normal)
        write_mask(scene / "sky" / f"{args.tag}.png", out.sky_mask)
        if not (scene / "rgb" / "input.png").exists(): write_rgb(scene / "rgb" / "input.png", out.rgb)
        record = {
            "total_s": round(total, 2), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "rss_gb": round(process.memory_info().rss / 1e9, 2),
            "sky_pct": round(float(out.sky_mask.float().mean()) * 100, 2),
            "hole_pct": round(float(out.holes.float().mean()) * 100, 3),
            "sky_shell": args.sky_shell, "sky_radius_m": round(radius, 3),
            **out.meta,
        }
        (scene / "meta" / f"{args.tag}.json").write_text(json.dumps(record, indent=1, default=str))
        scenes[pano.stem] = record
        print(f"{pano.stem:10s} {total:6.1f}s  peak {record['peak_vram_gb']:.2f} GB  {out.meta['timings_s']}")
        del out
        torch.cuda.empty_cache()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"bench_{args.tag}.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
