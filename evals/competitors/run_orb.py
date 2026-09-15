import json
import time
import torch
import numpy as np

from pathlib import Path
from typing import Final

from evals.competitors.common import read_rgb

from orb import Orb

SAMPLES: Final = Path("/workspace/data/samples")
RESULTS: Final = Path("/workspace/results")
CONFIGS: Final = {"orb": (2048, 1024), "orb_4k": (4096, 2048)}


def main() -> None:
    model = Orb().cuda().eval()
    model.load()
    samples = sorted(SAMPLES.iterdir())
    for name, (max_size, fusion_size) in CONFIGS.items():
        destination = RESULTS / "predictions" / name
        destination.mkdir(parents=True, exist_ok=True)
        rgb_warm = read_rgb(samples[0] / "rgb.png")
        model(rgb_warm, max_size=max_size, fusion_size=fusion_size)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        scenes = {}
        for sample in samples:
            rgb = read_rgb(sample / "rgb.png")
            torch.cuda.synchronize()
            started = time.perf_counter()
            out = model(rgb, max_size=max_size, fusion_size=fusion_size)
            torch.cuda.synchronize()
            wall_time = time.perf_counter() - started
            distance = out.distance.float().cpu().numpy().astype(np.float32)
            sky = out.sky_mask.cpu().numpy().astype(bool)
            invalid = (~out.mask.cpu().numpy()).astype(bool)
            np.save(destination / f"{sample.name}.npy", distance)
            np.save(destination / f"{sample.name}_sky.npy", sky)
            np.save(destination / f"{sample.name}_invalid.npy", invalid)
            scenes[sample.name] = {"wall_time_s": wall_time, "stage_timings_s": out.meta["timings_s"]}
            print(name, sample.name, f"{wall_time:.3f}s", flush=True)
        record = {
            "model": name,
            "max_size": max_size,
            "fusion_size": fusion_size,
            "warmup": "discarded first call on scene 000",
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
            "scenes": scenes,
        }
        (RESULTS / f"{name}_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
