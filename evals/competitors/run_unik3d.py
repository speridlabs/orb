import json
import time
import torch
import numpy as np

from pathlib import Path
from typing import Final
from unik3d.models import UniK3D
from unik3d.utils.camera import Spherical

from evals.competitors.common import EVAL_SIZE, read_rgb

SAMPLES: Final = Path("/workspace/data/samples")
DESTINATION: Final = Path("/workspace/results/predictions/unik3d_vitl")


def infer(model: UniK3D, path: Path) -> torch.Tensor:
    rgb = read_rgb(path)
    rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1)
    width, height = EVAL_SIZE
    params = torch.tensor([1.0, 1.0, 1.0, 1.0, width, height, np.pi, np.pi / 2])
    camera = Spherical(params=params)
    output = model.infer(rgb=rgb_tensor, camera=camera, normalize=True)
    return torch.linalg.vector_norm(output["points"], dim=1).squeeze(0)


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    samples = sorted(SAMPLES.iterdir())
    model = UniK3D.from_pretrained("lpiccinelli/unik3d-vitl")
    model.resolution_level = 9
    model.interpolation_mode = "nearest"
    model = model.cuda().eval()
    infer(model, samples[0] / "rgb.png")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    scenes = {}
    for sample in samples:
        torch.cuda.synchronize()
        started = time.perf_counter()
        distance = infer(model, sample / "rgb.png")
        torch.cuda.synchronize()
        wall_time = time.perf_counter() - started
        prediction = distance.float().cpu().numpy().astype(np.float32)
        np.save(DESTINATION / f"{sample.name}.npy", prediction)
        np.save(DESTINATION / f"{sample.name}_invalid.npy", ~np.isfinite(prediction) | (prediction <= 0))
        scenes[sample.name] = {"wall_time_s": wall_time}
        print(sample.name, f"{wall_time:.3f}s", flush=True)
    record = {
        "model": "unik3d_vitl",
        "warmup": "discarded first call on scene 000",
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "scenes": scenes,
    }
    Path("/workspace/results/unik3d_vitl_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
