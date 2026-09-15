import json
import time
import torch
import numpy as np

from pathlib import Path
from typing import Final
from da2.model.spherevit import SphereViT

from evals.competitors.common import read_rgb

SAMPLES: Final = Path("/workspace/data/samples")
DESTINATION: Final = Path("/workspace/results/predictions/da2")
CONFIG_PATH: Final = Path("/workspace/repos/da2/configs/infer.json")


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    config = json.loads(CONFIG_PATH.read_text())
    model = SphereViT.from_pretrained("haodongli/DA-2", config=config).to(torch.device("cuda")).eval()
    samples = sorted(SAMPLES.iterdir())

    def infer(path: Path) -> torch.Tensor:
        image = torch.from_numpy(read_rgb(path)).permute(2, 0, 1).float().cuda()[None] / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            return model(image)[0]

    infer(samples[0] / "rgb.png")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    scenes = {}
    for sample in samples:
        torch.cuda.synchronize()
        started = time.perf_counter()
        distance = infer(sample / "rgb.png")
        torch.cuda.synchronize()
        wall_time = time.perf_counter() - started
        prediction = distance.float().cpu().numpy().astype(np.float32)
        np.save(DESTINATION / f"{sample.name}.npy", prediction)
        np.save(DESTINATION / f"{sample.name}_invalid.npy", ~np.isfinite(prediction) | (prediction <= 0))
        scenes[sample.name] = {"wall_time_s": wall_time}
        print(sample.name, f"{wall_time:.3f}s", flush=True)
    record = {
        "model": "da2",
        "warmup": "discarded first call on scene 000",
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "scenes": scenes,
    }
    Path("/workspace/results/da2_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
