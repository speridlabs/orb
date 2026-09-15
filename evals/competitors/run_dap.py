import cv2
import json
import time
import yaml
import torch
import numpy as np
import torch.nn as nn

from pathlib import Path
from typing import Final
from networks.models import make

from evals.competitors.common import EVAL_SIZE, read_rgb, resize_map

SAMPLES: Final = Path("/workspace/data/samples")
DESTINATION: Final = Path("/workspace/results/predictions/dap")
CONFIG_PATH: Final = Path("/workspace/repos/dap/config/infer.yaml")


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text())
    config["load_weights_dir"] = "/workspace/repos/dap/checkpoints"
    device = "cuda"
    state = torch.load("/workspace/repos/dap/checkpoints/model.pth", map_location=device)
    model = make(config["model"])
    if any(key.startswith("module") for key in state): model = nn.DataParallel(model)
    model = model.to(device)
    model_state = model.state_dict()
    model.load_state_dict({key: value for key, value in state.items() if key in model_state}, strict=False)
    model.eval()
    samples = sorted(SAMPLES.iterdir())

    def infer(path: Path) -> tuple[np.ndarray, np.ndarray]:
        rgb = read_rgb(path)
        native = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)
        image = torch.from_numpy(native.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        with torch.inference_mode():
            output = model(image)
        normalized_depth = output["pred_depth"][0].detach().float().cpu().squeeze().numpy()
        invalid = output["pred_mask"][0].detach().float().cpu().squeeze().numpy() > 0.5
        distance = resize_map(normalized_depth.astype(np.float32)) * 100.0
        invalid_resized = cv2.resize(
            invalid.astype(np.uint8), EVAL_SIZE, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        return distance.astype(np.float32), invalid_resized

    infer(samples[0] / "rgb.png")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    scenes = {}
    for sample in samples:
        torch.cuda.synchronize()
        started = time.perf_counter()
        prediction, invalid = infer(sample / "rgb.png")
        torch.cuda.synchronize()
        wall_time = time.perf_counter() - started
        np.save(DESTINATION / f"{sample.name}.npy", prediction)
        np.save(DESTINATION / f"{sample.name}_invalid.npy", invalid)
        scenes[sample.name] = {"wall_time_s": wall_time}
        print(sample.name, f"{wall_time:.3f}s", flush=True)
    record = {
        "model": "dap",
        "warmup": "discarded first call on scene 000",
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "scenes": scenes,
    }
    Path("/workspace/results/dap_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
