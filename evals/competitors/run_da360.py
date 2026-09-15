import cv2
import json
import time
import torch
import networks
import numpy as np

from pathlib import Path
from typing import Final

from evals.competitors.common import read_rgb, resize_map

SAMPLES: Final = Path("/workspace/data/samples")
DESTINATION: Final = Path("/workspace/results/predictions/da360_vitl")
CHECKPOINT: Final = Path("/workspace/repos/da360/checkpoints/DA360_large.pth")


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(CHECKPOINT)
    height = int(checkpoint.get("height", 518))
    width = int(checkpoint.get("width", 1036))
    encoder = str(checkpoint.get("dinov2_encoder", "vitl"))
    network_name = str(checkpoint.get("net", "DA360"))
    model = getattr(networks, network_name)(height, width, dinov2_encoder=encoder).cuda()
    state = model.state_dict()
    model.load_state_dict({key: value for key, value in checkpoint.items() if key in state}, strict=False)
    model.eval()
    samples = sorted(SAMPLES.iterdir())

    def infer(path: Path) -> tuple[np.ndarray, np.ndarray]:
        rgb = cv2.resize(read_rgb(path), (width, height), interpolation=cv2.INTER_AREA)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().cuda()[None] / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
        with torch.inference_mode():
            disparity = model((image - mean) / std)["pred_disp"][0].float().cpu().squeeze().numpy()
        invalid_native = ~np.isfinite(disparity) | (disparity <= 0)
        distance_native = np.zeros_like(disparity, dtype=np.float32)
        np.divide(1.0, disparity, out=distance_native, where=~invalid_native)
        return resize_map(distance_native), resize_map(disparity.astype(np.float32))

    infer(samples[0] / "rgb.png")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    scenes = {}
    for sample in samples:
        torch.cuda.synchronize()
        started = time.perf_counter()
        prediction, disparity = infer(sample / "rgb.png")
        torch.cuda.synchronize()
        wall_time = time.perf_counter() - started
        invalid = ~np.isfinite(prediction) | (prediction <= 0)
        np.save(DESTINATION / f"{sample.name}.npy", prediction)
        np.save(DESTINATION / f"{sample.name}_disparity.npy", disparity)
        np.save(DESTINATION / f"{sample.name}_invalid.npy", invalid)
        scenes[sample.name] = {"wall_time_s": wall_time}
        print(sample.name, f"{wall_time:.3f}s", flush=True)
    record = {
        "model": "da360_vitl",
        "native_size": [width, height],
        "warmup": "discarded first call on scene 000",
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "scenes": scenes,
    }
    Path("/workspace/results/da360_vitl_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
