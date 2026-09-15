import cv2
import json
import time
import torch
import numpy as np

from pathlib import Path
from typing import Final
from torchvision import transforms
from baseline_models.UniFuse.networks import UniFuse

from evals.competitors.depth_anywhere_projection import Equirec2Cube

SAMPLES: Final = Path("/workspace/data/samples")
DESTINATION: Final = Path("/workspace/results/predictions/depth_anywhere")
CHECKPOINT: Final = Path("/workspace/repos/depth-anywhere/checkpoints/UniFuse/UniFuse_st3d.pth")


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None: raise FileNotFoundError(path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (2560, 1280), interpolation=cv2.INTER_AREA)


def resize_map(values: np.ndarray) -> np.ndarray:
    return cv2.resize(values.astype(np.float32), (2560, 1280), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    np.bool = np.bool_
    model = UniFuse(
        num_layers=18,
        equi_h=512,
        equi_w=1024,
        pretrained=True,
        max_depth=10.0,
        fusion_type="cee",
        se_in_fusion=True,
    ).cuda()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cuda"))
    model.eval()
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    projection = Equirec2Cube(equ_h=512, equ_w=1024, face_w=256)
    samples = sorted(SAMPLES.iterdir())

    def infer(path: Path) -> torch.Tensor:
        rgb = cv2.resize(read_rgb(path), (1024, 512), interpolation=cv2.INTER_AREA)
        cube = projection.run(rgb)
        erp_tensor = normalize(torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0).cuda()[None]
        cube_tensor = normalize(torch.from_numpy(cube).float().permute(2, 0, 1) / 255.0).cuda()[None]
        with torch.inference_mode():
            return model(erp_tensor, cube_tensor)["pred_depth"].float().cpu().squeeze()

    infer(samples[0] / "rgb.png")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    scenes = {}
    for sample in samples:
        torch.cuda.synchronize()
        started = time.perf_counter()
        native = infer(sample / "rgb.png")
        torch.cuda.synchronize()
        wall_time = time.perf_counter() - started
        disparity = resize_map(native.numpy().astype(np.float32))
        invalid = ~np.isfinite(disparity) | (disparity <= 0)
        prediction = np.zeros_like(disparity)
        np.divide(1.0, disparity, out=prediction, where=~invalid)
        np.save(DESTINATION / f"{sample.name}.npy", prediction)
        np.save(DESTINATION / f"{sample.name}_disparity.npy", disparity)
        np.save(DESTINATION / f"{sample.name}_invalid.npy", invalid)
        scenes[sample.name] = {"wall_time_s": wall_time}
        print(sample.name, f"{wall_time:.3f}s", flush=True)
    record = {
        "model": "depth_anywhere",
        "native_size": [1024, 512],
        "warmup": "discarded first call on scene 000",
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "scenes": scenes,
    }
    Path("/workspace/results/depth_anywhere_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
