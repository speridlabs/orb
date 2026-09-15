import json
import time
import torch
import numpy as np

from pathlib import Path
from typing import Final
from src.pager import Pager
from omegaconf import OmegaConf
from dataloaders._base import NORMALIZE
from huggingface_hub import hf_hub_download
from src.utils.geometry_utils import cubemap_to_erp, erp_to_cubemap

from evals.competitors.common import read_rgb

SAMPLES: Final = Path("/workspace/data/samples")
RESULTS: Final = Path("/workspace/results")


def prepare(path: Path, face_size: int, cube_fov: float) -> torch.Tensor:
    rgb = torch.from_numpy(read_rgb(path)).float().permute(2, 0, 1) / 255.0
    return erp_to_cubemap(NORMALIZE(rgb), face_w=face_size, fov=cube_fov).unsqueeze(0)


def main() -> None:
    device = torch.device("cuda")
    config_path = hf_hub_download(repo_id="prs-eth/PaGeR", filename="config.yaml")
    config = OmegaConf.load(config_path)
    face_size = int(config.face_size)
    cube_fov = float(getattr(config, "cube_fov", 90.0))
    pager = Pager("prs-eth/PaGeR", cfg=config, device=device)
    pager.get_intrinsics_extrinsics(image_size=face_size, fov=cube_fov)
    pager.model.to(device, dtype=pager.weight_dtype).eval()
    samples = sorted(SAMPLES.iterdir())

    @torch.inference_mode()
    def infer(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cubemap = prepare(path, face_size, cube_fov).to(device)
        output = pager(cubemap, dtype=torch.float16, skip_heads={"scale_outdoor"})
        metric, _ = pager.process_depth_output(
            output["depth"][0], orig_size=(1280, 2560), log_scale=output["scale"]
        )
        relative, _ = pager.process_depth_output(output["depth"][0], orig_size=(1280, 2560))
        alpha, _, _ = pager._sky_blend_alpha(output["sky"][0], 0.3, 0.0, 5)
        sky = cubemap_to_erp(
            alpha, erp_h=1280, erp_w=2560, fov=cube_fov, mode="nearest"
        ).squeeze() > 0.5
        return metric.squeeze(), relative.squeeze(), sky

    infer(samples[0] / "rgb.png")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    destinations = {
        "pager_metric": RESULTS / "predictions" / "pager_metric",
        "pager_scale_invariant": RESULTS / "predictions" / "pager_scale_invariant",
    }
    for destination in destinations.values():
        destination.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for sample in samples:
        torch.cuda.synchronize()
        started = time.perf_counter()
        metric, relative, sky = infer(sample / "rgb.png")
        torch.cuda.synchronize()
        wall_time = time.perf_counter() - started
        for name, prediction_tensor in (("pager_metric", metric), ("pager_scale_invariant", relative)):
            prediction = prediction_tensor.float().cpu().numpy().astype(np.float32)
            invalid = ~np.isfinite(prediction) | (prediction <= 0) | sky.cpu().numpy()
            np.save(destinations[name] / f"{sample.name}.npy", prediction)
            np.save(destinations[name] / f"{sample.name}_invalid.npy", invalid)
        scenes[sample.name] = {"wall_time_s": wall_time}
        print(sample.name, f"{wall_time:.3f}s", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    for name in destinations:
        record = {
            "model": name,
            "warmup": "discarded first call on scene 000",
            "peak_vram_gb": peak,
            "scenes": scenes,
        }
        (RESULTS / f"{name}_runtime.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
