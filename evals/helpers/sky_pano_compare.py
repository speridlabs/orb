import cv2
import sys
import json
import time
import torch
import numpy as np
import torch.nn.functional as F

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PANOS = ROOT / "data" / "panos"
OUT = ROOT / "data" / "sky_compare"
WORK = (2048, 1024)


def load_pano(path: Path) -> torch.Tensor:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None: raise FileNotFoundError(path)
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, WORK, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img).permute(2, 0, 1).float().cuda() / 255.0


def overlay(rgb: torch.Tensor, sky: np.ndarray) -> np.ndarray:
    img = (rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    tint = img.copy()
    tint[sky] = (0.45 * img[sky] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
    return cv2.cvtColor(tint, cv2.COLOR_RGB2BGR)


class Detector:
    def __init__(self, threshold: float) -> None:
        from orb.stages.depth.loader import load_moge3

        self.model = load_moge3(torch.device("cuda"))
        self.threshold = threshold
        self.prob: np.ndarray | None = None

    def __call__(self, rgb: torch.Tensor) -> np.ndarray:
        model = self.model
        small = F.interpolate(rgb[None], size=(512, 1024), mode="bilinear", align_corners=False).to(model.dtype)
        prob = model.forward(small, num_tokens=model.num_tokens_range[1], refine_steps=0)["mask"].float()
        prob = prob[:, 0] if prob.ndim == 4 else prob
        prob = F.interpolate(prob[:, None], size=rgb.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        self.prob = prob.cpu().numpy()
        return (prob < self.threshold).cpu().numpy()


@torch.inference_mode()
def main(name: str) -> None:
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    run = Detector(float(name.split('_')[1]) if '_' in name else 0.2)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t
    vram_weights = torch.cuda.memory_allocated() / 1e9
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for pano in sorted(PANOS.iterdir()):
        rgb = load_pano(pano)
        run(rgb)
        torch.cuda.synchronize(); t = time.perf_counter()
        sky = run(rgb)
        torch.cuda.synchronize(); infer_s = time.perf_counter() - t
        cv2.imwrite(str(out_dir / f"{pano.stem}.png"), overlay(rgb, sky))
        cv2.imwrite(str(out_dir / f"{pano.stem}_mask.png"), sky.astype(np.uint8) * 255)
        if run.prob is not None: cv2.imwrite(str(out_dir / f"{pano.stem}_prob.png"), (run.prob * 255).astype(np.uint8))
        rows[pano.stem] = {"sky_pct": round(float(sky.mean() * 100), 1), "infer_s": round(infer_s, 3)}
    summary = {"load_s": round(load_s, 2), "vram_weights_gb": round(vram_weights, 2),
               "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "scenes": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(name, json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1])
