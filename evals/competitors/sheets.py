from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from evals.competitors.common import load_map

ROOT: Final = Path(__file__).resolve().parents[2]
SAMPLES: Final = ROOT / "data" / "panoinfinigen" / "samples"
PREDICTIONS: Final = ROOT / "data" / "competitors"
DESTINATION: Final = PREDICTIONS / "sheets"
NONMETRIC: Final = {"pager_scale_invariant", "da2", "da360_vitl", "depth_anywhere"}

@dataclass(frozen=True, slots=True)
class Panel:
    model: str
    title: str
    inset_model: str | None = None
    inset_title: str | None = None


PANELS: Final = (
    Panel("gt", "GT"),
    Panel("orb", "Orb", "orb_4k", "Orb 4K"),
    Panel("pager_metric", "PaGeR metric", "pager_scale_invariant", "PaGeR SI"),
    Panel("da2", "DA2"),
    Panel("dap", "DAP"),
    Panel("da360_vitl", "DA360 L"),
    Panel("depth_anywhere", "Depth Anywhere"),
    Panel("unik3d_vitl", "UniK3D L"),
)


def colorize(depth: np.ndarray, low: float, high: float) -> np.ndarray:
    normalized = np.clip((depth - low) / (high - low), 0.0, 1.0)
    image = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~np.isfinite(depth) | (depth <= 0)] = 0
    return image


def label(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (min(image.shape[1], 12 * len(text) + 16), 30), (0, 0, 0), -1)
    cv2.putText(image, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def display_depth(model: str, sample: Path, gt: np.ndarray) -> np.ndarray:
    depth = gt if model == "gt" else load_map(PREDICTIONS / model / f"{sample.name}.npy")
    if model in NONMETRIC:
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(gt) & (gt > 0.3) & (gt < 70.0)
        return depth * np.median(gt[valid] / depth[valid])
    return depth


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for sample in sorted(SAMPLES.iterdir()):
        gt = load_map(sample / "depth.npy")
        valid_gt = gt[np.isfinite(gt) & (gt > 0.3) & (gt < 70.0)]
        low, high = np.quantile(valid_gt, [0.02, 0.98])
        sheet = np.zeros((640, 2560, 3), dtype=np.uint8)
        for panel_index, panel in enumerate(PANELS):
            depth = display_depth(panel.model, sample, gt)
            rendered = cv2.resize(colorize(depth, float(low), float(high)), (640, 320))
            label(rendered, panel.title)
            if panel.inset_model is not None and panel.inset_title is not None:
                inset_depth = display_depth(panel.inset_model, sample, gt)
                inset = cv2.resize(colorize(inset_depth, float(low), float(high)), (256, 128))
                label(inset, panel.inset_title)
                cv2.rectangle(rendered, (378, 186), (639, 319), (255, 255, 255), 2)
                rendered[190:318, 382:638] = inset
            x = panel_index % 4 * 640
            y = panel_index // 4 * 320
            sheet[y : y + 320, x : x + 640] = rendered
        cv2.imwrite(str(DESTINATION / f"{sample.name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
