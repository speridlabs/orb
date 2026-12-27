import cv2
import json
import argparse
import numpy as np

from pathlib import Path

from evals.helpers.straightness import bend_metrics

from orb import Orb

from orb.model import FUSION_SIZE, MAX_SIZE

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "panoinfinigen" / "samples"
RESULTS = ROOT / "data" / "panoinfinigen"
EVAL_SIZE = (2560, 1280)
DEPTH_RANGE = (0.3, 70.0)
type Run = tuple[int, int, int]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--max-size", type=int, default=MAX_SIZE)
    parser.add_argument("--fusion-size", type=int, default=FUSION_SIZE)
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()
    model = Orb().cuda()
    model.load()
    rows: list[dict[str, float]] = []
    gt_bends: list[float] = []
    for sample in sorted(p for p in SAMPLES.iterdir() if args.ids is None or p.name in args.ids):
        gt = load_map(sample / "depth.npy")
        normals = load_map(sample / "normals.npy")
        rgb = cv2.resize(read_rgb(sample / "rgb.png"), EVAL_SIZE, interpolation=cv2.INTER_AREA)
        out = model(rgb, max_size=args.max_size, fusion_size=args.fusion_size)
        pred = out.distance.float().cpu().numpy()
        sky = out.sky_mask.cpu().numpy()
        runs = vertical_runs(gt, normals)
        gt_bends += [b for r in runs if (b := run_bend(gt, *r)) is not None]
        row = metrics(pred, gt, sky, runs)
        row["idx"] = float(sample.name)
        rows.append(row)
        print(f"{sample.name} AbsRel {row['absrel'] * 100:6.2f}%  AbsRel(no sky px) {row['absrel_nosky'] * 100:6.2f}%  "
              f"sky {row['sky_pct']:4.1f}%  bend med {row['bend_median']:5.2f}%")
    mean = lambda key: float(np.nanmean([r[key] for r in rows]))  # noqa: E731
    summary = {
        "tag": args.tag, "max_size": args.max_size, "fusion_size": args.fusion_size, "scenes": len(rows),
        "absrel": mean("absrel"), "absrel_nosky": mean("absrel_nosky"), "absrel_aligned": mean("absrel_aligned"),
        "absrel_aligned_nosky": mean("absrel_aligned_nosky"),
        "d1": mean("d1"), "bend_median": mean("bend_median"), "bend_mean": mean("bend_mean"),
        "gt_bend_median": float(np.median(gt_bends)), "sky_pct": mean("sky_pct"), "rows": rows,
    }
    (RESULTS / f"eval_{args.tag}.json").write_text(json.dumps(summary, indent=1))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items() if k != "rows"})


def metrics(pred: np.ndarray, gt: np.ndarray, sky: np.ndarray, runs: list[Run]) -> dict[str, float]:
    valid = np.isfinite(pred) & (pred > 0) & (gt > DEPTH_RANGE[0]) & (gt < DEPTH_RANGE[1])
    rel = np.abs(pred - gt)[valid] / gt[valid]
    scale = float(np.median(gt[valid] / pred[valid]))
    rel_aligned = np.abs(pred * scale - gt)[valid] / gt[valid]
    nosky = valid & ~sky
    bends = [b for r in runs if (b := run_bend(pred, *r)) is not None]
    return {
        "absrel": float(rel.mean()), "absrel_nosky": float((np.abs(pred - gt)[nosky] / gt[nosky]).mean()),
        "absrel_aligned": float(rel_aligned.mean()),
        "absrel_aligned_nosky": float((np.abs(pred * scale - gt)[nosky] / gt[nosky]).mean()),
        "d1": float((rel_aligned < 0.25).mean()), "scale": scale,
        "sky_pct": float(sky.mean() * 100), "bend_median": float(np.median(bends)) if bends else float("nan"),
        "bend_mean": float(np.mean(bends)) if bends else float("nan"), "runs": float(len(bends)),
    }


def load_map(path: Path) -> np.ndarray:
    return cv2.resize(np.load(path).astype(np.float32), EVAL_SIZE, interpolation=cv2.INTER_NEAREST)


def vertical_runs(depth: np.ndarray, normals: np.ndarray, min_len: int = 80, stride: int = 16) -> list[Run]:
    width = depth.shape[1]
    log_d = np.log(np.maximum(depth, 1e-3))
    jump = np.zeros(depth.shape, dtype=bool)
    jump[1:] = np.abs(log_d[1:] - log_d[:-1]) > 0.02
    ok = (np.abs(normals[..., 1]) < 0.1) & ~jump & (depth > DEPTH_RANGE[0]) & (depth < DEPTH_RANGE[1])
    runs: list[Run] = []
    for x in range(0, width, stride):
        column = np.concatenate([ok[:, x], [False]])
        start = None
        for y, on in enumerate(column):
            if on and start is None: start = y
            elif not on and start is not None:
                if y - start >= min_len: runs.append((x, start, y))
                start = None
    return runs


def run_bend(distance: np.ndarray, x: int, y0: int, y1: int) -> float | None:
    ys = np.arange(y0, y1)
    phi = (ys + 0.5) / distance.shape[0] * np.pi
    result = bend_metrics(ys, distance[y0:y1, x].astype(np.float64) * np.sin(phi))
    return None if result is None else result["bend_pct"]


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None: raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    main()
