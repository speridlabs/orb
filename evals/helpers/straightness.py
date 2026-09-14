import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = json.loads((ROOT / "evals" / "helpers" / "columns.json").read_text())
ANNOT_W, ANNOT_H = 2560, 1280


def column_radius(distance: np.ndarray, box: list[int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = distance.shape
    sx, sy = w / ANNOT_W, h / ANNOT_H
    x0, x1 = int(box[0] * sx), max(int(box[0] * sx) + 1, int(box[1] * sx))
    y0, y1 = int(box[2] * sy), int(box[3] * sy)
    band = distance[y0:y1, x0:x1].astype(np.float64)
    d = np.nanquantile(np.where(band > 0, band, np.nan), 0.3, axis=1)
    ys = np.arange(y0, y1)
    phi = (ys + 0.5) / h * np.pi
    return ys, d * np.sin(phi)


def bend_metrics(ys: np.ndarray, r: np.ndarray) -> dict[str, float] | None:
    ok = np.isfinite(r)
    if ok.sum() < 20:
        return None
    ysv, rv = ys[ok].astype(np.float64), r[ok]
    k = max(9, int(len(rv) * 0.12) | 1)
    smooth = cv2.GaussianBlur(rv.reshape(-1, 1), (1, k), k / 4).ravel()
    basis = np.stack([ysv, np.ones_like(ysv)], -1)
    coef, *_ = np.linalg.lstsq(basis, smooth, rcond=None)
    resid = smooth - basis @ coef
    mean = rv.mean()
    return dict(mean_r=float(mean), bend_pct=float((resid.max() - resid.min()) / mean * 100),
                relstd_pct=float(rv.std() / mean * 100))


@dataclass(frozen=True, slots=True)
class Row:
    scene: str
    column: str
    config: str
    mean_r: float
    bend_pct: float
    relstd_pct: float


def evaluate(scene: str, configs: list[str] | None) -> list[Row]:
    raw_dir = ROOT / "data" / "out" / scene / "depth_raw"
    tiffs = sorted(raw_dir.glob("*.tiff"))
    rows = []
    for tiff in tiffs:
        cfg = tiff.stem
        if configs and cfg not in configs:
            continue
        dist = np.asarray(cv2.imread(str(tiff), cv2.IMREAD_UNCHANGED))
        for cname, box in COLUMNS[scene].items():
            m = bend_metrics(*column_radius(dist, box))
            if m:
                rows.append(Row(scene, cname, cfg, m["mean_r"], m["bend_pct"], m["relstd_pct"]))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="+")
    p.add_argument("--configs", nargs="*", default=None)
    args = p.parse_args()
    rows = [r for s in args.scenes for r in evaluate(s, args.configs)]
    print(f"{'scene':8s} {'column':15s} {'config':16s} {'mean_r':>8s} {'bend%':>7s} {'relstd%':>8s}")
    for r in rows:
        print(f"{r.scene:8s} {r.column:15s} {r.config:16s} {r.mean_r:8.3f} {r.bend_pct:7.2f} {r.relstd_pct:8.2f}")
    by_cfg: dict[str, list[float]] = {}
    for r in rows:
        by_cfg.setdefault(r.config, []).append(r.bend_pct)
    print("\nmean bend% per config:", {k: round(float(np.mean(v)), 2) for k, v in by_cfg.items()})


if __name__ == "__main__":
    main()
