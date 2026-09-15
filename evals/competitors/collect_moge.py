import argparse
import json
from pathlib import Path
from typing import Final

import cv2
import numpy as np

RESULTS: Final = Path("/workspace/results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("raw")
    args = parser.parse_args()
    model_name = str(args.model)
    raw = RESULTS / str(args.raw)
    destination = RESULTS / "predictions" / model_name
    destination.mkdir(parents=True, exist_ok=True)
    for depth_path in sorted(raw.glob("*/rgb/distance.npy")):
        scene_id = depth_path.parents[1].name
        prediction = np.load(depth_path).astype(np.float32)
        mask = cv2.imread(str(depth_path.with_name("mask.png")), cv2.IMREAD_GRAYSCALE)
        if mask is None: raise FileNotFoundError(depth_path.with_name("mask.png"))
        invalid = (mask == 0) | ~np.isfinite(prediction) | (prediction <= 0)
        np.save(destination / f"{scene_id}.npy", prediction)
        np.save(destination / f"{scene_id}_invalid.npy", invalid)
    runtime = json.loads((raw / "runtime.json").read_text())
    runtime["model"] = model_name
    runtime["scenes"] = {row["id"]: {"wall_time_s": row["wall_time_s"]} for row in runtime["scenes"]}
    (RESULTS / f"{model_name}_runtime.json").write_text(json.dumps(runtime, indent=2))


if __name__ == "__main__":
    main()
