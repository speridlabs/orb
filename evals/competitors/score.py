import json
from pathlib import Path
from typing import Final

import numpy as np

from evals.competitors.common import affine_disparity_score, load_map, score_depth

ROOT: Final = Path(__file__).resolve().parents[2]
SAMPLES: Final = ROOT / "data" / "panoinfinigen" / "samples"
PREDICTIONS: Final = ROOT / "data" / "competitors"
OUTPUT: Final = ROOT / "evals" / "competitors" / "results.json"
AFFINE_MODELS: Final = {"da360_vitl", "depth_anywhere"}
NOTES: Final = {
    "orb": "2560x1280 ERP input; default max_size=2048/fusion_size=1024; metric radial out.distance.",
    "orb_4k": "2560x1280 ERP input; max_size=4096/fusion_size=2048; metric radial out.distance.",
    "pager_metric": (
        "2560x1280 ERP converted by PaGeR to six 504px faces; unified checkpoint indoor scale head; "
        "official z-depth-to-Euclidean conversion and ERP stitch produce metric radial distance."
    ),
    "pager_scale_invariant": (
        "Same PaGeR forward pass, but official depth output processed without the indoor log-scale head; radial "
        "scale-invariant distance."
    ),
    "da2": (
        "2560x1280 ERP input; official SphereViT internally uses 580k-620k pixels and returns scale-invariant "
        "radial distance at input size; cuDNN SDP disabled after its torch 2.5 build had no H100 execution plan."
    ),
    "dap": (
        "Official fixed 1024x512 input, output resized nearest; checkpoint emits radial depth normalized by the "
        "training 100m maximum, multiplied by 100 to metres; official predicted invalid mask excluded."
    ),
    "da360_vitl": (
        "Official ViT-L 1036x518 input, output resized nearest; scale-invariant disparity guarded at zero and "
        "inverted to radial distance."
    ),
    "depth_anywhere": (
        "Official UniFuse Structured3D checkpoint at 1024x512, output resized nearest; affine-invariant disparity "
        "guarded at zero and inverted to radial distance."
    ),
    "unik3d_vitl": (
        "2560x1280 spherical-camera input at resolution level 9; radial distance is the norm of the metric point "
        "map; nearest interpolation with a one-line align_corners fix in the official postprocess."
    ),
    "moge2_panorama": (
        "Official split-and-fuse panorama path with 512px perspective views and Ruicheng/moge-2-vitl-normal; "
        "point-map norms fused as radial distance; final resize changed to nearest for this protocol."
    ),
    "moge3_panorama": (
        "Same official panorama path with Ruicheng/moge-3-vitl and default three refinement steps; manual "
        "model-class import because the pinned script hardcodes v1; radial point-map norm."
    ),
}


def main() -> None:
    models = sorted(path.name for path in PREDICTIONS.iterdir() if path.is_dir() and path.name != "sheets")
    model_results = {}
    common_sky_dir = PREDICTIONS / "orb"
    for model_name in models:
        model_dir = PREDICTIONS / model_name
        runtime_path = PREDICTIONS / f"{model_name}_runtime.json"
        runtime = json.loads(runtime_path.read_text())
        rows = {}
        scene_scores = []
        affine_absrels = []
        affine_delta1s = []
        for sample in sorted(SAMPLES.iterdir()):
            prediction = load_map(model_dir / f"{sample.name}.npy")
            gt = load_map(sample / "depth.npy")
            sky = load_map(common_sky_dir / f"{sample.name}_sky.npy") > 0.5
            invalid_path = model_dir / f"{sample.name}_invalid.npy"
            invalid = load_map(invalid_path) > 0.5 if invalid_path.exists() else np.zeros_like(sky)
            score = score_depth(prediction, gt, sky | invalid).json()
            score["wall_time_s"] = float(runtime["scenes"][sample.name]["wall_time_s"])
            scene_scores.append(score)
            if model_name in AFFINE_MODELS:
                disparity = load_map(model_dir / f"{sample.name}_disparity.npy")
                affine = affine_disparity_score(disparity, gt, sky | invalid).json()
                rows[sample.name] = {**score, "affine_disparity": affine}
                affine_absrels.append(affine["absrel"])
                affine_delta1s.append(affine["delta1"])
            else:
                rows[sample.name] = score
        mean = {key: float(np.mean([row[key] for row in scene_scores])) for key in scene_scores[0]}
        if model_name in AFFINE_MODELS:
            mean["affine_disparity_absrel"] = float(np.mean(affine_absrels))
            mean["affine_disparity_delta1"] = float(np.mean(affine_delta1s))
        model_results[model_name] = {
            "notes": NOTES[model_name],
            "peak_vram_gb": float(runtime["peak_vram_gb"]),
            "mean": mean,
            "scenes": rows,
        }
    OUTPUT.write_text(json.dumps({"protocol_version": 1, "models": model_results}, indent=2))


if __name__ == "__main__":
    main()
