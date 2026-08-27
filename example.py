#!/usr/bin/env python3

"""
Complete ORB Pipeline - CLI Example
Usage:
    python example.py <input_image> <output_path> colmap
    python example.py <input_image> <output_path> normal
"""

import sys
import time
from orb import Orb, export_to_colmap


def print_yaw(predictions):
    decision = predictions["yaw_canonicalization"]
    print(
        f"🧭 Yaw: {decision['verdict']} "
        f"({decision['yaw_deg']:+.2f}°, {decision['shift_px']:+d} px)"
    )


def main():
    if len(sys.argv) < 3:
        print("Usage: python example.py <input_image> <output_path> <scale>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2]
    mode = "colmap"
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

    if mode not in ["colmap", "normal"]:
        print("Error: mode must be 'colmap' or 'normal'")
        sys.exit(1)

    model = Orb(verbose=False, lazy_load_moge=True, canonicalize_yaw=True)

    if mode == "colmap":
        pano_predictions = model.predict_multiple(input_path)
        print_yaw(pano_predictions)
        model.unload()

        pano_rgb = pano_predictions["image"]
        pano_depth = pano_predictions["depth_image"]
        pano_normal = pano_predictions["normal_image"]

        start_time = time.time()
        export_to_colmap(
            verbose=True,
            scene_scale=scale,
            max_points=3_000_000,
            panorama_rgb=pano_rgb,
            output_dir=output_dir,
            panorama_depth=pano_depth,
            panorama_normal=pano_normal,
        )
        print(f"⏱️  COLMAP export time: {time.time() - start_time:.2f} seconds")
    else:
        pano_predictions = model.predict_multiple(
            input_path,
            output_dir=output_dir,
            visualization=True,
        )
        print_yaw(pano_predictions)
        model.unload()

    print("✅ Done!")


if __name__ == "__main__":
    main()
