#!/usr/bin/env python3

"""
Complete ORB Pipeline - CLI Example
Usage: python example.py panorama.jpg ./output_dir
"""

import sys
from orb import Orb, export_to_colmap

def main():
    if len(sys.argv) < 3:
        print("Usage: python example.py <input_image> <output_path>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2]

    model = Orb(verbose=True)
    pano_predictions = model.predict_multiple(input_path)
    model.unload()

    pano_rgb = input_path
    pano_depth = pano_predictions["depth_image"]
    pano_normal = pano_predictions["normal_image"]

    export_to_colmap(
        verbose=True,
        output_dir=output_dir,
        panorama_rgb=pano_rgb,
        panorama_depth=pano_depth,
        panorama_normal=pano_normal,
    )

    print("✅ Done!")


if __name__ == "__main__":
    main()
