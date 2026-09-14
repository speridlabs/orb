import sys

import orb


def main(panorama: str, out: str = "results/orb") -> None:
    model = orb.Orb().cuda()

    result = model(panorama)
    sky_pct = result.sky_mask.float().mean() * 100
    print(f"{result.width}x{result.height} panorama, sky {sky_pct:.1f}%, timings {result.meta['timings_s']}")

    orb.save(result, out)
    orb.export_to_colmap(result, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
