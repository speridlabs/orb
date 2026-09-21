import sys

from orb import Orb, save, export_to_colmap


def main(panorama: str, out: str = "results/orb") -> None:
    model = Orb().cuda()

    result = model(panorama)
    sky_pct = result.sky_mask.float().mean() * 100
    print(f"{result.width}x{result.height} panorama, sky {sky_pct:.1f}%, timings {result.meta['timings_s']}")

    save(result, out)
    export_to_colmap(result, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
