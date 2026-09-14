from __future__ import annotations

import torch

from orb.model import Orb


def main() -> None:
    model = Orb().cuda()
    model.load()
    model(torch.rand(256, 512, 3), max_size=512, fusion_size=256)
    print("orb: weights cached and kernels compiled")


if __name__ == "__main__":
    main()
