from __future__ import annotations

import sys
import torch
import shutil

from pathlib import Path
from huggingface_hub import hf_hub_download

from orb.model import Orb

from orb.stages.depth.loader import CHECKPOINT


def main() -> None:
    cached = Path(hf_hub_download(CHECKPOINT, "model.pt"))
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
        print(f"orb: weights copied to {target} ({target.stat().st_size / 1e9:.2f} GB)")
    model = Orb().cuda()
    model.load()
    model(torch.rand(256, 512, 3), max_size=512, fusion_size=256)
    print("orb: weights cached and kernels compiled")


if __name__ == "__main__":
    main()
