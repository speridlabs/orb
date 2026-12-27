import sys
import json
import time

T0 = time.perf_counter()

import psutil  # noqa: E402
import torch  # noqa: E402

from orb.model import FUSION_SIZE, MAX_SIZE, Orb  # noqa: E402

IMPORT_S = time.perf_counter() - T0


def main(panorama: str, max_size: int = MAX_SIZE, fusion_size: int = FUSION_SIZE) -> None:
    process = psutil.Process()
    t = time.perf_counter()
    model = Orb().cuda()
    model.load()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t
    record: dict[str, object] = {
        "gpu": torch.cuda.get_device_name(), "import_s": round(IMPORT_S, 2), "load_s": round(load_s, 2),
        "rss_after_load_gb": round(process.memory_info().rss / 1e9, 2),
        "vram_after_load_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
    }
    totals: list[float] = []
    for name in ("first_call", "second_call", "third_call"):
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        out = model(panorama, max_size=max_size, fusion_size=fusion_size)
        torch.cuda.synchronize()
        totals.append(time.perf_counter() - t)
        record[name] = {
            "total_s": round(totals[-1], 2), "timings_s": out.meta["timings_s"],
            "input_size": out.meta["input_size"], "work_size": out.meta["work_size"],
            "crop": out.meta["crop"], "fusion_size": out.meta["fusion_size"],
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "rss_gb": round(process.memory_info().rss / 1e9, 2), "batch_size": out.meta["batch_size"],
        }
        del out
        torch.cuda.empty_cache()
    record["cold_total_s"] = round(IMPORT_S + load_s + totals[0], 2)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
