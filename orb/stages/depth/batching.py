from __future__ import annotations

from collections.abc import Callable

import torch

MAX_BATCH = 16
VRAM_FRACTION = 0.6


def run_microbatched(count: int, batch_size: int | None, step: Callable[[int, int], None]) -> int:
    start = 0
    if batch_size is None:
        batch_size = _probe_batch_size(step)
        start = 1
    while start < count:
        end = min(count, start + batch_size)
        try:
            step(start, end)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size == 1: raise
            batch_size = max(1, batch_size // 2)
            continue
        start = end
    return batch_size


def _probe_batch_size(step: Callable[[int, int], None]) -> int:
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step(0, 1)
    torch.cuda.synchronize()
    per_sample = max(torch.cuda.max_memory_allocated() - before, 64 << 20)
    free, _ = torch.cuda.mem_get_info()
    return int(max(1, min(MAX_BATCH, (free * VRAM_FRACTION) // per_sample)))
