from __future__ import annotations

import gc
import torch
from typing import Dict


class ModelLifecycleMeta(type):
    """Metaclass injecting load/unload/reload logic for predictor classes.

    Expects: _load_impl(), _unload_impl(), _is_loaded, verbose (optional)
    """

    def __new__(mcls, name, bases, namespace):
        def unload(self) -> None:
            if not getattr(self, "_is_loaded", False): return
            if hasattr(self, "_unload_impl"): self._unload_impl()  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            gc.collect()
            self._is_loaded = False

        def reload(self) -> None:
            if getattr(self, "_is_loaded", False): return
            if not hasattr(self, "_load_impl"): raise NotImplementedError(f"{type(self).__name__} must implement _load_impl()")
            self._load_impl()  
            self._is_loaded = True

        def is_loaded(self) -> bool:
            return getattr(self, "_is_loaded", False)

        def get_memory_usage(self) -> Dict[str, float]:
            stats = {"model_loaded": float(self.is_loaded())}

            if torch.cuda.is_available():
                stats.update({
                    "gpu_allocated_mb": torch.cuda.memory_allocated() / 1024**2,
                    "gpu_reserved_mb": torch.cuda.memory_reserved() / 1024**2,
                    "gpu_max_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
                })

            try:
                import psutil
                stats["ram_mb"] = psutil.Process().memory_info().rss / 1024**2
            except ImportError:
                pass

            return stats

        namespace.setdefault("unload", unload)
        namespace.setdefault("reload", reload)
        namespace.setdefault("is_loaded", is_loaded)
        namespace.setdefault("get_memory_usage", get_memory_usage)
        namespace.setdefault("__enter__", lambda self: self)
        namespace.setdefault("__exit__", lambda self, *_: (self.unload(), False)[1])
        namespace.setdefault("__del__", lambda self: self.is_loaded() and self.unload())
        namespace.setdefault("__repr__", lambda self: f"{name}(status={'loaded' if self.is_loaded() else 'unloaded'})")

        return super().__new__(mcls, name, bases, namespace)
