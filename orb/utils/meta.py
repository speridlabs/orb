from __future__ import annotations

import gc
import torch
from typing import Dict


class ModelLifecycleMeta(type):
    """
    Metaclass that injects common load/unload/reload/context-manager logic
    for predictor-style classes.

    Classes using this metaclass are expected to implement:
      - _load_impl(self)   -> None
      - _unload_impl(self) -> None
    and maintain:
      - self._is_loaded: bool
      - self.verbose: bool (optional)
    """

    def __new__(mcls, name, bases, namespace):
        # ------------------------------------------------------------------
        # unload()
        # ------------------------------------------------------------------
        def unload(self) -> None:
            if not getattr(self, "_is_loaded", False):
                if getattr(self, "verbose", False):
                    print(f"{type(self).__name__}: already unloaded.")
                return

            if hasattr(self, "_unload_impl"):
                try:
                    self._unload_impl()  # type: ignore[attr-defined]
                except Exception as exc:
                    if getattr(self, "verbose", False):
                        print(f"{type(self).__name__}: _unload_impl error: {exc!r}")

            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                except Exception:
                    pass

            gc.collect()
            setattr(self, "_is_loaded", False)

            if getattr(self, "verbose", False):
                print(f"{type(self).__name__}: unloaded.")

        namespace.setdefault("unload", unload)

        # ------------------------------------------------------------------
        # reload()
        # ------------------------------------------------------------------
        def reload(self) -> None:
            if getattr(self, "_is_loaded", False):
                if getattr(self, "verbose", False):
                    print(f"{type(self).__name__}: already loaded.")
                return

            if not hasattr(self, "_load_impl"):
                raise NotImplementedError(
                    f"{type(self).__name__} must implement _load_impl() to use reload()."
                )

            self._load_impl()  # type: ignore[attr-defined]
            setattr(self, "_is_loaded", True)

            if getattr(self, "verbose", False):
                print(f"{type(self).__name__}: reloaded.")

        namespace.setdefault("reload", reload)

        # ------------------------------------------------------------------
        # is_loaded()
        # ------------------------------------------------------------------
        def is_loaded(self) -> bool:
            return bool(getattr(self, "_is_loaded", False))

        namespace.setdefault("is_loaded", is_loaded)

        # ------------------------------------------------------------------
        # get_memory_usage()
        # ------------------------------------------------------------------
        def get_memory_usage(self) -> Dict[str, float]:
            stats: Dict[str, float] = {
                "model_loaded": float(getattr(self, "_is_loaded", False))
            }

            if torch.cuda.is_available():
                try:
                    stats["gpu_allocated_mb"] = (
                        torch.cuda.memory_allocated() / 1024.0**2
                    )
                    stats["gpu_reserved_mb"] = (
                        torch.cuda.memory_reserved() / 1024.0**2
                    )
                    stats["gpu_max_allocated_mb"] = (
                        torch.cuda.max_memory_allocated() / 1024.0**2
                    )
                except Exception:
                    pass

            try:
                import psutil  # type: ignore

                process = psutil.Process()
                stats["ram_mb"] = process.memory_info().rss / 1024.0**2
            except Exception:
                pass

            return stats

        namespace.setdefault("get_memory_usage", get_memory_usage)

        # ------------------------------------------------------------------
        # context manager + repr + destructor
        # ------------------------------------------------------------------
        def __enter__(self):
            return self

        namespace.setdefault("__enter__", __enter__)

        def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
            self.unload()
            return False

        namespace.setdefault("__exit__", __exit__)

        def __del__(self):
            try:
                if getattr(self, "_is_loaded", False):
                    self.unload()
            except Exception:
                pass

        namespace.setdefault("__del__", __del__)

        def __repr__(self) -> str:
            status = "loaded" if getattr(self, "_is_loaded", False) else "unloaded"
            return f"{name}(status={status})"

        namespace.setdefault("__repr__", __repr__)

        return super().__new__(mcls, name, bases, namespace)
