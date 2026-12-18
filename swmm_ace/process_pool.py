"""Local process pool shared by branch recordings and stress simulations."""

from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import threading

_WARM_POOL: ProcessPoolExecutor | None = None
_WARM_POOL_SIZE = 0
_WARM_POOL_LOCK = threading.Lock()


def _can_use_process_pool() -> bool:
    """Windows spawn needs an importable main file. Run stdin and REPL jobs locally."""
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    return bool(main_file and main_file not in ("<stdin>", "<string>") and Path(main_file).is_file())


def _get_warm_pool(max_workers: int | None = None) -> ProcessPoolExecutor:
    """Reuse worker processes across simulations to avoid repeated Windows spawn costs."""
    global _WARM_POOL, _WARM_POOL_SIZE
    target = max_workers or min(16, max(2, (os.cpu_count() or 4) // 2))
    with _WARM_POOL_LOCK:
        if _WARM_POOL is None or _WARM_POOL_SIZE != target:
            previous = _WARM_POOL
            _WARM_POOL = ProcessPoolExecutor(max_workers=target)
            _WARM_POOL_SIZE = target
            if previous is not None:
                previous.shutdown(wait=False)
        return _WARM_POOL


def _shutdown_warm_pool() -> None:
    global _WARM_POOL, _WARM_POOL_SIZE
    with _WARM_POOL_LOCK:
        if _WARM_POOL is not None:
            _WARM_POOL.shutdown(wait=False)
            _WARM_POOL = None
            _WARM_POOL_SIZE = 0


atexit.register(_shutdown_warm_pool)
