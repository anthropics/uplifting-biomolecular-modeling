"""Measure per-fold peak GPU memory for PEAK log lines."""

import sys
from typing import List, Optional, Tuple

GIB = float(2**30)


API = ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved", "memory_allocated")


def _cuda():
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    try:
        ok = cuda is not None and bool(cuda.is_available()) and all(callable(getattr(cuda, name, None)) for name in API)
    except Exception:  # noqa: BLE001
        ok = False
    return cuda if ok else None


def begin() -> bool:
    """Reset the peak memory counters and return whether CUDA memory stats are available."""
    cuda = _cuda()
    if cuda is None:
        return False
    cuda.reset_peak_memory_stats()
    return True


def peak() -> Tuple[Optional[float], Optional[float]]:
    cuda = _cuda()
    if cuda is None:
        return None, None
    return cuda.max_memory_allocated() / GIB, cuda.max_memory_reserved() / GIB


def resident() -> Optional[float]:
    cuda = _cuda()
    return None if cuda is None else cuda.memory_allocated() / GIB


def fmt(v: float) -> str:
    return f"{float(v):.2f}"


def lines(
    item_id: str, seed: int, alloc: Optional[float], reserved: Optional[float], resident_now: Optional[float]
) -> List[str]:
    """Format the PEAK and PEAK-NOTE lines for one fold."""
    if alloc is None or reserved is None:
        return [f"PEAK-NOTE item={item_id} cuda=absent"]
    note = f"PEAK-NOTE item={item_id} seed={'none' if seed is None else int(seed)}" + (
        f" resident_gib={fmt(resident_now)}" if resident_now is not None else " resident_gib=unread"
    )
    return [f"PEAK item={item_id} alloc_gib={fmt(alloc)} reserved_gib={fmt(reserved)}", note]
