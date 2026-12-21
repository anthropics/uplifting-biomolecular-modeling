"""Compute how many rows can be processed at once within a memory budget."""

from __future__ import annotations

from typing import Optional, Sequence

from . import MemLeverRefused

__all__ = ["nbytes", "rows_within", "device_free_bytes", "budget_bytes"]


def nbytes(shape: Sequence[int], itemsize: int) -> int:
    n = int(itemsize)
    for s in shape:
        n *= int(s)
    return n


def rows_within(
    budget_bytes: int, bytes_per_row: int, n: int, floor: int = 1, multiple: int = 1, lever: str = "budget"
) -> int:
    """Return how many of `n` rows fit the budget, rounded down to `multiple` unless all fit."""
    n, floor, multiple = int(n), max(1, int(floor)), max(1, int(multiple))
    if n < 1:
        raise ValueError("rows_within: n must be >= 1")
    bpr = max(1, int(bytes_per_row))
    r = int(budget_bytes) // bpr
    if r >= n:
        return n
    r -= r % multiple
    if r < floor:
        raise MemLeverRefused(
            lever,
            f"budget of {int(budget_bytes) / 2**30:.2f} GiB fits only {int(budget_bytes) // bpr} rows of "
            f"{bpr / 2**20:.1f} MiB each, minimum is {floor} (in multiples of {multiple})",
        )
    return r


def _device_index(torch, device) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    idx = getattr(torch.device(device) if isinstance(device, str) else device, "index", device)
    return int(torch.cuda.current_device()) if idx is None else int(idx)


def device_free_bytes(device=None, *, ignore_cap: bool = False) -> Optional[int]:
    """Return free GPU bytes, or None without CUDA.

    Counts the allocator's reserved but unallocated memory as free, limited by torch's per-process
    memory fraction unless `ignore_cap`.
    """
    try:
        import torch  # noqa: WPS433
    except Exception:  # noqa: BLE001
        return None
    if not torch.cuda.is_available():
        return None
    from .. import arch

    index = _device_index(torch, device)
    memory = arch.device_memory(index)
    if memory["free_bytes"] is None:
        return None
    room = int(memory["free_bytes"]) + int(torch.cuda.memory_reserved(device))
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if fraction and not ignore_cap and (cap := fraction(index)) < 1:
        room = min(room, int(cap * memory["total_bytes"]))
    return max(0, room - int(torch.cuda.memory_allocated(device)))


def within_cap(free: int, need: int, device=None) -> int:
    """Return `free`, or the room under torch's per-process cap if `need` bytes can't fit there."""
    room = device_free_bytes(device)
    return free if room is None or need <= room else min(free, room)


def budget_bytes(frac: float, reserve_bytes: int = 0, device=None) -> Optional[int]:
    """Return `frac` of the free GPU bytes, minus `reserve_bytes`, or None without CUDA."""
    if not 0.0 < float(frac) <= 1.0:
        raise ValueError(f"budget frac must be in (0, 1] (got {frac!r})")
    free = device_free_bytes(device)
    if free is None:
        return None
    return max(0, int(free * float(frac)) - int(reserve_bytes))
