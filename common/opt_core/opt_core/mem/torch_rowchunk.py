"""Evaluate row-independent pair-tensor modules in row blocks to cut peak memory.

Each block is written into one preallocated output, so temporaries cover one block of rows rather
than all N rows.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import Ledger, MemLeverRefused, row_blocks
from .patchset import PatchSet

__all__ = [
    "torch_module", "is_oom", "pair_ok", "rowchunk_apply", "rowchunk_tensor", "rowchunk_concat", "PatchSet", "FreeList",
    "free_storage",
]

_TORCH = None


def torch_module(lever: str = "mem"):
    """Return `torch`, imported on first use."""
    global _TORCH
    if _TORCH is None:
        try:
            import torch  # noqa: WPS433
        except Exception as exc:  # noqa: BLE001
            raise MemLeverRefused(lever, f"failed to import torch ({type(exc).__name__}: {exc})") from None
        _TORCH = torch
    return _TORCH


from ..oom import is_oom  # noqa: E402,F401


def pair_ok(x: Any, min_tokens: int, row_dim: int = -3, col_dim: int = -2) -> bool:
    """Return True if `x` is a square pair tensor with at least `min_tokens` rows.

    Return False if `x` requires grad while grad mode is enabled.
    """
    torch = torch_module()
    if not torch.is_tensor(x) or x.dim() < 3:
        return False
    n_r, n_c = int(x.shape[row_dim]), int(x.shape[col_dim])
    if n_r != n_c or n_r < int(min_tokens):
        return False
    if torch.is_grad_enabled() and bool(getattr(x, "requires_grad", False)):
        return False
    return True


def _narrow_len(r0: int, r1: int) -> int:
    if r1 <= r0:
        raise ValueError(f"empty row block ({r0}, {r1})")
    return r1 - r0


def rowchunk_apply(
    fn_rows: Callable[[int, int], Any],
    n: int,
    rows: int,
    *,
    row_dim: int = -3,
    out: Any = None,
    out_dtype: Any = None,
    ledger: Optional[Ledger] = None,
    key: Optional[str] = None,
    lever: str = "rowchunk",
) -> Any:
    """Call `fn_rows(r0, r1)` for each row block and copy each result into one output."""
    torch = torch_module(lever)
    blocks = row_blocks(n, rows)
    if not blocks:
        raise ValueError("rowchunk_apply: n == 0")
    ref_shape: Optional[Tuple[int, ...]] = None
    for r0, r1 in blocks:
        piece = fn_rows(r0, r1)
        if not torch.is_tensor(piece):
            raise MemLeverRefused(lever, f"fn_rows({r0}, {r1}) returned {type(piece).__name__}, not a tensor")
        rd = row_dim % piece.dim()
        if int(piece.shape[rd]) != _narrow_len(r0, r1):
            raise MemLeverRefused(
                lever,
                f"fn_rows({r0}, {r1}) returned shape {tuple(piece.shape)}: dim {row_dim} does not "
                "match the row block size",
            )
        shp = tuple(int(s) for i, s in enumerate(piece.shape) if i != rd)
        if ref_shape is None:
            ref_shape = shp
            full = list(piece.shape)
            full[rd] = int(n)
            if out is None:
                out = torch.empty(tuple(full), dtype=(out_dtype or piece.dtype), device=piece.device)
            else:
                if tuple(int(s) for s in out.shape) != tuple(full) or out.device != piece.device:
                    raise MemLeverRefused(
                        lever, f"out {tuple(out.shape)}@{out.device} does not match pieces {tuple(full)}@{piece.device}"
                    )
        elif shp != ref_shape:
            raise MemLeverRefused(
                lever, f"fn_rows({r0}, {r1}) returned off-row shape {shp}, first block gave {ref_shape}"
            )
        out.narrow(rd, r0, r1 - r0).copy_(piece)
        del piece
    if ledger is not None and key:
        ledger.count(key)
    return out


def rowchunk_tensor(
    fn: Callable[[Any], Any],
    x: Any,
    rows: int,
    *,
    row_dim: int = -3,
    out: Any = None,
    out_dtype: Any = None,
    ledger: Optional[Ledger] = None,
    key: Optional[str] = None,
    lever: str = "rowchunk",
) -> Any:
    """Apply `fn` to row blocks of `x` and assemble the output."""
    torch_module(lever)
    rd = row_dim % x.dim()
    n = int(x.shape[rd])
    return rowchunk_apply(
        lambda r0, r1: fn(x.narrow(rd, r0, r1 - r0)),
        n,
        rows,
        row_dim=rd - x.dim(),
        out=out,
        out_dtype=out_dtype,
        ledger=ledger,
        key=key,
        lever=lever,
    )


def rowchunk_concat(
    fns_rows: Sequence[Callable[[int, int], Any]],
    n: int,
    rows: int,
    *,
    row_dim: int = -3,
    cat_dim: int = -1,
    out_dtype: Any = None,
    widths: Optional[Sequence[int]] = None,
    ledger: Optional[Ledger] = None,
    key: Optional[str] = None,
    lever: str = "rowchunk",
) -> Any:
    """Concatenate `fns_rows` outputs along `cat_dim` by row block, without full-size temporaries."""
    torch = torch_module(lever)
    L = len(fns_rows)
    if L == 0:
        raise ValueError("rowchunk_concat: no producers")
    blocks = row_blocks(n, rows)
    if not blocks:
        raise ValueError("rowchunk_concat: n == 0")
    out = None
    offs: List[int] = []
    rd = cd = 0
    for li, fn_rows in enumerate(fns_rows):
        for r0, r1 in blocks:
            piece = fn_rows(r0, r1)
            if not torch.is_tensor(piece):
                raise MemLeverRefused(lever, f"producer {li} returned {type(piece).__name__}, not a tensor")
            if out is None:
                rd, cd = row_dim % piece.dim(), cat_dim % piece.dim()
                if rd == cd:
                    raise ValueError("rowchunk_concat: row_dim and cat_dim are the same dim")
                w0 = int(piece.shape[cd])
                ws = [int(w) for w in widths] if widths is not None else [w0] * L
                if len(ws) != L:
                    raise ValueError(f"rowchunk_concat: {len(ws)} widths for {L} producers")
                offs = [sum(ws[:i]) for i in range(L)] + [sum(ws)]
                full = list(piece.shape)
                full[rd], full[cd] = int(n), offs[-1]
                dt = out_dtype or piece.dtype
                out = torch.empty(tuple(full), dtype=dt, device=piece.device)
                if ledger is not None and key:
                    ledger.set(
                        f"{key}_dtype", f"{str(dt).replace('torch.', '')}_from_{str(piece.dtype).replace('torch.', '')}"
                    )
            if int(piece.shape[rd]) != _narrow_len(r0, r1):
                raise MemLeverRefused(
                    lever,
                    f"producer {li} rows ({r0},{r1}) returned shape {tuple(piece.shape)}: dim {row_dim} does not "
                    "match the row block size",
                )
            if int(piece.shape[cd]) != offs[li + 1] - offs[li]:
                raise MemLeverRefused(
                    lever, f"producer {li} has width {int(piece.shape[cd])}, expected {offs[li + 1] - offs[li]}"
                )
            expect = list(out.shape)
            expect[rd], expect[cd] = r1 - r0, int(piece.shape[cd])
            if [int(s) for s in piece.shape] != expect:
                raise MemLeverRefused(lever, f"producer {li} returned {tuple(piece.shape)}, expected {tuple(expect)}")
            out.narrow(rd, r0, r1 - r0).narrow(cd, offs[li], offs[li + 1] - offs[li]).copy_(piece)
            del piece
    if ledger is not None and key:
        ledger.count(key)
    return out


def _storage_ptr(t: Any) -> Optional[int]:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:  # noqa: BLE001
        return None


def free_storage(t: Any, poison: bool = False) -> int:
    """Free the storage behind `t` and return its byte count.

    Don't use `t` or its views afterward. `poison=True` fills `t` with NaN or its dtype's max
    instead of freeing.
    """
    torch = torch_module("free")
    st = t.untyped_storage()
    nb = int(st.nbytes())
    if nb == 0:
        return 0
    if poison:
        with torch.no_grad():
            if t.dtype.is_floating_point or t.dtype.is_complex:
                t.fill_(float("nan"))
            elif t.dtype == torch.bool:
                t.fill_(True)
            else:
                t.fill_(torch.iinfo(t.dtype).max)
        return nb
    st.resize_(0)
    return nb


class FreeList:
    """Collect tensors to free in `release()`, skipping any that alias protected tensors.

    Call `clear()` before each input so pending frees from a failed input do not carry over.
    """

    def __init__(self, lever: str = "free", poison: bool = False):
        self.lever = str(lever)
        self.poison = bool(poison)
        self._lock = threading.Lock()
        self._pending: List[Any] = []
        self.errors: List[str] = []
        self.log: List[Dict[str, Any]] = []

    @staticmethod
    def _walk(obj: Any, visit: Callable[[Any], None]) -> None:
        torch = torch_module()
        if torch.is_tensor(obj):
            visit(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                FreeList._walk(v, visit)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                FreeList._walk(v, visit)

    def register(self, candidates: Any, protect: Any = (), ledger: Optional[Ledger] = None) -> int:
        prot = set()
        self._walk(protect, lambda t: prot.add(_storage_ptr(t)))
        prot.discard(None)
        keep: List[Any] = []
        skipped = [0]

        def _cand(t):
            if not t.is_cuda and t.device.type != "cpu":
                return
            p = _storage_ptr(t)
            if p is None or p in prot:
                skipped[0] += 1
                return
            keep.append(t)

        self._walk(candidates, _cand)
        with self._lock:
            self._pending = keep
        if ledger is not None and skipped[0]:
            ledger.count("free_skipped_aliased", skipped[0])
        return len(keep)

    def release(self, where: str, ledger: Optional[Ledger] = None) -> int:
        with self._lock:
            pend, self._pending = self._pending, []
        if not pend:
            return 0
        nbytes = n = 0
        for t in pend:
            try:
                nb = free_storage(t, poison=self.poison)
                if nb:
                    nbytes += nb
                    n += 1
            except Exception as exc:  # noqa: BLE001
                txt = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:300]
                self.errors.append(f"{where}: {txt}")
                if ledger is not None:
                    ledger.count("free_errors")
        if ledger is not None:
            ledger.count("free_events")
            ledger.count("free_tensors", n)
            ledger.set("free_bytes_last", nbytes)
            ledger.peak("free_bytes_max", nbytes)
            if self.poison:
                ledger.count("free_poisoned", n)
                ledger.set("free_mode", "poison")
        self.log.append(
            {
                "where": where,
                "tensors": n,
                "GiB": round(nbytes / 2**30, 3),
                "mode": "poison" if self.poison else "release",
            }
        )
        del pend
        return nbytes

    def clear(self) -> None:
        with self._lock:
            self._pending = []
