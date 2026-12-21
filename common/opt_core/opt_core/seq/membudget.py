"""Shape and memory checks that fall back to upstream instead of running out of memory."""

from __future__ import annotations

import sys
from collections import OrderedDict
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from ..mem import Ledger

__all__ = [
    "ShapeTable", "LinearNeed", "Decision", "DeviceBudget", "ReasonCounter", "free_device_bytes",
    "CudaUnavailable", "GIB", "line_fields",
]

GIB = float(1 << 30)


class CudaUnavailable(RuntimeError):
    """Raised when torch sees no CUDA device."""


class ShapeTable(object):
    """Validated input shapes for each GPU class, such as H100.

    The longest class name found in the device name wins.
    """

    def __init__(self, certified: Mapping[str, Iterable[Sequence[int]]]):
        self.certified = OrderedDict(
            (str(c), {tuple(int(x) for x in s) for s in shapes}) for c, shapes in certified.items()
        )  # type: Dict[str, Set[Tuple[int, ...]]]

    @classmethod
    def compose(
        cls, base: Mapping[str, Iterable[Sequence[int]]], added: Mapping[str, Iterable[Sequence[int]]]
    ) -> "ShapeTable":
        keys = list(base) + [k for k in added if k not in base]
        return cls(OrderedDict((k, set(map(tuple, base.get(k, ()))) | set(map(tuple, added.get(k, ())))) for k in keys))

    def device_class(self, device_name: Optional[str]) -> Optional[str]:
        name = device_name or ""
        hits = [(len(c), -i, c) for i, c in enumerate(self.certified) if c in name]
        return max(hits)[2] if hits else None

    def admit(
        self,
        shape: Sequence[int],
        device_name: Optional[str],
        blockers: Optional[Sequence[Tuple[str, object, str]]] = None,
    ) -> Tuple[str, Optional[str]]:
        """Return which implementation to run and the reason for any fallback."""
        for tag, value, detail in blockers or ():
            if value is not None:
                return "stock", f"{tag}|{detail}"
        cls_ = self.device_class(device_name)
        if cls_ is None:
            return "stock", f"device_class|no verified shapes for {device_name!r}"
        shp = tuple(int(x) for x in shape)
        if shp not in self.certified[cls_]:
            return "stock", f"shape|{_fmt_shape(shp)} not verified on {cls_} (verified: {sorted(self.certified[cls_])})"
        return "kit", None

    def line(self, device_name: Optional[str]) -> str:
        cls_ = self.device_class(device_name)
        if cls_ is None:
            return f"shapes=none ({device_name!r} not in {sorted(self.certified)})"
        return f"shapes={cls_}:" + ";".join(_fmt_shape(s) for s in sorted(self.certified[cls_]))


def _fmt_shape(shape: Sequence[int]) -> str:
    if len(shape) == 2:
        return f"(B={shape[0]}, L={shape[1]})"
    return "(" + ", ".join(str(x) for x in shape) + ")"


class LinearNeed(object):
    """Estimate memory needs, scaling persistent buffers by L and upstream activations by B*L."""

    def __init__(self, base_B: int, base_L: int, store_bytes: int, stock_peak_delta_bytes: int = 0):
        self.B0, self.L0 = int(base_B), int(base_L)
        self.store_bytes, self.stock_peak_delta_bytes = int(store_bytes), int(stock_peak_delta_bytes)

    def at(self, B: int, L: int) -> Tuple[int, int, str]:
        need = int(self.store_bytes * (float(L) / self.L0)) if self.L0 else int(self.store_bytes)
        stock = int(self.stock_peak_delta_bytes * (float(B) * L) / max(self.B0 * self.L0, 1))
        basis = (
            f"resident buffers at L={self.L0} ({round(self.store_bytes / GIB, 2)} GiB) scaled by L/{self.L0}; the "
            f"original code's peak memory increase at (B={self.B0}, L={self.L0}) "
            f"({round(self.stock_peak_delta_bytes / GIB, 2)} GiB) scaled by B·L"
        )
        return need, stock, basis


class Decision(NamedTuple):
    key: Tuple
    ok: bool
    need_gib: float
    stock_need_gib: float
    free_gib: float
    margin_gib: float
    reason: str
    need_bytes: int = 0
    stock_need_bytes: int = 0


def free_device_bytes(device=None) -> Tuple[int, int]:
    """Return `(free, total)` bytes, counting memory cached by the allocator as free."""
    from .numerics import require_torch
    from ..mem.budget import device_free_bytes

    torch = require_torch()
    free = device_free_bytes(device)
    if free is None:
        raise CudaUnavailable("free_device_bytes needs a CUDA device (torch.cuda.is_available() is False)")
    _free_raw, total = torch.cuda.mem_get_info(device)
    return int(free), int(total)


class DeviceBudget(object):
    """Check that the kit's and upstream's memory needs plus a margin fit in free memory."""

    def __init__(
        self, *, margin_bytes: int, reserve_frac: float, total_bytes: Optional[int] = None, tag: str = "membudget"
    ):
        self.margin_bytes, self.reserve_frac, self.total_bytes, self.tag = (
            int(margin_bytes),
            float(reserve_frac),
            total_bytes,
            tag,
        )
        self.decided = {}  # type: Dict[Tuple, Decision]
        self.decisions = []  # type: List[Decision]

    def margin(self, total: Optional[int]) -> int:
        return self.margin_bytes + int(self.reserve_frac * (total or self.total_bytes or 0))

    def fits(
        self,
        key,
        need_bytes: int,
        stock_need_bytes: int = 0,
        free_bytes: Optional[int] = None,
        total_bytes: Optional[int] = None,
        basis: str = "",
        note: str = "",
    ) -> Decision:
        """Return the decision for `key`, reusing a cached one unless the need changed."""
        key = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        prev = self.decided.get(key)
        if prev is not None:
            if (prev.need_bytes, prev.stock_need_bytes) == (int(need_bytes), int(stock_need_bytes)):
                return prev
            note = (
                (note + " " if note else "") + "(re-decided: need changed from "
                f"{round(prev.need_bytes / GIB, 2)}+{round(prev.stock_need_bytes / GIB, 2)} GiB to "
                f"{round(int(need_bytes) / GIB, 2)}+{round(int(stock_need_bytes) / GIB, 2)} GiB)"
            )
        if free_bytes is None:
            free_bytes, total = free_device_bytes()
        else:
            total = total_bytes if total_bytes is not None else self.total_bytes
        m = self.margin(total)
        ok = int(free_bytes) >= int(need_bytes) + int(stock_need_bytes) + m
        verdict = "budget ok" if ok else "over budget"
        reason = (
            f"shape {_fmt_shape(key)}: {verdict}{(' ' + note) if note else ''} (kit buffers ≈ "
            f"{round(need_bytes / GIB, 2)} GiB + original code ≈ {round(stock_need_bytes / GIB, 2)} GiB + margin "
            f"{round(m / GIB, 2)} GiB {'≤' if ok else '>'} free {round(free_bytes / GIB, 2)} "
            f"GiB{'; ' + basis if basis else ''}){'' if ok else ' so this shape falls back to the original code'}"
        )
        d = Decision(
            key, ok, round(need_bytes / GIB, 2), round(stock_need_bytes / GIB, 2), round(free_bytes / GIB, 2),
            round(m / GIB, 2), reason, int(need_bytes), int(stock_need_bytes),
        )
        self.decided[key] = d
        self.decisions.append(d)
        return d

    def forget(self, key) -> None:
        key = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        self.decided.pop(key, None)

    def lines(self) -> List[str]:
        return [d.reason for d in self.decisions]


class ReasonCounter(object):
    """Count fallbacks by reason type, the text before `|`, and print the first of each type."""

    def __init__(
        self, tag: str, verb: str = "STOCK PATH", stream=None, ledger: Optional[Ledger] = None, prefix: str = "routed_"
    ):
        self.tag, self.verb, self.stream, self.prefix = tag, verb, stream, prefix
        self.ledger = ledger if ledger is not None else Ledger()
        self.announced = set()  # type: Set[str]

    def record(self, reason: str) -> int:
        key = reason.split("|", 1)[0]
        n = self.ledger.count(self.prefix + key, 1)
        if key not in self.announced:
            self.announced.add(key)
            print(f"[{self.tag}] {self.verb} {reason}", file=self.stream or sys.stderr, flush=True)
        return n

    @property
    def counts(self) -> Dict[str, int]:
        return {k[len(self.prefix) :]: int(v) for k, v in self.ledger.facts().items() if k.startswith(self.prefix)}

    def line(self) -> str:
        c = self.counts
        if not c:
            return "routed=none"
        return "routed=" + ",".join(f"{k}:{v}" for k, v in sorted(c.items()))


def line_fields(
    table: Optional[ShapeTable] = None,
    device_name: Optional[str] = None,
    budget: Optional[DeviceBudget] = None,
    counter: Optional[ReasonCounter] = None,
) -> Dict[str, str]:
    out = {}  # type: Dict[str, str]
    if table is not None:
        out["shapes"] = table.line(device_name).split("=", 1)[1]
    if budget is not None:
        out["membudget"] = budget.decisions[-1].reason if budget.decisions else "none decided"
    if counter is not None:
        out["routed"] = counter.line().split("=", 1)[1]
    return out
