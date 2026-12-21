"""Split large batches into calls that stay within 32-bit kernel index limits."""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from ..mem import row_blocks

__all__ = [
    "BoundRefused", "Chunk", "Plan", "Ceiling", "ceiling", "max_units", "check_bound", "plan_chunks", "RegimePlan",
    "line_fields", "line", "counts", "TAILS", "BOUND_KINDS",
]

TAILS = ("pad", "pieces", "stock")
BOUND_KINDS = ("int32", "certified")  # Allowed values of `Ceiling.kind`.


class BoundRefused(ValueError):
    """Raised before launch when a request exceeds a bound and can't be split."""

    def __init__(self, what: str, requested: int, bound: int, unit: str = "units", advice: str = ""):
        self.requested, self.bound, self.unit = int(requested), int(bound), unit
        msg = f"{what}: {requested} {unit} exceeds the bound ({unit} <= {bound})" + (f"; {advice}" if advice else "")
        super().__init__(msg)


class Chunk(NamedTuple):
    kind: str
    start: int
    n: int
    padded_to: Optional[int] = None


class Plan(NamedTuple):
    requested: int
    chunks: Tuple[Chunk, ...]
    reason: str

    @property
    def n_calls(self) -> int:
        return len(self.chunks)

    @property
    def padded_units(self) -> int:
        return sum((c.padded_to or c.n) - c.n for c in self.chunks)

    def sizes(self) -> List[int]:
        return [c.padded_to or c.n for c in self.chunks]


class Ceiling(NamedTuple):
    n: int
    kind: str
    basis: str


def ceiling(elems_per_unit: int, index_bits: int = 31, cap: Optional[int] = None) -> Ceiling:
    """Return the largest batch size (at least 1) that avoids index overflow, or `cap` if lower.

    `elems_per_unit` is the element count per batch item in the largest int32-indexed tensor.
    """
    if int(elems_per_unit) <= 0:
        raise ValueError(f"elems_per_unit must be positive, got {elems_per_unit}")
    n32 = max(1, (1 << int(index_bits)) // int(elems_per_unit))
    basis32 = f"N x {int(elems_per_unit)} <= 2^{int(index_bits)}"
    if cap is not None and int(cap) < n32:
        return Ceiling(int(cap), "certified", f"supported limit {int(cap)} < int32 limit {n32} ({basis32})")
    return Ceiling(n32, "int32", basis32 + (f"; within the supported limit of {int(cap)}" if cap is not None else ""))


def max_units(elems_per_unit: int, index_bits: int = 31, cap: Optional[int] = None) -> int:
    return ceiling(elems_per_unit, index_bits, cap).n


def check_bound(
    what: str,
    requested: int,
    at_most: Optional[int] = None,
    below: Optional[int] = None,
    unit: str = "units",
    advice: str = "",
) -> None:
    """Raise BoundRefused if `requested` exceeds the limit.

    Give exactly one of `at_most` (largest allowed) or `below` (smallest that overflows).
    """
    if (at_most is None) == (below is None):
        raise ValueError("check_bound: give exactly one of at_most= / below=")
    limit = int(at_most) if at_most is not None else int(below) - 1
    if int(requested) > limit:
        raise BoundRefused(what, requested, limit, unit, advice)


def plan_chunks(B: int, max_b: int, kind: str = "chunk") -> Plan:
    """Split a batch of size `B` into chunks of at most `max_b`, like `torch.split`."""
    B, max_b = int(B), int(max_b)
    if B < 0 or max_b <= 0:
        raise ValueError(f"plan_chunks(B={B}, max_b={max_b}): B >= 0 and max_b >= 1 required")
    chunks = [Chunk(kind, r0, r1 - r0, None) for r0, r1 in row_blocks(B, max_b)]
    if B <= max_b:
        reason = f"B={B} <= bound {max_b}: one call"
    else:
        q, r = divmod(B, max_b)
        reason = (
            f"B={B} > bound {max_b}: {q} call(s) of {max_b}"
            + (f" + 1 of {r}" if r else "")
            + " (same code path for each chunk)"
        )
    return Plan(B, tuple(chunks), reason)


class RegimePlan(object):
    """Split a batch into chunks of the `certified` sizes, largest first, plus a remainder.

    If the remainder is padded, the caller must drop the extra output rows.
    """

    def __init__(
        self,
        certified,
        max_batch: Optional[int] = None,
        tail: str = "pieces",
        piece_cost: Optional[Dict[int, float]] = None,
        pad_allowed: bool = True,
    ):
        if tail not in TAILS:
            raise ValueError(f"tail={tail!r} not in {TAILS}")
        if isinstance(certified, dict):
            routes = {int(k): str(v) for k, v in certified.items()}
        else:
            routes = {int(k): f"b{int(k)}" for k in certified}
        if not routes or any(k <= 0 for k in routes):
            raise ValueError(f"supported batch sizes must be positive and non-empty, got {sorted(routes)}")
        self.dropped = sorted(k for k in routes if max_batch and k > int(max_batch))
        self.routes = {k: v for k, v in routes.items() if k not in self.dropped}
        if not self.routes:
            raise ValueError(f"all supported batch sizes {sorted(routes)} exceed max_batch={max_batch}")
        self.sizes = sorted(self.routes, reverse=True)
        self.max_batch = int(max_batch) if max_batch else None
        self.tail = tail
        self.cost = {int(k): float(v) for k, v in (piece_cost or {}).items()}
        self.pad_allowed = bool(pad_allowed)

    def _covering(self, r: int) -> int:
        """Return the padded call size for a remainder of r units."""
        fits = [s for s in self.sizes if s >= r and s > 1] or [s for s in self.sizes if s >= r]
        return min(fits) if fits else self.sizes[0]

    def plan(self, n: int) -> Plan:
        n = int(n)
        if n < 0:
            raise ValueError(f"plan(n={n}): n >= 0 required")
        chunks = []  # type: List[Chunk]
        s = 0
        rem = n
        for size in self.sizes:
            if size == 1 and self.tail == "pieces" and self.cost and len(self.sizes) > 1:
                break  # Padding may be cheaper than size-1 calls, so compare costs below.
            while rem >= size:
                chunks.append(Chunk(self.routes[size], s, size, None))
                s += size
                rem -= size
        notes = []  # type: List[str]
        if rem:
            cov = self._covering(rem)
            if self.tail == "stock":
                chunks.append(Chunk("stock", s, rem, None))
                notes.append(f"remainder {rem} using the original implementation")
            elif self.tail == "pad":
                if not self.pad_allowed:
                    raise BoundRefused(
                        "RegimePlan(tail='pad')",
                        rem,
                        0,
                        "remainder units",
                        "pad_allowed=False and the request is not divisible by any supported batch size",
                    )
                chunks.append(Chunk(self.routes[cov], s, rem, cov))
                notes.append(
                    f"remainder {rem} as one {self.routes[cov]} call padded to {cov} ({cov - rem} pad rows dropped)"
                )
            else:
                one = 1 in self.routes
                costed = bool(self.cost) and 1 in self.cost and cov in self.cost
                by_pieces = one and (not costed or not self.pad_allowed or rem * self.cost[1] <= self.cost[cov])
                if by_pieces:
                    for i in range(rem):
                        chunks.append(Chunk(self.routes[1], s + i, 1, None))
                    if costed:
                        notes.append(
                            f"remainder {rem} as {rem} x {self.routes[1]} ({rem} x {self.cost[1]:g} = "
                            f"{rem * self.cost[1]:g} <= {self.cost[cov]:g} for one padded {self.routes[cov]})"
                        )
                    else:
                        notes.append(f"remainder {rem} as {rem} x {self.routes[1]}")
                elif self.pad_allowed:
                    chunks.append(Chunk(self.routes[cov], s, rem, cov))
                    why = (
                        f"{rem} x {self.cost[1]:g} = {rem * self.cost[1]:g} > {self.cost[cov]:g}"
                        if (one and costed)
                        else "batch size 1 not supported"
                    )
                    notes.append(
                        f"remainder {rem} as one {self.routes[cov]} call padded to {cov} ({why}; "
                        f"{cov - rem} pad rows dropped)"
                    )
                else:
                    raise BoundRefused(
                        "RegimePlan(tail='pieces')",
                        rem,
                        0,
                        "remainder units",
                        "batch size 1 is not supported and pad_allowed=False",
                    )
        body = ", ".join(f"{v} x {k}" for k, v in _tally(chunks).items()) or "no calls"
        reason = (
            f"B={n}: {body}"
            + (f"; {'; '.join(notes)}" if notes else "")
            + (f"; skipped batch sizes above max_batch {self.max_batch}: {self.dropped}" if self.dropped else "")
        )
        return Plan(n, tuple(chunks), reason)


def _tally(chunks: Sequence[Chunk]) -> Dict[str, int]:
    out = {}  # type: Dict[str, int]
    for c in chunks:
        key = c.kind + (f"(pad {c.padded_to})" if c.padded_to else "")
        out[key] = out.get(key, 0) + 1
    return out


def counts(plan: Plan) -> Dict[str, int]:
    out = {"requested": plan.requested, "calls": plan.n_calls, "padded_rows": plan.padded_units}  # type: Dict[str, int]
    for k, v in _tally(plan.chunks).items():
        key = "calls_" + k.split("(")[0]
        out[key] = out.get(key, 0) + v
    return out


def line_fields(plan: Optional[Plan] = None, bound: Optional[Ceiling] = None) -> Dict[str, str]:
    """Return the plan and bound as string fields for a kit's log line."""
    out = {}  # type: Dict[str, str]
    if plan is not None:
        out["batch_plan"] = plan.reason
    if bound is not None:
        if bound.kind not in BOUND_KINDS:
            raise ValueError(f"bound.kind={bound.kind!r} not in {BOUND_KINDS}")
        out["bound"] = str(int(bound.n))
        out["bound_kind"] = bound.kind
        out["bound_basis"] = bound.basis
    return out


def line(plan: Optional[Plan] = None, bound: Optional[Ceiling] = None) -> str:
    f = line_fields(plan, bound)
    head = f"batch plan: {f['batch_plan']}" if "batch_plan" in f else "batch plan: none"
    return head + (f" | bound={f['bound']} {f['bound_kind']} ({f['bound_basis']})" if "bound" in f else "")
