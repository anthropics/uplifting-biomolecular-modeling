"""Count kernel runs, fallbacks and errors per optimization, and compare counter snapshots.

A snapshot maps each optimization to counts keyed `<kind>:<detail>`.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SERVED, FALLBACK, ERROR = "served", "fallback", "error"
STOCK_BY_CELL_ASIDE = "stock_row_by_cell"
STOCK_BY_CELL_HEADS = (
    "stock", "statement", "stock_statement", "stock_row", "stock_row_by_cell", "stock_op",
    "library_op", "cueq", "torch_math",
)


def is_stock_by_cell(reason: Any) -> bool:
    """Return True if a fallback reason says the kernel dispatcher chose an upstream or library op."""
    r = str(reason or "").strip().lower()
    if not r:
        return False
    head = r
    for sep in (":", "(", " ", "="):
        head = head.split(sep, 1)[0]
    return head in STOCK_BY_CELL_HEADS


def stock_by_cell_aside(fallbacks: Mapping[str, int], served: int, errors: Mapping[str, int]) -> Optional[str]:
    """Return `STOCK_BY_CELL_ASIDE` if the dispatcher always chose an upstream or library op."""
    if served or errors or not fallbacks or sum(int(n) for n in fallbacks.values()) <= 0:
        return None
    return STOCK_BY_CELL_ASIDE if all(is_stock_by_cell(r) for r, n in fallbacks.items() if int(n) > 0) else None


STATES = ("on", "off", "skipped")
EVENT_PREFIXES = (FALLBACK + ":", ERROR + ":")


def _key(kind: str, detail: Any) -> str:
    return f"{kind}:{detail}"


class Ledger:
    """Count kernel runs, fallbacks and errors for one optimization in this process."""

    def __init__(
        self,
        name: str,
        *,
        impl: Optional[str] = None,
        origin: Optional[str] = None,
        min_tokens: Optional[int] = None,
        expected: Iterable[str] = (),
        max_shapes: int = 8,
    ):
        self.name = str(name)
        self.impl = impl
        self.origin = origin
        self.min_tokens = min_tokens
        self.expected = tuple(expected)
        self.max_shapes = int(max_shapes)
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}
        self._shapes: Dict[str, int] = {}
        self._facts: Dict[str, Any] = {}
        self._words: List[str] = []
        self.first: Optional[dict] = None

    def _add(self, key: str, n: int) -> int:
        with self._lock:
            v = self._counts.get(key, 0) + int(n)
            self._counts[key] = v
            return v

    def serve(
        self, shape: Optional[str] = None, *, impl: Optional[str] = None, n: int = 1, first: Optional[Mapping] = None
    ) -> int:
        """Count a call handled by `impl` and record its shape. Return the new count for `impl`."""
        v = self._add(_key(SERVED, impl if impl is not None else (self.impl if self.impl is not None else "kernel")), n)
        if shape is not None or (first is not None and self.first is None):
            with self._lock:
                if shape is not None and (shape in self._shapes or len(self._shapes) < self.max_shapes):
                    self._shapes[shape] = self._shapes.get(shape, 0) + int(n)
                if first is not None and self.first is None:
                    self.first = dict(first)
        return v

    def fallback(self, reason: str, n: int = 1) -> int:
        return self._add(_key(FALLBACK, reason), n)

    def error(self, exc: Any, n: int = 1) -> int:
        name = exc if isinstance(exc, str) else (exc.__name__ if isinstance(exc, type) else type(exc).__name__)
        return self._add(_key(ERROR, name), n)

    def count(self, key: str, n: int = 1) -> int:
        with self._lock:
            v = int(self._facts.get(key, 0) or 0) + int(n)
            self._facts[key] = v
            return v

    def peak(self, key: str, value: Any) -> Any:
        with self._lock:
            cur = self._facts.get(key)
            if cur is None or value > cur:
                self._facts[key] = value
            return self._facts[key]

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._facts[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._facts.get(key, default)

    def word(self, key: str, value: Any) -> str:
        """Record `key=value` for the report and return it formatted."""
        from .report import word as _word

        with self._lock:
            self._facts[key] = value
            if key not in self._words:
                self._words.append(key)
        return _word(key, value)

    def words(self) -> List[str]:
        from .report import word as _word

        with self._lock:
            return [_word(k, self._facts[k]) for k in self._words if k in self._facts]

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))

    def facts(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._facts)

    def _by_kind(self, kind: str) -> Dict[str, int]:
        p = kind + ":"
        with self._lock:
            return dict(sorted((k[len(p) :], v) for k, v in self._counts.items() if k.startswith(p)))

    @property
    def served(self) -> int:
        return sum(self._by_kind(SERVED).values())

    @property
    def fallbacks(self) -> Dict[str, int]:
        return self._by_kind(FALLBACK)

    @property
    def errors(self) -> Dict[str, int]:
        return self._by_kind(ERROR)

    @property
    def shapes(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._shapes)

    @property
    def calls(self) -> int:
        with self._lock:
            return sum(self._counts.values())

    @property
    def partial(self) -> bool:
        c = self.counts()
        return bool(c) and not any(k.startswith(SERVED + ":") for k in c)

    @property
    def state(self) -> str:
        return "on" if self.served > 0 else "skipped"

    def skip_reason(self) -> Optional[str]:
        if self.served > 0:
            return None
        fb, err = self.fallbacks, self.errors
        if not fb and not err:
            return "no_calls"
        kind, table = ("all_fallback", fb) if sum(fb.values()) >= sum(err.values()) else ("all_error", err)
        top = sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return f"{kind}:{top}"

    def unexpected(self) -> Dict[str, int]:
        return {r: n for r, n in self.fallbacks.items() if r not in self.expected}

    def fields(self) -> Dict[str, Any]:
        fb = self.fallbacks
        return {
            "name": self.name,
            "impl": self.impl,
            "origin": self.origin,
            "state": self.state,
            "served": self.served,
            "fallback": sum(fb.values()),
            "fallback_by": fb,
            "errors": self.errors,
            "min_tokens": self.min_tokens,
            "shapes": self.shapes,
            "partial": self.partial,
            "calls": self.calls,
            "first": self.first,
            "facts": self.facts(),
            "words": self.words(),
        }

    def clear(self) -> None:
        with self._lock:
            self._counts.clear()
            self._shapes.clear()
            self._facts.clear()
            self._words.clear()
            self.first = None

    def gate(self, name: Optional[str] = None, *, require_served: bool = True):
        """Return a `Gate` that checks for errors, unexpected fallbacks, or a kernel that never ran."""
        from .gates import Gate
        from .report import kv

        f = self.fields()
        gname = name or self.name
        words = tuple(f["words"])
        if f["errors"]:
            return Gate(name=gname, ok=False, reason="kernel error: " + kv(errors=f["errors"]), details=f, words=words)
        unexp = self.unexpected()
        if unexp:
            return Gate(
                name=gname,
                ok=False,
                reason="unexpected fallback: " + kv(fallback_by=dict(sorted(unexp.items()))),
                details=f,
                words=words,
            )
        if require_served and f["calls"] > 0 and f["served"] == 0:
            aside = stock_by_cell_aside(f["fallback_by"], f["served"], f["errors"])
            if aside:
                return Gate(
                    name=gname,
                    ok=True,
                    details=dict(f, aside=aside),
                    words=words + (("aside:" + aside,) if ("aside:" + aside) not in words else ()),
                )
            return Gate(
                name=gname,
                ok=False,
                reason=f"{f['calls']} calls, none handled by the kernel ({self.skip_reason()})",
                details=f,
                words=words,
            )
        return Gate(name=gname, ok=True, details=f, words=words)

    def pairs(self, state: Optional[str] = None, reason: Optional[str] = None) -> List[Tuple[str, Any]]:
        f = self.fields()
        out: List[Tuple[str, Any]] = [
            ("impl", f["impl"]),
            ("origin", f["origin"]),
            ("served", f["served"]),
            ("fallback", f["fallback"]),
            ("fallback_by", f["fallback_by"]),
        ]
        if f["errors"]:
            out.append(("errors", f["errors"]))
        if f["min_tokens"] is not None:
            out.append(("min_tokens", f["min_tokens"]))
        out.append(("shapes", f["shapes"]))
        out += sorted(f["facts"].items())
        return out

    def line(self, tag: str, state: Optional[str] = None, reason: Optional[str] = None, **evidence) -> str:
        """Return a log line with this optimization's state and counts."""
        from .report import lever_line

        st = state if state is not None else self.state
        why = reason if reason is not None else (self.skip_reason() if st != "on" else None)
        return lever_line(tag, self.name, st, *self.pairs(), reason=why, **evidence)


def events_of(
    census: Optional[Mapping],
    *,
    prefixes: Sequence[str] = EVENT_PREFIXES,
    keys: Sequence[str] = (),
    skip: Iterable[str] = (),
) -> Dict[str, Dict[str, int]]:
    """Extract the event counts (by default, fallbacks and errors) from a snapshot."""
    skip = set(skip)
    out: Dict[str, Dict[str, int]] = {}
    for lever, counts in (census or {}).items():
        if lever in skip or not isinstance(counts, Mapping):
            continue
        ev = {k: v for k, v in counts.items() if k in keys or any(k.startswith(p) for p in prefixes)}
        if ev:
            out[str(lever)] = dict(ev)
    return out


def events_delta(
    before: Optional[Mapping], after: Optional[Mapping], *, dead_key: Optional[str] = "dead", **events_kw
) -> Tuple[Dict[str, Dict[str, int]], List[str]]:
    """Return the increase in each event count and the names of any disabled optimizations."""
    b, a = events_of(before, **events_kw), events_of(after, **events_kw)
    delta: Dict[str, Dict[str, int]] = {}
    for lever, counts in a.items():
        d = {k: v - b.get(lever, {}).get(k, 0) for k, v in counts.items() if v - b.get(lever, {}).get(k, 0) > 0}
        if d:
            delta[lever] = d
    dead = sorted((after or {}).get(dead_key) or {}) if dead_key else []
    return delta, [str(x) for x in dead]


def events_totals(deltas: Iterable[Mapping]) -> Dict[str, Dict[str, int]]:
    """Sum per-optimization event counts across deltas."""
    out: Dict[str, Dict[str, int]] = {}
    for d in deltas:
        for lever, counts in (d or {}).items():
            t = out.setdefault(str(lever), {})
            for k, v in counts.items():
                t[k] = t.get(k, 0) + int(v)
    return out


def split_expected(
    events: Optional[Mapping], expected: Mapping[str, Iterable[str]]
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, int]]]:
    """Split events into `(expected, unexpected)` using each optimization's allowed keys."""
    exp: Dict[str, Dict[str, int]] = {}
    unexp: Dict[str, Dict[str, int]] = {}
    for lever, counts in (events or {}).items():
        allowed = set(expected.get(lever, ()))
        for k, v in counts.items():
            (exp if k in allowed else unexp).setdefault(str(lever), {})[k] = v
    return exp, unexp
