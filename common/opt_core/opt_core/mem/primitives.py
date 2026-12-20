"""Model-independent building blocks for memory optimizations."""

from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["MemLeverRefused", "row_blocks", "Ledger", "evidence_line", "env_int", "env_flag", "parse_levers"]


class MemLeverRefused(RuntimeError):
    """Raised when a memory optimization is unknown or its precondition fails."""

    def __init__(self, lever: str, reason: str):
        self.lever = str(lever)
        self.reason = str(reason)
        super().__init__(f"memory optimization {self.lever!r} cannot be applied: {self.reason}")


def row_blocks(n: int, rows: int) -> List[Tuple[int, int]]:
    """Split `range(n)` into `(start, end)` blocks of at most `rows` rows."""
    n, rows = int(n), int(rows)
    if rows < 1:
        raise ValueError(f"row_blocks: rows must be >= 1 (got {rows})")
    if n < 0:
        raise ValueError(f"row_blocks: n must be >= 0 (got {n})")
    return [(r0, min(r0 + rows, n)) for r0 in range(0, n, rows)]


class Ledger:
    """Thread-safe per-process counters for a memory optimization."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._c: Dict[str, object] = {}

    def count(self, key: str, n: int = 1) -> int:
        with self._lock:
            v = int(self._c.get(key, 0) or 0) + int(n)
            self._c[key] = v
            return v

    def peak(self, key: str, value) -> object:
        with self._lock:
            cur = self._c.get(key)
            if cur is None or value > cur:
                self._c[key] = value
            return self._c[key]

    def set(self, key: str, value) -> None:
        with self._lock:
            self._c[key] = value

    def get(self, key: str, default=None):
        with self._lock:
            return self._c.get(key, default)

    def facts(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._c)

    def clear(self) -> None:
        with self._lock:
            self._c.clear()


def evidence_line(tag: str, lever: str, state: str = "on", reason: Optional[str] = None, **facts) -> str:
    """Format a memory optimization's status line, with state `on`, `off` or `skipped`."""
    from ..report import kv, prefix

    if state not in ("on", "off", "skipped"):
        raise ValueError(f"evidence_line: state must be on|off|skipped (got {state!r})")
    if state == "skipped" and not reason:
        raise ValueError("evidence_line: state=skipped requires reason=")
    pairs = [("name", lever), ("state", state)] + ([("reason", reason)] if reason else []) + list(facts.items())
    return f"{prefix(tag)} LEVER {kv(*pairs)}"


def env_int(environ: Optional[Mapping[str, str]], name: str, default: int) -> int:
    """Read an integer environment variable, raising on non-integer values."""
    v = (environ or {}).get(name, "")
    if v is None or str(v).strip() == "":
        return int(default)
    try:
        return int(str(v).strip())
    except ValueError:
        raise ValueError(f"{name}={v!r}: an integer is required") from None


def env_flag(environ: Optional[Mapping[str, str]], name: str, default: bool = False) -> bool:
    if environ is None or name not in environ:
        return bool(default)
    v = str(environ.get(name, "")).strip().lower()
    if v in ("1", "true", "on", "yes"):
        return True
    if v in ("", "0", "false", "off", "no"):
        return False
    raise ValueError(f"{name}={environ.get(name)!r}: expected one of 1/true/on/yes/0/false/off/no")


def parse_levers(spec: Optional[str], known: Sequence[str], default: Iterable[str] = ()) -> Tuple[str, ...]:
    """Parse a comma- or plus-separated list of known optimization names."""
    s = (spec or "").strip()
    if s.lower() in ("", "0", "off", "none", "stock", "false"):
        return tuple()
    if s.lower() in ("1", "all", "on", "default", "true"):
        d = tuple(default) or tuple(known)
        return tuple(d)
    out: List[str] = []
    for tok in s.replace("+", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in known:
            raise MemLeverRefused(tok, f"unknown name, expected one of {','.join(known)}")
        if tok not in out:
            out.append(tok)
    return tuple(out)
