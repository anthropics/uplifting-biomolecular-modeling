"""Avoid redundant computation in sampling and recycling loops.

`ConstMemo` tracks its source tensors by identity and version counter. It cannot detect writes that
bypass the counter, such as CUDA graph replays, so never use a graph's static buffer as a source.
The cache is not used during graph capture or warm-up.
"""

from __future__ import annotations

import sys
import threading
import weakref
from collections import OrderedDict
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .. import report

_CAPTURING = threading.local()


def set_capturing(flag: bool) -> None:
    """Mark this thread as entering or leaving a CUDA graph capture or warm-up."""
    _CAPTURING.depth = max(0, getattr(_CAPTURING, "depth", 0) + (1 if flag else -1))


def capturing() -> bool:
    """Return True while this thread is capturing or warming up a CUDA graph."""
    if getattr(_CAPTURING, "depth", 0) > 0:
        return True
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


class MemoStale(RuntimeError):
    """Raised when a cached value differs from a fresh recomputation."""


def _is_tensor(x) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


class ConstMemo:
    """Cache the value of one hoisted computation, keyed by its source tensors.

    `compute` must depend only on the sources and `extra`, or hits return stale values.
    """

    def __init__(
        self,
        name: str,
        *,
        max_entries: int = 64,
        verify_every: int = 0,
        strict: bool = True,
        log: Optional[Callable[[str], None]] = None,
        verbose: bool = False,
    ):
        self.name = str(name)
        self.max_entries = max(1, int(max_entries))
        self.verify_every = max(0, int(verify_every))
        self.strict = bool(strict)
        self._log = log
        self.verbose = bool(verbose)
        self._lock = threading.RLock()
        self._table: "OrderedDict[Any, tuple]" = OrderedDict()  # key -> (weakrefs, versions, value, nbytes)
        self._values: dict = {}  # name -> (explicit key, value, nbytes)
        self._rollout_key = None
        self._disabled: Optional[str] = None
        self.stats_ = {
            "hits": 0,
            "misses": 0,
            "bypassed": 0,
            "stale": 0,
            "verified": 0,
            "evictions": 0,
            "items": 0,
            "rollouts": 0,
            "refused_inference": 0,
            "disabled_calls": 0,
        }

    def _say(self, line: str) -> None:
        text = f"[opt_core.hoist:{self.name}] {line}"
        if self._log is not None:
            self._log(text)
        else:
            print(text, file=sys.stderr, flush=True)

    @staticmethod
    def _sources(sources) -> Tuple:
        if _is_tensor(sources):
            return (sources,)
        return tuple(sources)

    @staticmethod
    def _key(srcs: Sequence, extra) -> tuple:
        return (tuple((id(t), tuple(t.shape), str(t.dtype), str(t.device)) for t in srcs), extra)

    @staticmethod
    def _nbytes(value) -> int:
        if _is_tensor(value):
            return int(value.numel() * value.element_size())
        if isinstance(value, (list, tuple)):
            return sum(ConstMemo._nbytes(v) for v in value)
        if isinstance(value, dict):
            return sum(ConstMemo._nbytes(v) for v in value.values())
        return 0

    def disable(self, reason: str) -> None:
        with self._lock:
            if self._disabled is None:
                self._disabled = str(reason)
                self._say(f"DISABLED: {reason}. Later calls compute the value without the cache.")
                self._table.clear()
                self._values.clear()

    def new_item(self) -> None:
        """Clear all cached values before a new item."""
        with self._lock:
            self.stats_["items"] += 1
            self._table.clear()
            self._values.clear()
            self._rollout_key = None

    reset = new_item

    def rollout(self, key):
        """Return a context manager that clears entries when the roll-out key changes."""
        memo = self

        class _Scope:
            def __enter__(self_inner):
                with memo._lock:
                    if memo._rollout_key is None or memo._rollout_key != key:
                        memo._table.clear()
                        memo._values.clear()
                        memo.stats_["rollouts"] += 1
                    memo._rollout_key = key
                return memo

            def __exit__(self_inner, *exc):
                return False

        return _Scope()

    def value(self, name: str, key, compute: Callable[[], Any]):
        """Return the value cached under `name`, recomputing it when `key` changes."""
        with self._lock:
            if self._disabled is not None:
                self.stats_["disabled_calls"] += 1
                return compute()
            if capturing():
                self.stats_["bypassed"] += 1
                return compute()
            hit = self._values.get(name)
            if hit is not None and hit[0] == key:
                self.stats_["hits"] += 1
                if self.verify_every and self.stats_["hits"] % self.verify_every == 0:
                    self._verify((name, key), hit[1], compute)
                return hit[1]
            v = compute()
            self.stats_["misses"] += 1
            self._values[name] = (key, v, self._nbytes(v))
            return v

    def get(self, sources, compute: Callable[[], Any], extra=None):
        """Return the cached value for `(sources, extra)`, computing it on a miss."""
        with self._lock:
            if self._disabled is not None:
                self.stats_["disabled_calls"] += 1
                return compute()
            if capturing():
                self.stats_["bypassed"] += 1
                return compute()
            srcs = self._sources(sources)
            if not srcs or not all(_is_tensor(t) for t in srcs):
                raise TypeError(f"{self.name}: sources must be one or more tensors (the objects the value depends on)")
            if any(getattr(t, "is_inference", lambda: False)() for t in srcs):
                # Inference tensors have no version counter, so mutations would go unseen.
                self.stats_["refused_inference"] += 1
                if self.stats_["refused_inference"] == 1:
                    self._say(
                        "source is an inference-mode tensor (no version counter), so the value is not cached. Use "
                        "value(name, key, ...) with an explicit key instead."
                    )
                return compute()
            key = self._key(srcs, extra)
            versions = tuple(int(t._version) for t in srcs)
            hit = self._table.get(key)
            if hit is not None:
                refs, vers, value, _ = hit
                alive = all(r() is t for r, t in zip(refs, srcs))
                if alive and vers == versions:
                    self._table.move_to_end(key)
                    self.stats_["hits"] += 1
                    if self.verify_every and self.stats_["hits"] % self.verify_every == 0:
                        self._verify(key, value, compute)
                    return value
                del self._table[key]  # Source was replaced by a new tensor or mutated in place.
                if self.verbose:
                    self._say(f"miss (source {'mutated in place' if alive else 'replaced'}) key={str(key)[:120]}")
            value = compute()
            self.stats_["misses"] += 1
            refs = tuple(weakref.ref(t) for t in srcs)
            self._table[key] = (refs, versions, value, self._nbytes(value))
            while len(self._table) > self.max_entries:
                self._table.popitem(last=False)
                self.stats_["evictions"] += 1
            return value

    def _verify(self, key, value, compute) -> None:
        from .graphs import bitwise_equal, max_abs_diff  # noqa: PLC0415

        fresh = compute()
        self.stats_["verified"] += 1
        if bitwise_equal(value, fresh):
            return
        self.stats_["stale"] += 1
        msg = (
            f"cached value differs from a fresh computation (max_abs_diff={max_abs_diff(value, fresh)}, "
            f"key={str(key)[:120]}): compute() reads state that is not part of the key"
        )
        if self.strict:
            raise MemoStale(f"{self.name}: {msg}")
        self.disable("stale: " + msg)

    def stats(self) -> dict:
        with self._lock:
            d = dict(self.stats_)
            d.update(
                name=self.name,
                entries=len(self._table) + len(self._values),
                bytes=sum(e[3] for e in self._table.values()) + sum(e[2] for e in self._values.values()),
                disabled=self._disabled,
                state=self.state(),
            )
            return d

    def state(self) -> str:
        if self._disabled is not None:
            return "disabled:" + self._disabled.replace(" ", "_")[:80]
        if self.stats_["hits"]:
            return "active"
        if self.stats_["misses"] or self.stats_["bypassed"]:
            return "computed"
        return "idle"

    def evidence_fields(self) -> List[Tuple[str, Any]]:
        s = self.stats_
        return [
            ("lever", self.name),
            ("state", self.state()),
            ("hits", s["hits"]),
            ("misses", s["misses"]),
            ("bypassed", s["bypassed"]),
            ("stale", s["stale"]),
            ("verified", s["verified"]),
            ("refused_inference", s["refused_inference"]),
            ("entries", len(self._table) + len(self._values)),
            ("items", s["items"]),
            ("rollouts", s["rollouts"]),
            ("mib", int((sum(e[3] for e in self._table.values()) + sum(e[2] for e in self._values.values())) / 2**20)),
            ("strict", int(self.strict)),
        ]

    def evidence_line(self, tag: str, name: Optional[str] = None) -> str:
        """Format the counters as a log line."""
        fields = self.evidence_fields()
        detail = [(k, v) for k, v in fields if k not in ("lever", "state")]
        if self._disabled is not None:
            head = [
                ("name", name or self.name),
                ("state", "skipped"),
                ("reason", self._disabled),
                ("impl", "const_memo"),
                ("origin", "core"),
                ("memo", "disabled"),
            ]
        else:
            head = [
                ("name", name or self.name),
                ("state", "on"),
                ("impl", "const_memo"),
                ("origin", "core"),
                ("memo", self.state()),
            ]
        return f"{report.prefix(tag)} LEVER {report.kv(*(head + detail))}"

    def partial(self) -> Optional[str]:
        if self._disabled is not None:
            return f"disabled: {self._disabled}"
        if self.stats_["stale"]:
            return f"stale={self.stats_['stale']}"
        return None


class RowsNotUniform(RuntimeError):
    """Raised when `strict_uniform` is set and the rows are not identical."""


class DedupMismatch(RuntimeError):
    """Raised when a deduplicated result differs from evaluating every row."""


class RowDedup:
    """Evaluate a row-independent function once when all input rows are identical.

    The result is an expanded view unless `materialize` is set. It may not match full evaluation
    bitwise, since rounding can depend on the number of rows.
    """

    IMPL = "row_dedup"
    CLASSES = ("exact", "tolerance")

    def __init__(
        self,
        name: str,
        *,
        klass: str = "exact",
        verify_every: int = 0,
        strict: bool = True,
        strict_uniform: bool = False,
        materialize: bool = False,
        log: Optional[Callable[[str], None]] = None,
        verbose: bool = False,
    ):
        self.name = str(name)
        if klass not in self.CLASSES:
            raise ValueError(f"klass must be one of {self.CLASSES}")
        self.klass = klass
        self.verify_every = max(0, int(verify_every))
        if self.klass == "tolerance" and self.verify_every:
            raise ValueError(
                f"{name}: verify_every applies only to sites declared 'exact'. Set "
                "verify_every=0 for a 'tolerance' site."
            )
        self.strict = bool(strict)
        self.strict_uniform = bool(strict_uniform)
        self.materialize = bool(materialize)
        self._log = log
        self.verbose = bool(verbose)
        self._lock = threading.RLock()
        self._disabled: Optional[str] = None
        self.stats_ = {
            "calls": 0,
            "served": 0,
            "trusted": 0,
            "single": 0,
            "fallback": 0,
            "verified": 0,
            "mismatched": 0,
            "bypassed": 0,
            "disabled_calls": 0,
            "rows_saved": 0,
            "items": 0,
        }
        self.fallback_by: dict = {}

    def _say(self, line: str) -> None:
        if self._log is not None:
            self._log(f"[row_dedup:{self.name}] {line}")
        elif self.verbose:
            sys.stderr.write(f"[row_dedup:{self.name}] {line}\n")

    @staticmethod
    def _inputs(x) -> Tuple[tuple, bool]:
        many = isinstance(x, (tuple, list))
        xs = tuple(x) if many else (x,)
        if not xs or not all(_is_tensor(t) for t in xs):
            raise TypeError("RowDedup.apply: x must be a tensor or a non-empty tuple/list of tensors")
        return xs, many

    @staticmethod
    def _axis(t, dim: int) -> int:
        nd = int(t.dim())
        d = int(dim) + nd if int(dim) < 0 else int(dim)
        if not 0 <= d < nd:
            raise ValueError(f"RowDedup.apply: dim {dim} out of range for a tensor of rank {nd}")
        return d

    @staticmethod
    def _uniform(t, d: int) -> bool:
        """Return whether every row along `d` exactly equals row 0.

        Rows containing NaN never compare equal.
        """
        n = int(t.shape[d])
        if n <= 1:
            return True
        first = t.narrow(d, 0, 1)
        return bool((t == first).all().item())

    def _expand(self, y, n: int, out_dim: int):
        if _is_tensor(y):
            d = self._axis(y, out_dim)
            if int(y.shape[d]) != 1:
                raise DedupMismatch(
                    f"{self.name}: fn's output has {int(y.shape[d])} rows at out_dim={out_dim} for a 1-row input "
                    "(expected 1): fn is not row-independent along dim"
                )
            shape = list(y.shape)
            shape[d] = int(n)
            v = y.expand(*shape)
            return v.contiguous() if self.materialize else v
        if isinstance(y, tuple):
            return tuple(self._expand(v, n, out_dim) for v in y)
        if isinstance(y, list):
            return [self._expand(v, n, out_dim) for v in y]
        if isinstance(y, dict):
            return {k: self._expand(v, n, out_dim) for k, v in y.items()}
        return y

    def disable(self, reason: str) -> None:
        with self._lock:
            if self._disabled is None:
                self._disabled = str(reason)
                self._say(f"DISABLED: {reason}. Later calls compute every row.")

    def new_item(self) -> None:
        """Count a new item.

        There is no cache to clear.
        """
        with self._lock:
            self.stats_["items"] += 1

    reset = new_item

    def apply(self, fn: Callable[[Any], Any], x, dim: int, *, trusted: bool = False, out_dim: Optional[int] = None):
        """Return `fn(x)`, evaluating `fn` on row 0 alone when all rows along `dim` match."""
        xs, many = self._inputs(x)
        axes = [self._axis(t, dim) for t in xs]
        n = int(xs[0].shape[axes[0]])
        if any(int(t.shape[a]) != n for t, a in zip(xs, axes)):
            raise ValueError(
                f"RowDedup.apply: every input must have {n} rows along dim={dim} (got "
                f"{[int(t.shape[a]) for t, a in zip(xs, axes)]})"
            )
        with self._lock:
            self.stats_["calls"] += 1
            if self._disabled is not None:
                self.stats_["disabled_calls"] += 1
                return fn(x)
            if n == 1:
                self.stats_["single"] += 1
                return fn(x)
            if trusted:  # Trusted calls skip the uniformity check, so they also work during capture.
                self.stats_["trusted"] += 1
            elif capturing():  # The uniformity check syncs with the host, which capture forbids.
                self.stats_["bypassed"] += 1
                return fn(x)
            elif not all(self._uniform(t, a) for t, a in zip(xs, axes)):
                if self.strict_uniform:
                    raise RowsNotUniform(
                        f"{self.name}: the {n} rows along dim={dim} are not identical (strict_uniform)"
                    )
                self.stats_["fallback"] += 1
                self.fallback_by["nonuniform"] = self.fallback_by.get("nonuniform", 0) + 1
                if self.fallback_by["nonuniform"] == 1:
                    self._say(f"rows not uniform along dim={dim} (n={n}), falling back to computing every row")
                return fn(x)
            narrowed = tuple(t.narrow(a, 0, 1) for t, a in zip(xs, axes))
            y1 = fn(narrowed if many else narrowed[0])
            y = self._expand(y1, n, dim if out_dim is None else out_dim)
            self.stats_["served"] += 1
            self.stats_["rows_saved"] += n - 1
            # Verification syncs with the host, so skip it during capture.
            if self.verify_every and self.stats_["served"] % self.verify_every == 0 and not capturing():
                return self._verify(fn, x, y, n, dim)
            return y

    def _verify(self, fn, x, y, n: int, dim: int):
        from .graphs import bitwise_equal, max_abs_diff  # noqa: PLC0415

        full = fn(x)
        self.stats_["verified"] += 1
        if bitwise_equal(full, y):
            return y
        self.stats_["mismatched"] += 1
        msg = (
            f"mismatch: the 1-row result expanded to {n} rows differs from the {n}-row result "
            f"(max_abs_diff={max_abs_diff(full, y)}, dim={dim}). fn is not row-independent, or its kernels are not "
            "row-invariant at this shape"
        )
        if self.strict:
            raise DedupMismatch(f"{self.name}: {msg}")
        self.disable(msg)
        return full

    def stats(self) -> dict:
        with self._lock:
            d = dict(self.stats_)
            d.update(
                name=self.name,
                klass=self.klass,
                fallback_by=dict(self.fallback_by),
                disabled=self._disabled,
                state=self.state(),
            )
            return d

    def state(self) -> str:
        if self._disabled is not None:
            return "disabled:" + self._disabled.replace(" ", "_")[:80]
        if self.stats_["served"]:
            return "active"
        if self.stats_["fallback"]:
            return "fallback"
        return "idle"

    def evidence_fields(self) -> List[Tuple[str, Any]]:
        s = self.stats_
        fb = ",".join(f"{k}:{v}" for k, v in sorted(self.fallback_by.items())) or "none"
        return [
            ("lever", self.name),
            ("state", self.state()),
            ("class", self.klass),
            ("served", s["served"]),
            ("trusted", s["trusted"]),
            ("single", s["single"]),
            ("fallback", s["fallback"]),
            ("fallback_by", fb),
            ("verified", s["verified"]),
            ("mismatched", s["mismatched"]),
            ("bypassed", s["bypassed"]),
            ("disabled_calls", s["disabled_calls"]),
            ("rows_saved", s["rows_saved"]),
            ("verify_every", self.verify_every),
            ("strict", int(self.strict)),
        ]

    def evidence_line(self, tag: str, name: Optional[str] = None, strategy: Optional[str] = "F7.row_dedup") -> str:
        """Format the counters as a log line."""
        detail = [(k, v) for k, v in self.evidence_fields() if k not in ("lever", "state")]
        if self._disabled is not None:
            return report.lever_line(
                tag,
                name or self.name,
                "skipped",
                ("dedup", "disabled"),
                *detail,
                reason=self._disabled.replace(" ", "_")[:120],
                impl=self.IMPL,
                origin="core",
                strategy=strategy,
            )
        return report.lever_line(
            tag,
            name or self.name,
            "on",
            ("dedup", self.state()),
            *detail,
            impl=self.IMPL,
            origin="core",
            strategy=strategy,
        )

    def gate(
        self, *, expect_fallback: Sequence[str] = (), max_fallback: Optional[int] = 0, require_served: bool = False
    ) -> List[str]:
        """Return a message for each failed check, or an empty list if all pass."""
        s, out = self.stats_, []
        for reason, k in sorted(self.fallback_by.items()):
            if reason not in tuple(expect_fallback):
                out.append(f"{self.name}: undeclared fallback {reason}={k}")
            elif max_fallback is not None and k > int(max_fallback):
                out.append(f"{self.name}: fallback {reason}={k} above the expected {int(max_fallback)}")
        if s["mismatched"]:
            out.append(
                f"{self.name}: mismatched={s['mismatched']} (deduplicated value differs from the full-row result)"
            )
        if self._disabled is not None:
            out.append(f"{self.name}: disabled: {self._disabled}")
        if require_served and not s["served"]:
            out.append(
                f"{self.name}: requested but never used (calls={s['calls']} single={s['single']} "
                f"bypassed={s['bypassed']} fallback={s['fallback']})"
            )
        return out

    def partial(self) -> Optional[str]:
        problems = self.gate(expect_fallback=("nonuniform",), max_fallback=None)
        return "; ".join(problems) if problems else None
