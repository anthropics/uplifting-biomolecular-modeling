"""Helpers to apply or disable torch.compile and report dynamo statistics.

Torch is imported lazily.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .. import report

__all__ = ["nodynamo", "install", "CompileRecord", "dynamo_counters", "cache_entries"]

STRATEGY = "F3.torch_compile"
IMPL = "torch_compile"


def _torch():
    t = sys.modules.get("torch")
    if t is None:
        import torch as t  # noqa: PLC0415
    return t


def nodynamo(fn: Callable, *, active: bool) -> Callable:
    """Return `fn` wrapped in `torch.compiler.disable` when `active`, else `fn` itself."""
    if not active:
        return fn
    torch = _torch()
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    if disable is None:  # Fallback for torch < 2.1.
        import torch._dynamo as _dynamo  # noqa: PLC0415

        disable = _dynamo.disable
    return disable(fn)


def dynamo_counters() -> Dict[str, int]:
    """Return dynamo's process-wide counters as a flat dict of ints."""
    zero = {
        "graphs": 0,
        "calls_captured": 0,
        "frames_ok": 0,
        "frames_total": 0,
        "frames_skipped": 0,
        "graph_breaks": 0,
        "graph_break_reasons": 0,
        "recompile_limit_hits": 0,
    }
    try:
        from torch._dynamo.utils import counters  # noqa: PLC0415
    except ImportError:
        return zero
    stats, frames, gb = counters.get("stats", {}), counters.get("frames", {}), counters.get("graph_break", {})
    limit_hits = 0
    for cat, tally in list(counters.items()):
        cat_l = str(cat).lower()
        for key, v in list(tally.items()):
            text = cat_l + " " + str(key).lower()
            if ("recompile" in text and "limit" in text) or "cache_size_limit" in text or "recompile_limit" in text:
                limit_hits += int(v)
    ok, total = int(frames.get("ok", 0)), int(frames.get("total", 0))
    return {
        "graphs": int(stats.get("unique_graphs", 0)),
        "calls_captured": int(stats.get("calls_captured", 0)),
        "frames_ok": ok,
        "frames_total": total,
        "frames_skipped": max(0, total - ok),
        "graph_breaks": int(sum(int(v) for v in gb.values())),
        "graph_break_reasons": len(gb),
        "recompile_limit_hits": int(limit_hits),
    }


def _code_of(obj):
    """Return the code object that holds dynamo's cache entries for `obj`."""
    fn = getattr(obj, "_torchdynamo_orig_callable", obj)
    fwd = getattr(fn, "forward", None)
    if fwd is not None and not hasattr(fn, "__code__"):
        fn = fwd
    fn = getattr(fn, "__func__", fn)
    return getattr(fn, "__code__", None)


def cache_entries(code) -> Optional[int]:
    """Return the dynamo cache entry count for `code`, or None if unavailable."""
    if code is None:
        return None
    try:
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return len(_debug_get_cache_entry_list(code))
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return None


def _inductor_cache_word() -> str:
    d = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not d:
        return "unset"
    try:
        warm = os.path.isdir(d) and any(True for _ in os.scandir(d))
    except OSError:
        warm = False
    return ("warm:" if warm else "cold:") + d


def dynamic_word(dynamic: Optional[bool]) -> str:
    return "auto" if dynamic is None else ("1" if dynamic else "0")


class CompileRecord:
    """Wrap targets in torch.compile and report dynamo statistics."""

    def __init__(
        self,
        name: str,
        *,
        dynamic: Optional[bool] = False,
        mode: Optional[str] = None,
        fullgraph: bool = False,
        backend: str = "inductor",
        cache_size_limit: int = 64,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.name = str(name)
        self.dynamic = None if dynamic is None else bool(dynamic)
        self.mode, self.fullgraph, self.backend = mode, bool(fullgraph), str(backend)
        self.cache_size_limit = int(cache_size_limit)
        self._log = log
        self._lock = threading.RLock()
        self.stats_ = {
            "installs": 0,
            "wrapped": 0,
            "already": 0,
            "missing": 0,
            "declared": 0,
            "compile_s": 0.0,
            "timed_calls": 0,
        }
        self.wrapped_names: List[str] = []
        self.missing_names: List[str] = []
        self.cache_size_limit_applied: Optional[int] = None
        self._codes: List[Tuple[str, Any]] = []
        self._base = None  # Dynamo counters at first install, used as the baseline for stats.

    def _say(self, line: str) -> None:
        if self._log is not None:
            self._log(f"[compile:{self.name}] {line}")

    @staticmethod
    def _is_compiled(obj) -> bool:
        mod = type(obj).__module__ or ""
        if type(obj).__name__ == "OptimizedModule" or mod.startswith("torch._dynamo"):
            return True
        return bool(getattr(obj, "_torchdynamo_orig_callable", None)) or bool(getattr(obj, "_opt_core_compiled", False))

    def install(self, targets: Sequence[Tuple[Any, str]]) -> int:
        """Wrap `(owner, attr)` targets in torch.compile and return how many this call wrapped.

        Targets are deduplicated by owner class name and attribute, so a second owner of the same
        class is not compiled.
        """
        torch = _torch()
        import torch._dynamo as _dynamo  # noqa: PLC0415

        with self._lock:
            if self._base is None:
                self._base = dynamo_counters()
            applied = None
            # Raise the recompile limit, beyond which dynamo falls back to eager.
            for knob in ("recompile_limit", "cache_size_limit"):
                cur = getattr(_dynamo.config, knob, None)
                if isinstance(cur, int):
                    setattr(_dynamo.config, knob, max(cur, self.cache_size_limit))
                    applied = (
                        int(getattr(_dynamo.config, knob))
                        if applied is None
                        else min(applied, int(getattr(_dynamo.config, knob)))
                    )
            # Raise the accumulated recompile limit as well.
            for knob in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
                cur = getattr(_dynamo.config, knob, None)
                if isinstance(cur, int):
                    setattr(_dynamo.config, knob, max(cur, 4 * self.cache_size_limit))
            self.cache_size_limit_applied = applied if applied is not None else self.cache_size_limit
            n = 0
            self.stats_["installs"] += 1
            for owner, attr in targets:
                self.stats_["declared"] += 1
                label = f"{type(owner).__name__}.{attr}"
                sub = getattr(owner, attr, None)
                if sub is None:
                    self.stats_["missing"] += 1
                    self.missing_names.append(label)
                    continue
                if self._is_compiled(sub) or label in self.wrapped_names:
                    self.stats_["already"] += 1
                    continue
                kw = dict(dynamic=self.dynamic, fullgraph=self.fullgraph, backend=self.backend)
                if self.mode is not None:
                    kw["mode"] = self.mode
                compiled = torch.compile(sub, **kw)
                try:
                    setattr(compiled, "_opt_core_compiled", True)
                except (AttributeError, TypeError):
                    pass
                self._codes.append((label, _code_of(sub)))
                setattr(owner, attr, compiled)
                self.wrapped_names.append(label)
                self.stats_["wrapped"] += 1
                n += 1
            self._say(
                f"torch.compile(dynamic={self.dynamic}, mode={self.mode}, backend={self.backend}) on {n} target(s) "
                f"{self.wrapped_names[-n:] if n else []}; cache_size_limit={self.cache_size_limit_applied}"
            )
            return n

    @contextmanager
    def timed(self):
        """Add the wall time of the enclosed block to `compile_s`."""
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            with self._lock:
                self.stats_["compile_s"] += time.perf_counter() - t0
                self.stats_["timed_calls"] += 1

    def census(self) -> Dict[str, Any]:
        """Return this record's stats plus dynamo counters since its first install."""
        now = dynamo_counters()
        base = self._base or {k: 0 for k in now}
        delta = {k: int(now[k]) - int(base.get(k, 0)) for k in now}
        with self._lock:
            d = dict(self.stats_)
            limit = (
                self.cache_size_limit_applied if self.cache_size_limit_applied is not None else self.cache_size_limit
            )
            entries = {label: cache_entries(code) for label, code in self._codes}
            known = [n for n in entries.values() if n is not None]
            d.update(
                name=self.name,
                dynamic=dynamic_word(self.dynamic),
                mode=self.mode or "default",
                backend=self.backend,
                fullgraph=int(self.fullgraph),
                cache_size_limit=limit,
                wrapped_names=list(self.wrapped_names),
                missing_names=list(self.missing_names),
                inductor_cache=_inductor_cache_word(),
                cache_entries=entries,
                cache_entries_max=(max(known) if known else None),
                at_limit=[label for label, n in entries.items() if n is not None and n >= int(limit)],
                **delta,
            )
            d["compile_s"] = round(float(d["compile_s"]), 3)
            return d

    def state(self) -> str:
        return "on" if self.stats_["wrapped"] else "skipped"

    def fields(self) -> List[Tuple[str, Any]]:
        c = self.census()
        return [
            ("compiled", c["wrapped"]),
            ("declared", c["declared"]),
            ("already", c["already"]),
            ("missing", c["missing"]),
            ("dynamic", c["dynamic"]),
            ("mode", c["mode"]),
            ("backend", c["backend"]),
            ("cache_size_limit", c["cache_size_limit"]),
            ("compile_s", c["compile_s"]),
            ("graphs", c["graphs"]),
            ("frames", f"{c['frames_ok']}/{c['frames_total']}"),
            ("frames_skipped", c["frames_skipped"]),
            ("graph_breaks", c["graph_breaks"]),
            ("recompile_limit_hits", c["recompile_limit_hits"]),
            (
                "cache_entries_max",
                "na" if c["cache_entries_max"] is None else f"{c['cache_entries_max']}/{c['cache_size_limit']}",
            ),
            ("inductor_cache", c["inductor_cache"].split(":")[0]),
        ] + ([("at_limit", ",".join(c["at_limit"]))] if c["at_limit"] else [])

    def words(self) -> List[str]:
        c = self.census()
        return [report.word("cache", "at_limit", *c["at_limit"])] if c["at_limit"] else []

    def line(self, tag: str, name: Optional[str] = None, strategy: Optional[str] = STRATEGY) -> str:
        st = self.state()
        reason = None if st == "on" else "nothing_wrapped"
        return report.lever_line(
            tag, name or self.name, st, *self.fields(), reason=reason, impl=IMPL, origin="core", strategy=strategy
        )

    def gate(
        self,
        *,
        expect_wrapped: Optional[int] = None,
        max_graph_breaks: Optional[int] = None,
        max_recompile_limit_hits: int = 0,
        max_frames_skipped: Optional[int] = 0,
        require_frames: bool = False,
    ) -> List[str]:
        """Return failure messages, or an empty list if compilation ran as expected."""
        c, out = self.census(), []
        want = c["declared"] if expect_wrapped is None else int(expect_wrapped)
        if c["wrapped"] + c["already"] < want:
            out.append(
                f"{self.name}: wrapped {c['wrapped']} (+{c['already']} already) of {want} declared targets (missing: "
                f"{','.join(c['missing_names']) or 'none'})"
            )
        elif c["missing"]:
            out.append(f"{self.name}: missing targets {','.join(c['missing_names'])}")
        if c["recompile_limit_hits"] > int(max_recompile_limit_hits):
            out.append(
                f"{self.name}: recompile_limit_hits={c['recompile_limit_hits']} (dynamo fell back to eager past "
                f"cache_size_limit={c['cache_size_limit']})"
            )
        if max_frames_skipped is not None and c["frames_skipped"] > int(max_frames_skipped):
            out.append(
                f"{self.name}: frames_skipped={c['frames_skipped']} exceeds the allowed {int(max_frames_skipped)} "
                "(dynamo could not compile these frames, so they ran in eager mode)"
            )
        if max_graph_breaks is not None and c["graph_breaks"] > int(max_graph_breaks):
            out.append(f"{self.name}: graph_breaks={c['graph_breaks']} exceeds the allowed {int(max_graph_breaks)}")
        if require_frames and c["wrapped"] and not c["frames_ok"]:
            out.append(
                f"{self.name}: torch.compile was applied to {c['wrapped']} target(s), but dynamo compiled no frames"
            )
        return out

    def partial(self) -> Optional[str]:
        problems = self.gate()
        return "; ".join(problems) if problems else None


def install(targets: Sequence[Tuple[Any, str]], name: str = STRATEGY, **kw) -> CompileRecord:
    rec = CompileRecord(name, **kw)
    rec.install(targets)
    return rec
