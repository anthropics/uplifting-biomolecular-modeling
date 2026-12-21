"""Format the kit's stderr status lines and exit summary, and decide exit codes."""

from __future__ import annotations

import os
import sys
import warnings
from typing import Dict, List, Optional

from opt_core import report as core_report
from opt_core.report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

from ._autoload import TAG
from . import _emit
from ._emit import fresh
from .census import GRAPH_MODULE

PREFIX = core_report.prefix(TAG)
EXIT_KERNELS = 5  # Exit code when a kernel check stops the run.
HOIST_MODULE = "rfd3.model.hoist"
FZT_MODULE = "rfd3.model.layers.layer_utils"
INIT_CHUNK_MODULE = "rfd3.model.layers.layer_utils"
ENV_ALLOW_PARTIAL = "RFDIFFUSION3_OPT_ALLOW_PARTIAL"
_MODULES: Dict[str, object] = {"hoist": None, "graph": None, "fzt": None, "init_chunk": None}


def not_active_line(reason: str) -> str:
    return core_report.not_active_line(TAG, reason)


def allow_partial_env(environ=None) -> bool:
    """Return True if RFDIFFUSION3_OPT_ALLOW_PARTIAL enables `--allow-partial`."""
    return core_report.allow_partial(False, ENV_ALLOW_PARTIAL, environ)


def partial_line(reason: Optional[str]) -> str:
    return f"{PREFIX} WARNING: some optimizations were not applied ({reason or 'reason unknown'})."


def verdict(rc: int, rep: Optional[dict], allow_partial: bool) -> dict:
    """Decide the exit code and status of a completed `design` run."""
    rep = rep or {}
    partial = list(rep.get("levers_fallback") or []) if rep.get("partial") else []
    reason = rep.get("partial_reason")
    if rc == EXIT_NOT_ACTIVE:
        status, code = "not_active", EXIT_NOT_ACTIVE
    elif rc != EXIT_OK:
        status, code = "failed", rc
    elif partial:
        status, code = "partial", EXIT_OK
    else:
        status, code = "ok", EXIT_OK
    return {
        "exit_code": code,
        "partial": partial,
        "partial_reason": reason,
        "allow_partial": bool(allow_partial),
        "status": status,
    }


def note_module(module, which: str = "hoist") -> None:
    """Register a kit module so its counters can be reported at exit."""
    _MODULES[which] = module


BLANKET_IGNORE = ("ignore", None, Warning, None, 0)  # Filter entry added by warnings.filterwarnings("ignore").


def reopen_warnings() -> int:
    """Remove upstream's blanket ignore filter so warnings reach stderr again.

    Return the number of filters removed.
    """
    kept = [tuple(f) for f in warnings.filters if tuple(f) != BLANKET_IGNORE]
    removed = len(warnings.filters) - len(kept)
    if removed:
        warnings.resetwarnings()
        # Reinserting in reverse keeps the original order.
        for action, message, category, module, lineno in reversed(kept):
            warnings.filterwarnings(
                action,
                message=getattr(message, "pattern", message) or "",
                category=category or Warning,
                module=getattr(module, "pattern", module) or "",
                lineno=lineno or 0,
            )
    return removed


def filter_str(f) -> str:
    action, message, category, module, lineno = f
    return (
        f"{action}:{getattr(category, '__name__', category) or '*'}:"
        f"{getattr(message, 'pattern', message) or '*'}:{getattr(module, 'pattern', module) or '*'}"
        + (f":{lineno}" if lineno else "")
    )


def warnings_line(pid: int | None = None) -> str:
    pid = os.getpid() if pid is None else pid
    fs = list(warnings.filters)
    return (
        f"{PREFIX} WARNINGS pid={pid} filters={len(fs)} blanket_ignore={sum(tuple(f) == BLANKET_IGNORE for f in fs)} ["
        + " ".join(filter_str(f) for f in fs)
        + "]"
    )


def _gpu_str(gpu) -> str:
    if isinstance(gpu, dict):
        sm = gpu.get("sm")
        return f"{gpu.get('name')}" + (f"(sm{sm})" if sm else "")
    return str(gpu) if gpu else "none"


def activation_line(rep: dict) -> str:
    mode = rep.get("mode")
    if "env" not in rep:
        return not_active_line(rep.get("reason", "unknown reason"))
    if rep.get("dry_run"):
        head = "DRY-RUN"
    elif rep.get("active"):
        head = "ACTIVE"
    elif mode == "off":
        head = "NOT ACTIVE"
    else:
        return not_active_line(rep.get("reason", "unknown reason"))
    interp = rep.get("interpreter") or {}
    fields = [
        f"mode={mode}",
        f"env={rep.get('env_line', 'none')}",
        f"interpreter={interp.get('label', 'unknown')}({interp.get('detail', '?')})",
        f"foundry={rep.get('foundry_version')}",
        f"gpu={_gpu_str(rep.get('gpu'))}",
        f"kit={rep.get('kit_version')}",
        f"applied={rep.get('applied', 'n/a')}",
    ]
    if rep.get("attn_pin"):
        fields.append("attn_pin=1")
    if rep.get("alloc_conf"):
        fields.append(f"alloc_conf={rep['alloc_conf']}")
    if isinstance(rep.get("det"), dict):
        fields.append(f"det={rep['det'].get('level', 0)}")
    if rep.get("trigger"):
        fields.append(f"trigger={rep['trigger']}")
    if mode == "off":
        fields.append("(original code, no optimizations)")
        if rep.get("env_present"):
            fields.append(
                f"env_present={','.join(rep['env_present'])} (--mode off ignores the kit's variables, "
                "but not RFdiffusion3's own)"
            )
    if rep.get("dry_run") and rep.get("findings"):
        fields.append(f"would_refuse={' | '.join(rep['findings'])!r}")
    return f"{PREFIX} {head} " + " ".join(fields)


def pins_line(note: str) -> str:
    return f"{PREFIX} PINS {note}"


def applied_line(module) -> str:
    try:
        d = module.describe()
    except Exception as e:  # noqa: BLE001
        return f"{PREFIX} APPLIED {HOIST_MODULE} (describe failed: {e!r}) RFD3_HOIST={getattr(module, 'HOIST', None)}"
    return (
        f"{PREFIX} APPLIED {HOIST_MODULE} RFD3_HOIST={d.get('RFD3_HOIST')} parts={d.get('parts')} "
        f"RFD3_COMPILE={d.get('RFD3_COMPILE')} RFD3_TOKEN_SDPA={d.get('RFD3_TOKEN_SDPA')}"
    )


def graph_stats() -> dict | None:
    """Return the CUDA graph sampler's counters, or None if it was never imported."""
    mod = sys.modules.get(GRAPH_MODULE) or _MODULES["graph"]
    v = getattr(mod, "GRAPH_STATS", None) if mod is not None else None
    return dict(v, fallbacks=v.get("fallbacks", 0) + v.get("unsupported", 0)) if isinstance(v, dict) else None


def graph_lever_line(stats: dict | None) -> str:
    """Format the CUDA graph sampler's status line from its counters."""
    from .modes import KIT_GRAPH_SWITCH

    s = stats or {}
    n = {k: int(s.get(k) or 0) for k in ("installs", "captures", "hits", "fallbacks", "declined")}
    if stats is None:
        state, reason = "skipped", "not_imported"
    elif not n["installs"]:
        state, reason = "skipped", "not_installed"
    elif s.get("unsupported"):
        state, reason = "skipped", f"unsupported:{s['unsupported']}"
    elif n["fallbacks"] > 0:
        state, reason = "skipped", f"capture_failed:{n['fallbacks']}"
    elif n["declined"] > 0:
        state, reason = "skipped", "not_driven:" + str(s.get("declined_by") or "unknown").replace(" ", "")
    elif n["captures"] + n["hits"] == 0:
        state, reason = "skipped", "no_rollout"
    else:
        state, reason = "on", None
    return core_report.lever_line(TAG, KIT_GRAPH_SWITCH, state, reason=reason, impl="cuda_graphs", origin="kit", **n)


def fzt_fallback_line(unserved: dict, calls: int) -> str:
    """Format the line listing shapes where the fused transition fell back to upstream."""
    cells = ",".join(sorted(unserved))
    core = ";".join(sorted({str(v) for v in unserved.values()}))
    return (
        f"{PREFIX} FALLBACK lever=RFD3_FZT reason=no-cell cells={cells} core={core} "
        f"route=stock-transition calls={int(calls)}"
    )


def fzt_stats() -> dict | None:
    mod = sys.modules.get(FZT_MODULE) or _MODULES["fzt"]
    fn = getattr(mod, "fzt_describe", None) if mod is not None else None
    return dict(fn()) if callable(fn) else None


def init_chunk_stats() -> dict | None:
    mod = sys.modules.get(INIT_CHUNK_MODULE) or _MODULES["init_chunk"]
    fn = getattr(mod, "init_chunk_describe", None) if mod is not None else None
    if fn is None:
        return None
    try:
        v = fn()
    except Exception:  # noqa: BLE001
        return None
    return dict(v) if isinstance(v, dict) else None


def gather_stats() -> dict | None:
    from . import gather as _g

    d = _g.describe()
    return d if d.get(_g.SWITCH) else None


def memory_stats() -> dict | None:
    mod = sys.modules.get(HOIST_MODULE) or _MODULES["hoist"]
    if mod is None:
        return None
    out = {"RFD3_HOIST": getattr(mod, "HOIST", None), "parts": ",".join(sorted(getattr(mod, "PARTS", []) or []))}
    v = getattr(mod, "HOIST_STATS", None)
    if isinstance(v, dict):
        out["hoist_stats"] = dict(v)
    g = graph_stats()
    if g is not None:
        out["graph_stats"] = g
    f = fzt_stats()
    if f is not None:
        out["fzt_stats"] = {
            k: v
            for k, v in f.items()
            if k
            in ("RFD3_FZT", "installs", "fused_calls", "stock_calls", "modules_packed", "cells_fused", "cells_stock")
        }
    c = compile_stats()
    if c is not None:
        out["compile_stats"] = {
            k: v
            for k, v in c.items()
            if k
            in (
                "RFD3_COMPILE", "dynamic", "installs", "wrapped", "declared", "graphs", "graph_breaks", "frames_ok",
                "frames_total", "frames_skipped", "frames_skipped_allowed", "recompile_limit_hits",
                "cache_entries_max", "cache_size_limit",
            )
        }
    ic = init_chunk_stats()
    if ic is not None:
        out["init_chunk_stats"] = {
            k: v
            for k, v in ic.items()
            if k in ("RFD3_INIT_CHUNK", "calls", "chunked_calls", "blocks", "max_atoms", "pairs_per_block")
        }
    g2 = gather_stats()
    if g2 is not None:
        out["gather_stats"] = {k: v for k, v in g2.items() if k in ("RFD3_GATHER_ATTN", "installs", "unavailable", "served", "stock", "stock_by", "cells_served", "idx_builds", "kernel", "strategy")}
    return out


def compile_stats() -> dict | None:
    mod = sys.modules.get(HOIST_MODULE) or _MODULES["hoist"]
    fn = getattr(mod, "compile_describe", None) if mod is not None else None
    return dict(fn()) if callable(fn) else None


def compile_lever_line() -> str | None:
    """Return the RFD3_COMPILE status line, or None if there is nothing to report."""
    mod = sys.modules.get(HOIST_MODULE) or _MODULES["hoist"]
    fn = getattr(mod, "compile_lever_line", None) if mod is not None else None
    return fn(PREFIX.strip("[]")) if callable(fn) else None


def tally_fields(stats: dict) -> list:
    out = [f"RFD3_HOIST={stats.get('RFD3_HOIST')}", f"parts={stats.get('parts')}"]
    for k in ("hoist_stats", "graph_stats", "fzt_stats", "init_chunk_stats", "compile_stats", "gather_stats"):
        for kk, vv in (stats.get(k) or {}).items():
            out.append(
                f"{k.replace('hoist_', '').replace('graph_stats', 'graph').replace('fzt_stats', 'fzt').replace('compile_stats', 'compile').replace('gather_stats', 'gather').replace('init_chunk_stats', 'init_chunk')}."
                f"{kk}={vv}"
            )
    return out


def exit_tally_line(pid: int | None = None) -> str:
    pid = os.getpid() if pid is None else pid
    stats = memory_stats()
    if stats:
        return f"{PREFIX} EXIT pid={pid} source=memory " + " ".join(tally_fields(stats))
    return f"{PREFIX} EXIT pid={pid} no counters: {HOIST_MODULE} was never loaded in this process"


_BEFORE_EXIT: List = []


def before_exit(fn) -> None:
    if fn not in _BEFORE_EXIT:
        _BEFORE_EXIT.append(fn)


def _exit_lines() -> str:
    """Run the before_exit() callbacks, then return the exit summary if verbose."""
    for pre in list(_BEFORE_EXIT):
        try:
            pre()
        except Exception as e:  # noqa: BLE001
            emit(f"{PREFIX} WARNING: {getattr(pre, '__name__', 'hook')} failed at exit: {e!r}")
    if not _emit.verbose():
        return ""
    lines = []
    for fn in (exit_tally_line, compile_lever_line, warnings_line):
        try:
            line = fn()
        except Exception as e:  # noqa: BLE001
            line = f"{PREFIX} EXIT {fn.__name__} failed: {e!r}"
        if line is not None:
            lines.append(line)
    return fresh("\n".join(lines))


def register_exit_tally() -> None:
    """Print the kit's counters at interpreter exit, once per process."""
    core_report.register_exit_tally(TAG, _exit_lines)


emit = _emit.emit
emit_status = _emit.emit_status
