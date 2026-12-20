"""Format the status lines, errors and optimization counters printed to stderr."""

from __future__ import annotations

import os
import sys

from opt_core import report as core_report

from . import TAG, print_fresh, shown

PREFIX = core_report.prefix(TAG)
NOT_ACTIVE = "NOT ACTIVE"
_NOT_ACTIVE_HEAD = f"{PREFIX} {NOT_ACTIVE}: "
TALLY_MODULES = ("xa_fastinit", "xa_hoist", "bg_graph_patch", "bg_hook")
TALLY_SKIP_KEYS = ("loads", "graphs", "keys")  # Print only the length of these STATS entries.
TALLY_MAX_FIELDS = 40


def _join(items) -> str:
    if not items:
        return "none"
    return ",".join(str(x) for x in items)


def gpu_label(gpu) -> str:
    if isinstance(gpu, dict):
        name = gpu.get("name")
        mem = gpu.get("memory_total_mib")
        if not name:
            return "none"
        return f"{name}({mem}MiB)" if mem else str(name)
    return str(gpu) if gpu else "none"


def activation_line(rep: dict) -> str:
    """Format the status line for an activation report."""
    if rep is None:
        return not_active_line("no activation report")
    if not rep.get("active"):
        if rep.get("dry_run"):
            head = "DRY-RUN"
        else:
            return not_active_line(rep.get("reason", "unknown"))
    else:
        head = "ACTIVE"
    parts = [
        head,
        f"mode={rep.get('mode')}",
        f"form={rep.get('form', 'inproc')}",
        f"switches={rep.get('switches') or 'stock'}",
        f"boltzgen={rep.get('boltzgen_version') or '?'}",
        f"gpu={gpu_label(rep.get('gpu'))}",
        f"levers={_join(rep.get('levers_applied'))}",
    ]
    if rep.get("levers_unavailable"):
        parts.append(f"unavailable={_join(rep['levers_unavailable'])}")
    if rep.get("levers_fallback"):
        parts.append(f"fallback={_join(rep['levers_fallback'])}")
    if rep.get("dropped_env"):
        parts.append(f"dropped={_join(rep['dropped_env'])}")
    if rep.get("partial"):
        parts.append(f"partial={_join(rep.get('levers_fallback')) if rep.get('levers_fallback') else 1}")
    if rep.get("hook_first"):
        parts.append("after=sitecustomize")
    if os.environ.get("BOLTZGEN_PIPELINE_STEP") and rep.get("form", "inproc") == "inproc":
        parts.append(f"step={os.environ['BOLTZGEN_PIPELINE_STEP']}")
    if head == "DRY-RUN" and rep.get("reason"):
        parts.append(("note: " if rep.get("mode") == "off" else "would-refuse: ") + rep["reason"])
    if head == "ACTIVE":
        parts.append(f"fallbacks={_join(rep.get('levers_fallback')) if rep.get('levers_fallback') else 'none'}")
    return f"{PREFIX} " + " ".join(parts)


def emit(rep: dict) -> str:
    return print_fresh(shown(activation_line(rep)))


def not_active_line(reason: str) -> str:
    return core_report.not_active_line(TAG, reason)


def partial_detail(levers, reasons=None, where: str = None) -> str:
    d = f"{_join(levers)} fell back"
    if reasons:
        d += " (" + "; ".join(f"{k}: {v}" for k, v in reasons.items()) + ")"
    if where:
        d += f" {where}"
    return d


def partial_reason(levers, reasons=None, where: str = None) -> str:
    """Return the error message for a partially activated mode."""
    return (
        f"some optimizations required by this mode could not run: {partial_detail(levers, reasons, where)} (exit code "
        f"{core_report.EXIT_NOT_ACTIVE})"
    )


def partial_exit_line(levers, reasons=None, where: str = None) -> str:
    return not_active_line(partial_reason(levers, reasons, where))


def forced_exit(code: int) -> None:
    core_report.forced_exit(code)


DESIGNS = "DESIGNS"
NA = "n/a"


def designs_line(c: dict) -> str:
    """Return the DESIGNS line counting designs requested and written, and batches skipped."""
    pairs = [
        ("step", c.get("step") or "none"),
        ("requested", NA if c.get("requested") is None else c["requested"]),
        ("produced", NA if c.get("produced") is None else c["produced"]),
        ("oom_skipped", c.get("oom_skipped", 0)),
        ("featurizer_skipped", c.get("featurizer_skipped", 0)),
    ]
    if c.get("stale"):
        pairs.append(("stale", c["stale"]))
    if c.get("reuse"):
        pairs.append(("reuse", "true"))
    return core_report.line(PREFIX, DESIGNS, *pairs)


def say(line: str) -> None:
    print_fresh(line)


def note(msg: str) -> None:
    print_fresh(f"{PREFIX} {msg}")


def _fmt(v):
    if isinstance(v, (list, tuple, dict)):
        return f"n={len(v)}"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def tally_fields(modules=None) -> list:
    """Return (module, key, value) tuples for counters in the loaded TALLY_MODULES."""
    modules = sys.modules if modules is None else modules
    out = []
    for name in TALLY_MODULES:
        mod = modules.get(name)
        if mod is None:
            continue
        stats = getattr(mod, "STATS", None)
        if isinstance(stats, dict):
            for k, v in stats.items():
                if k in TALLY_SKIP_KEYS:
                    out.append((name, k, f"n={len(v)}" if hasattr(v, "__len__") else _fmt(v)))
                else:
                    out.append((name, k, _fmt(v)))
        acc = getattr(mod, "_acc", None)
        if isinstance(acc, dict):
            for k, v in acc.items():
                out.append((name, k, _fmt(v[1] if isinstance(v, (list, tuple)) and len(v) == 2 else v)))
    return out


def tally_line(modules=None) -> str:
    fields = tally_fields(modules)
    if not fields:
        return f"{PREFIX} EXIT tally: no optimization modules loaded in this process ({'/'.join(TALLY_MODULES)})"
    body = " ".join(f"{m}.{k}={v}" for m, k, v in fields[:TALLY_MAX_FIELDS])
    more = f" (+{len(fields) - TALLY_MAX_FIELDS} more)" if len(fields) > TALLY_MAX_FIELDS else ""
    return f"{PREFIX} EXIT tally: {body}{more}"


def register_exit_tally() -> bool:
    """Print optimization counters at exit unless `shown()` hides them or BOLTZGEN_OPT_QUIET=1."""
    if os.environ.get("BOLTZGEN_OPT_QUIET") == "1" or not shown(f"{PREFIX} EXIT tally: "):
        return False
    return core_report.register_exit_tally(TAG, tally_line)
