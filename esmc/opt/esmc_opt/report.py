"""Format the status lines that the package prints, such as ACTIVE, APPLIED and KERNELS."""

from __future__ import annotations

import atexit
import os
import sys

PREFIX = "[esmc-opt]"
TALLY_MAX_FIELDS = 48


# Hint appended to error lines in modes other than `off`.
MODE_OFF_ESCAPE = "set ESMC_OPT=off to run the original ESM C"


def _join(items) -> str:
    items = list(items or ())
    return ",".join(str(x) for x in items) if items else "none"


def gpu_label(gpu) -> str:
    if not gpu:
        return "none"
    name = str(gpu.get("name", "?")).replace(" ", "_")
    sm = str(gpu.get("sm", "?"))
    return f"{name}({sm})" if sm.startswith("sm") else f"{name}(sm{sm})"


def _head(rep: dict) -> str:
    return f"mode={rep.get('mode')} variant={rep.get('variant')} regime={rep.get('regime')}"


def _versions(rep: dict) -> str:
    up = rep.get("upstream") or {}
    return (
        f"esm={up.get('esm')} torch={up.get('torch')} flash_attn={up.get('flash_attn')} "
        f"transformer_engine={up.get('transformer_engine')}"
    )


def activation_line(rep: dict | None) -> str:
    rep = rep or {}
    mode = rep.get("mode")
    if rep.get("active"):
        return (
            f"{PREFIX} ACTIVE {_head(rep)} optimizations={_join(rep.get('levers'))} "
            f"unavailable={_join(rep.get('levers_out'))} {_versions(rep)} gpu={gpu_label(rep.get('gpu'))} "
            f"package={rep.get('package_version')}{_levers_on(rep)}"
        )
    if rep.get("dry_run"):
        return (
            f"{PREFIX} DRY-RUN {_head(rep)} optimizations={_join(rep.get('levers'))} "
            f"unavailable={_join(rep.get('levers_out'))} {_versions(rep)} gpu={gpu_label(rep.get('gpu'))} "
            f"package={rep.get('package_version')}{_levers_on(rep)}"
            + (f" cannot_run={rep.get('reason')}" if rep.get("reason") else "")
        )
    reason = rep.get("reason") or "esmc_opt.enable() has not been called"
    return (
        f"{PREFIX} NOT ACTIVE: {reason}"
        + (f" ({_head(rep)})" if mode else "")
        + (f"; {MODE_OFF_ESCAPE}" if mode not in (None, "off") else "")
    )


def short_applied_line(rec: dict) -> str:
    return (
        f"{PREFIX} APPLIED model#{rec['model_index']} variant={rec['variant']} "
        f"optimizations={_join(rec['levers_applied'])}"
    )


def applied_line(rep: dict, rec: dict) -> str:
    return (
        f"{PREFIX} APPLIED model#{rec.get('model_index')} variant={rec.get('variant') or rep.get('variant')} "
        f"regime={rep.get('regime')} levers_applied={_join(rec.get('levers_applied'))} "
        f"levers_fallback={_join(rec.get('levers_fallback'))} t_apply={float(rec.get('t_apply_s') or 0.0):.2f}"
        + (f" partial={_join(rec['partial'])}" if rec.get("partial") else "")
    )


def partial_detail(partial, kit_records=None) -> str:
    """Format the optimizations not fully applied, with reasons from `kit_records` where given."""
    recs = kit_records or {}
    out = []
    for name in partial or ():
        rec = recs.get(name.split("[", 1)[0]) or {}
        why = rec.get("refused") or rec.get("fallback")
        out.append(f"{name}: {why}" if why else name)
    return ", ".join(out) if out else "none"


def partial_refused_line(detail: str) -> str:
    """Format the error line for a mode whose optimizations were only partly applied."""
    return (
        f"{PREFIX} NOT ACTIVE: could not apply every optimization ({detail}), so loading was stopped; {MODE_OFF_ESCAPE}"
    )


def kernels_line(rec: dict) -> str:
    """Format the KERNELS line, with each optional kernel's status."""
    from . import modes

    words = rec.get("words") or {}
    return (
        f"[esmc-opt {rec.get('mode')}] KERNELS route={rec.get('route')} via={rec.get('via')} "
        f"regime={rec.get('regime')} stack={rec.get('stack_token')} "
        + " ".join(f"{n}={words.get(n, 'unread')}" for n in modes.ACCELERATORS)
    )


def kernels_short_reason(rec: dict) -> str:
    diffs = rec.get("differences") or []
    body = "; ".join(f"{d['accelerator']}={d['observed']} (expected {d['expected']})" for d in diffs) or "none"
    warn = rec.get("upstream_warnings") or []
    return body + (f". esm reported: {' / '.join(str(w)[:120] for w in warn)}" if warn else "")


def kernels_short_line(rec: dict) -> str:
    """Format a warning that lists the kernels with an unexpected status."""
    return (
        f"{PREFIX} KERNELS SHORT (the GPU libraries in use differ from the tested ones): {kernels_short_reason(rec)}. "
        "Continuing, but speed and rounding may differ."
    )


def verbose() -> bool:
    """Return whether to print detailed status lines."""
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def log_activation(rep: dict | None, stream=None) -> str:
    line = activation_line(rep)
    print(line, file=stream or sys.stdout, flush=True)
    return line


def _counters(mod, attr: str = "COUNTERS"):
    c = getattr(mod, attr, None)
    return dict(c) if isinstance(c, dict) else None


def memory_stats() -> dict | None:
    """Collect COUNTERS from optimization modules already imported, without importing any."""
    from . import registry

    out = {}
    for name in registry.LEVER_ORDER:
        modname = registry.lever_module(name)
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        c = _counters(mod)
        if c is not None:
            out[name] = c
        patch = sys.modules.get(modname + "._patch")
        if patch is not None and _counters(patch) is not None:
            out[name + "._patch"] = _counters(patch)
    return out or None


def tally_fields(stats: dict) -> list:
    out = []
    for mod, items in stats.items():
        items = list(items.items())
        out.append(f"{mod}={{" + ",".join(f"{k}={v}" for k, v in items[: TALLY_MAX_FIELDS // 4]) + "}")
    return out


def _drift(rep: dict) -> str:
    """Return a `drift` field for pinned libraries that are missing or at another version."""
    d = rep.get("drift") or {}
    return (" drift=" + ",".join(f"{n}:{v}" for n, v in d.items())) if d else ""


def _levers_on(rep: dict) -> str:
    return _drift(rep)


def exit_tally_line(pid: int | None = None) -> str:
    pid = os.getpid() if pid is None else pid
    stats = memory_stats()
    return (
        f"{PREFIX} EXIT pid={pid} source=memory " + " ".join(tally_fields(stats))
        if stats
        else f"{PREFIX} EXIT pid={pid} no optimizations were loaded"
    )


_REGISTERED = {"done": False}


def _warn_slow_calls() -> None:
    patch = sys.modules.get("esmc_opt.kits.fused._patch")
    if reasons := dict(getattr(patch, "_state", {}).get("reasons", {})):
        print(
            f"{PREFIX} WARNING: {sum(reasons.values())} call(s) used the slower original forward "
            f"pass ({'; '.join(reasons)}).",
            file=sys.stderr,
            flush=True,
        )


def _print_exit_tally() -> None:
    _warn_slow_calls()
    if not verbose():
        return
    try:
        line = exit_tally_line()
    except Exception as e:  # noqa: BLE001  # Print an EXIT line even if collecting counters fails.
        line = f"{PREFIX} EXIT could not read the counters: {e!r}"
    print(line, flush=True)


def register_exit_tally() -> None:
    if not _REGISTERED["done"]:
        atexit.register(_print_exit_tally)
        _REGISTERED["done"] = True
