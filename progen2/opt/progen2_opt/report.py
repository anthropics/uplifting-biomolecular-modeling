"""Format and print the `[progen2-opt]` status lines written to stderr."""

from __future__ import annotations

import atexit
import functools
import os
import sys

PREFIX = "[progen2-opt]"
KIT_MODULES = (
    "progen2_engines.progen2.kits.fast_scoring",
    "progen2_engines.progen2.kits.fused_ops",
    "progen2_decode",
    "sampler_exact",
    "oneread_loader",
    "kit_t1",
)


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def status(line: str) -> None:
    """Print a status line if MODEL_OPT_VERBOSE is 1."""
    if verbose():
        print(line, file=sys.stderr, flush=True)


def _join(items) -> str:
    if not items:
        return "none"
    if isinstance(items, dict):
        return ",".join(f"{k}:{'+'.join(v) if v else 'none'}" for k, v in items.items())
    return ",".join(str(x) for x in items)


def gpu_label(gpu) -> str:
    if isinstance(gpu, dict):
        name, sm = gpu.get("name"), gpu.get("sm")
        if not name:
            return "none"
        return f"{name}({sm})" if sm else str(name)
    return str(gpu) if gpu else "none"


def route_kit(rep: dict, route: str | None) -> str:
    """Return the sampling or scoring kit directory, or `none`."""
    dirs = rep.get("kit_dirs") or {}
    home = rep.get("package_home") or ""
    key = {"sample": "serving", "score": "scoring"}.get(route or "", None)
    d = dirs.get(key) if key else None
    if not d:
        return "none"
    rel = os.path.relpath(d, os.path.dirname(home)) if home else d
    return rel.replace(os.sep, "/")


def route_on(rep: dict, route: str | None) -> list:
    on = rep.get("optimizations") or {}
    if isinstance(on, dict):
        return list(on.get(route or "", []) or [])
    return list(on)


def cannot_run_words(cannot) -> str:
    """Join `(optimization, reason)` pairs into `<name> cannot run: <reason>` messages."""
    return "; ".join(f"{lever} cannot run: {reason}" for lever, reason in (cannot or []))


def active_line(mode, variant, route, kit, on, notes=None) -> str:
    on = _join(on)
    ACTIVE_FMT = f"[progen2-opt] ACTIVE mode={mode} variant={variant} route={route} kit={kit} on={on}"
    return ACTIVE_FMT + (f" notes={'; '.join(str(n) for n in notes)}" if notes else "")


def not_active_line(reason, variant) -> str:
    NOT_ACTIVE_FMT = f"[progen2-opt] NOT ACTIVE: {reason} (mode=off variant={variant})"
    return NOT_ACTIVE_FMT


REFUSED_ESCAPE = "use --mode off to run the original code"


def refused_line(reason, mode=None, variant=None, route=None, escape: str = REFUSED_ESCAPE) -> str:
    """Format the NOT ACTIVE line for a run that exits with an error."""
    REFUSED_FMT = f"[progen2-opt] NOT ACTIVE: {reason}"
    if not (mode is None and variant is None and route is None):
        REFUSED_FMT += f" (mode={mode} variant={variant}" + (f" route={route}" if route else "") + ")"
    return REFUSED_FMT + f"; {escape}"


def partial_detail(partial, what, mode, variant, route) -> str:
    return f"{'; '.join(partial)}; {what} (mode={mode} variant={variant} route={route})"


def partial_line(partial, what, mode, variant, route) -> str:
    """Format the NOT ACTIVE line for a scoring run that failed its self-checks."""
    detail = partial_detail(partial, what, mode, variant, route)
    PARTIAL_FMT = f"[progen2-opt] NOT ACTIVE: a self-check failed (partial activation): {detail}"
    return PARTIAL_FMT


def load_line(variant, t_load_s: float, slots, max_length: int) -> str:
    """Format the load line, where `slots` lists the batch sizes that have a KV cache."""
    t = f"{float(t_load_s):.2f}"
    held = ",".join(str(int(b)) for b in slots) if slots else "-"
    LOAD_FMT = f"[progen2-opt] load variant={variant} t={t}s slots={held} max_length={int(max_length)}"
    return LOAD_FMT


def ready_line(variant, t_load_s: float) -> str:
    t = f"{float(t_load_s):.2f}"
    READY_FMT = f"[progen2-opt] ready variant={variant} t={t}s"
    return READY_FMT


def item_line(name: str, wall_s: float) -> str:
    wall = f"{float(wall_s):.3f}"
    ITEM_FMT = f"[progen2-opt] item {name} {wall}s"
    return ITEM_FMT


def peak_line(name: str, alloc_gib: float, reserved_gib: float, pid: int) -> str:
    """Format this process's peak CUDA memory after an item, in GiB."""
    alloc = f"{float(alloc_gib):.2f}"
    reserved = f"{float(reserved_gib):.2f}"
    PEAK_FMT = f"[progen2-opt] PEAK item={name} alloc_gib={alloc} reserved_gib={reserved} pid={int(pid)}"
    return PEAK_FMT


def exit_line(mode, route, n, kit_modules) -> str:
    kit_modules = _join(kit_modules)
    EXIT_FMT = f"[progen2-opt] EXIT mode={mode} route={route} items={n} kit_modules={kit_modules}"
    return EXIT_FMT


def score_ok_line(n, forwards, counters) -> str:
    counters = (
        counters if isinstance(counters, str) else ",".join(f"{k}={v}" for k, v in sorted((counters or {}).items()))
    )
    SCORE_OK_FMT = f"[progen2-opt] score path ok units={n} forwards={forwards} counters={counters}"
    return SCORE_OK_FMT


def stack_line(rep: dict) -> str:
    st = rep.get("stack") or {}
    return (
        f"{PREFIX} stack torch={st.get('torch')} transformers={st.get('transformers')} "
        f"tokenizers={st.get('tokenizers')} python={st.get('python')} gpu={gpu_label(rep.get('gpu'))} "
        f"gpu_class={rep.get('card_class')} stack_key={rep.get('stack_key')} applied={rep.get('applied')}"
        + (" notes=" + "; ".join(rep["notes"]) if rep.get("notes") else "")
    )


def activation_line(rep: dict | None) -> str:
    """Return the ACTIVE, NOT ACTIVE or DRY-RUN line for an activation report."""
    rep = rep or {}
    mode, variant, route = rep.get("mode"), rep.get("variant"), rep.get("route")
    if rep.get("active"):
        on = rep["on"] if rep.get("on") is not None else route_on(rep, route)
        return active_line(mode, variant, route, route_kit(rep, route), on, rep.get("apply_notes"))
    reason = rep.get("reason") or "unknown reason"
    if rep.get("dry_run") and rep.get("kit_line"):
        head = f"mode={mode} variant={variant}" + (f" route={route}" if route else "")
        return (
            f"{PREFIX} DRY-RUN {head} kit={rep.get('kit_line')} on={_join(rep.get('optimizations'))} "
            f"gpu={gpu_label(rep.get('gpu'))} gpu_class={rep.get('card_class')} stack_key={rep.get('stack_key')}"
            + (f" would_refuse={rep['would_refuse']!r}" if rep.get("would_refuse") else "")
            + (" notes=" + "; ".join(rep["notes"]) if rep.get("notes") else "")
        )
    if not mode or (mode == "off" and not rep.get("refused")):
        return not_active_line(reason, variant)
    return refused_line(reason, mode, variant, route, escape=rep.get("escape") or REFUSED_ESCAPE)


def log_activation(rep: dict | None, stream=None) -> str:
    """Print the `stack` line, its notes, or the NOT ACTIVE or DRY-RUN line, unless logged."""
    rep = rep if rep is not None else {}
    line = stack_line(rep) if rep.get("active") else activation_line(rep)
    if not rep.get("logged"):
        if verbose() or not rep.get("active"):
            print(line, file=stream or sys.stderr, flush=True)
        else:
            for note in rep.get("notes") or ():
                print(f"{PREFIX} note: {note}", file=stream or sys.stderr, flush=True)
    return line


def log_active(rep: dict, on, notes=None, stream=None) -> str:
    """Record the enabled optimizations and notes, and print the ACTIVE line once."""
    rep["on"], rep["apply_notes"] = list(on), [str(n) for n in (notes or [])]
    line = activation_line(rep)
    if not rep.get("active_logged"):
        print(line, file=stream or sys.stderr, flush=True)
        rep["active_logged"] = True
    return line


def kit_modules_loaded() -> list:
    return [m for m in KIT_MODULES if m in sys.modules]


def _counters(mod: str):
    m = sys.modules.get(mod)
    if m is None:
        return None
    fn = getattr(m, "counters_snapshot", None)
    try:
        d = fn() if callable(fn) else getattr(m, "COUNTERS", None)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    return dict(d) if isinstance(d, dict) else None


def memory_stats() -> dict | None:
    out = {}
    for mod in KIT_MODULES:
        d = _counters(mod)
        if d is not None:
            out[mod.rsplit(".", 1)[-1]] = d
    return out or None


_EXIT = {"registered": False, "mode": None, "route": None, "items": 0}


def note_items(n: int, mode=None, route=None) -> None:
    _EXIT["items"] += int(n)
    if mode:
        _EXIT["mode"] = mode
    if route:
        _EXIT["route"] = route


def exit_tally_line() -> str:
    line = exit_line(_EXIT["mode"], _EXIT["route"], _EXIT["items"], kit_modules_loaded())
    stats = memory_stats()
    if stats:
        fields = []
        for mod, d in stats.items():
            items = sorted((str(k), v) for k, v in d.items() if not isinstance(v, (dict, list)))
            fields.append(f"{mod}={{" + ",".join(f"{k}={v}" for k, v in items[:16]) + "}")
        line += f"\n{PREFIX} counters pid={os.getpid()} " + " ".join(fields)
    return line


def _print_exit_tally() -> None:
    if not verbose():
        return
    try:
        line = exit_tally_line()
    except Exception as e:  # noqa: BLE001
        line = f"{PREFIX} could not print the exit summary: {e!r}"
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def register_exit_tally(mode=None, route=None) -> None:
    if mode:
        _EXIT["mode"] = mode
    if route:
        _EXIT["route"] = route
    if _EXIT["registered"]:
        return
    _EXIT["registered"] = True
    atexit.register(_print_exit_tally)


@functools.lru_cache(None)
def warn(what: str) -> None:
    """Print a warning once, and again at exit."""
    print(f"{PREFIX} WARNING: {what}", file=sys.stderr, flush=True)
    atexit.register(lambda: print(f"{PREFIX} WARNING: {what}", file=sys.stderr, flush=True))
