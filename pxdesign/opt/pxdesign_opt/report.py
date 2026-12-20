"""Format and print the kit's status lines on stderr."""

from __future__ import annotations

import os
import re
import sys

from opt_core import report as _core
from opt_core.lost import hide_secrets

from . import stamps as _stamps

from . import TAG
from .outputs import MANIFEST_NAME as _MANIFEST_NAME

PREFIX = _core.prefix(TAG)
LEVER_MODULE = "pxd_hoisting.hoist"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = (
    _core.EXIT_OK,
    _core.EXIT_FAIL,
    _core.EXIT_USAGE,
    _core.EXIT_NOT_ACTIVE,
)

gpu_label = _core.gpu_label
_join = _core.join


def _versions(rep: dict) -> str:
    up = rep.get("upstream") or {}
    return (
        f"pxdesign={up.get('pxdesign') or '?'} protenix={up.get('protenix') or '?'} "
        f"pxdbench={up.get('pxdbench') or '?'}"
    )


def activation_line(rep: dict) -> str:
    vers = _versions(rep)
    notes = ("; ".join(str(n) for n in rep["notes"])) if rep.get("notes") else ""
    tail = f" notes={notes}" if notes else ""
    if rep.get("mode") == "off":
        head = "DRY-RUN" if rep.get("dry_run") else "STOCK"
        return f"{PREFIX} {head} mode=off stock {vers} gpu={gpu_label(rep.get('gpu'))} levers=none env=none{tail}"
    if rep.get("dry_run"):
        head = "DRY-RUN"
    elif rep.get("active"):
        head = "ACTIVE"
    else:
        return _core.not_active_line(
            TAG,
            rep.get("reason") or "no reason recorded",
            f"mode={rep.get('mode')} {vers} gpu={gpu_label(rep.get('gpu'))}",
        )
    env = ",".join(f"{k}={v}" for k, v in (rep.get("env") or {}).items()) or "none"
    line = (
        f"{PREFIX} {head} mode={rep.get('mode')} {vers} gpu={gpu_label(rep.get('gpu'))} "
        f"levers={_join(rep.get('levers_planned') or rep.get('levers_applied'))} env={env} "
        f"applied={rep.get('applied') or 'deferred'} "
        f"package_levers={_join(rep.get('package_levers'))} tier={rep.get('tier')}"
    )
    if rep.get("dry_run") and rep.get("would_refuse"):
        line += f" would_refuse={rep['would_refuse']!r}"
    return line + tail


def log_activation(rep: dict) -> None:
    if (
        rep.get("notes")
        or rep.get("would_refuse")
        or not (rep.get("active") or rep.get("dry_run") or rep.get("mode") == "off")
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        _stamps.emit(activation_line(rep))
    elif rep.get("mode") == "off" and not rep.get("dry_run"):
        _stamps.emit(f"{PREFIX} Running with --mode off.")


def applied_line(app: dict) -> str:
    line = (
        f"{PREFIX} APPLIED model#{app.get('index')} levers={_join(app.get('levers_applied'))} "
        f"fallbacks={_join(app.get('levers_fallback'))}"
    )
    reasons = {k: v for k, v in (app.get("fallback_reasons") or {}).items() if k in (app.get("levers_fallback") or [])}
    if reasons:
        line += f" reasons={reasons}"
    return line


def package_line(app: dict) -> str:
    pk = app.get("package") or {}
    line = (
        f"{PREFIX} PACKAGE model#{app.get('index')} levers={_join(pk.get('planned'))} "
        f"applied={_join(pk.get('applied'))} fallbacks={_join(pk.get('fallback'))} "
        + _core.kv(**(pk.get("fields") or {}))
    )
    reasons = pk.get("reasons") or {}
    if reasons:
        line += f" reasons={reasons}"
    return line.rstrip()


def log_applied(app: dict) -> None:
    lines = [applied_line(app)] + ([package_line(app)] if (app.get("package") or {}).get("planned") else [])
    for line in lines:
        _stamps.emit(hide_secrets(line))


def done_line(res: dict) -> str:
    """Format the DONE or INCOMPLETE line for a design job.

    `expected` is tasks * seeds * N_sample. The line says INCOMPLETE if the design count differs from it.
    """
    v = lambda k: "n/a" if res.get(k) is None else res.get(k)  # noqa: E731
    word = "DONE" if res.get("expected") is None or res.get("n_designs") == res.get("expected") else "INCOMPLETE"
    return (
        f"{PREFIX} {word} mode={res.get('mode')} designs={res.get('n_designs')} tasks={v('n_tasks')} "
        f"seeds={v('n_seeds')} skipped_existing={v('skipped_existing')} s/design={v('s_per_design')} "
        f"s/task={v('s_per_task')} load_s={v('load_s')} wall_s={res.get('wall_s')} out_dir={res.get('out_dir')} "
        f"scope={v('scope')} expected={v('expected')}"
    )


def nothing_ran_line(res: dict) -> str:
    """Format the status line for a job in which every (task, seed) pair already had outputs."""
    notes = "".join(f"; {n}" for n in (res.get("nothing_ran_notes") or []))
    tail = (
        ""
        if res.get("complete")
        else f"; number of designs on disk does not equal tasks x seeds x N_sample, exit code {EXIT_FAIL}"
    )
    return (
        f"{PREFIX} NOTHING RAN: {res.get('skipped_existing')}/{res.get('n_pairs')} (task, seed) pairs already have "
        f"outputs from an earlier run and were skipped (designs={res.get('n_designs')} "
        f"expected={res.get('expected')}). No mode is recorded (requested={res.get('mode')}) and {_MANIFEST_NAME} was "
        f"not written{notes}. out_dir={res.get('out_dir')}{tail}"
    )


DONE_RE = re.compile(
    r"^\[pxdesign-opt\] (?P<word>DONE|INCOMPLETE) mode=(?P<mode>\S+) designs=(?P<designs>\S+) tasks=(?P<tasks>\S+) seeds=(?P<seeds>\S+) .* scope=(?P<scope>job|dir|n/a) expected=(?P<expected>\d+|n/a)$"
)


def log(msg: str) -> None:
    """Print a message on stderr with the kit's prefix."""
    _stamps.emit(f"{PREFIX} {msg}")


def log_done(res: dict) -> None:
    """Print the final status line for a design job."""
    if (
        res.get("nothing_ran")
        or res.get("skipped_existing")
        or not res.get("complete")
        or " DONE " not in done_line(res)
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        _stamps.emit(nothing_ran_line(res) if res.get("nothing_ran") else done_line(res))
    else:
        _stamps.emit(f"{PREFIX} {res.get('n_designs')} design(s) are in {res.get('out_dir')}")


def exit_tally() -> str:
    from . import stack

    mod = sys.modules.get(LEVER_MODULE)
    if mod is None:
        if stack.status().get("applied") == "guards":
            log("WARNING: This run had no speed-ups, because the installed packages differ from the pinned ones.")
        elif stack._model_built():
            lost = ". This mode's memory savings were lost too, and only InferenceRunner.predict checks for NaN."
            own = stack._HOOK["own"] and stack.status().get("mode") != "exact"
            log(f"WARNING: {stack.HOOK_NEVER_RAN}{lost if own else ''}")
        return (
            f"{PREFIX} EXIT tally: optimization module {LEVER_MODULE} never loaded in this process "
            "(no optimization applied)"
        )
    try:
        st = mod.stats() if hasattr(mod, "stats") else getattr(mod, "_STATE", {}).get("stats", {})
    except Exception as e:  # noqa: BLE001
        return f"{PREFIX} EXIT tally: {LEVER_MODULE}.stats() failed: {e!r}"
    hits = st.get("hits") or {}
    ps = st.get("prepare_s") or []
    installed = bool(getattr(mod, "_STATE", {}).get("installed"))
    rep = stack.status()
    partial = (
        f" partial=1 fallbacks={_join((rep.get('levers_fallback') or []) + (rep.get('package_levers_fallback') or []))}"
        if rep.get("partial")
        else " partial=0"
    )
    tally = (
        f"{PREFIX} EXIT tally: installed={installed} prepares={st.get('prepares')} prepare_s_total={round(sum(ps), 3)} "
        f"hits={','.join(f'{k}={v}' for k, v in sorted(hits.items())) or 'none'}{partial}"
    )
    if rep.get("mode") in (None, "off") or not rep.get("active"):
        return tally
    return "\n".join([tally] + stack.lever_lines())


def register_exit_tally() -> bool:
    """Register this kit's exit summary with opt_core, once per process.

    Returns True if this call registered it.
    """
    return _core.register_exit_tally(TAG, exit_tally, verbose_only=True)
