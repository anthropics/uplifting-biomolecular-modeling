"""Format and print the `[flashzoi-opt]` status lines, by default to stderr."""

from __future__ import annotations

import atexit
import os
import sys
import time

PREFIX = "[flashzoi-opt]"

ACTIVE_FMT = "{prefix} ACTIVE mode={mode} on {gpu}"
# Appended for a different GPU, a library version mismatch or a TF32 override in the environment.
DRIFT_SUFFIX = ". Differences from the tested setup: {items}"
NOT_ACTIVE_FMT = "{prefix} NOT ACTIVE: {reason}"
# Logged when a CPU or non-float32 model falls back to upstream's forward.
ASIDE_FMT = (
    "{prefix} WARNING: not using the optimizations for model {index}: {reason}. Running the original code instead."
)
PARTIAL_ALLOWED_FMT = (
    "{prefix} WARNING: could not confirm that these optimizations ran: {detail}. The run may have been slower."
)
DRY_RUN_FMT = "{prefix} checked mode={mode}. GPU: {gpu}. Problems: {would_refuse}"
PRED_FMT = "{prefix} predicted {item} in {wall:.3f}s"
EXIT_FMT = "{prefix} EXIT mode={mode} items={items} ok={ok} failed={failed} wall={wall:.1f}s partial={partial}"
READY_FMT = "{prefix} loaded {n} replicates in {t:.2f}s"
MULTI_SUFFIX = " ({n} jobs)"  # Number of jobs, appended for `pred --jobs`.
MULTI_PREFIX = "[flashzoi-opt]"
MULTI_READY_FMT = "{mprefix} starting {n} jobs in {mode} mode"
MULTI_ITEM_FMT = (
    "{mprefix} job {index}/{n} ({name}): {ok} of {items} sequences predicted in {wall:.3f}s, {failed} failed"
)
MULTI_DONE_FMT = (
    "{mprefix} done: {ok} of {n} jobs succeeded, {failed} failed ({load:.3f}s loading, {wall:.3f}s running)"
)
WARM_FMT = (
    "{prefix} warm-up for mode={mode}: {status} after {wall:.1f}s (Triton cache: {before} files before, "
    "{after} now){reason}"
)


ITEMS = {"items": 0, "ok": 0, "failed": 0}  # Item counters for the exit line.
_T0 = time.perf_counter()
_REGISTERED = {"done": False, "mode": None}
_ACTIVE_PRINTED = {"done": False}


def _join(items) -> str:
    return ",".join(str(x) for x in items) if items else "none"


def gpu_fields(rep: dict) -> tuple:
    g = (rep or {}).get("gpu") or {}
    return (g.get("name") or "none", g.get("cc") or "none")


def activation_line(rep: dict) -> str:
    """Return the ACTIVE line for an activation report."""
    gpu, cc = gpu_fields(rep)
    return (
        ACTIVE_FMT.format(
            prefix=PREFIX,
            mode=rep.get("mode"),
            gpu=gpu,
            cc=cc,
            components=_join(rep.get("components_planned")),
            partial=_join(rep.get("components_unavailable")),
        )
        + multi_suffix(rep)
        + drift_suffix(rep)
    )


def drift_suffix(rep: dict) -> str:
    items = [str(x) for x in ((rep or {}).get("drift") or [])]
    return DRIFT_SUFFIX.format(items="; ".join(items)) if items else ""


def multi_suffix(rep: dict) -> str:
    n = (rep or {}).get("multi")
    return MULTI_SUFFIX.format(n=int(n)) if n else ""


def not_active_line(reason: str) -> str:
    return NOT_ACTIVE_FMT.format(prefix=PREFIX, reason=reason)


def partial_line(detail: str) -> str:
    return PARTIAL_ALLOWED_FMT.format(prefix=PREFIX, detail=detail)


def dry_run_line(rep: dict) -> str:
    gpu, cc = gpu_fields(rep)
    return (
        DRY_RUN_FMT.format(
            prefix=PREFIX,
            mode=rep.get("mode"),
            gpu=gpu,
            cc=cc,
            components=_join(rep.get("components_planned")),
            knobs=rep.get("knobs_line") or "none",
            stack_key=rep.get("stack_key") or "unknown",
            would_refuse=repr(rep.get("would_refuse")) if rep.get("would_refuse") else "none",
        )
        + multi_suffix(rep)
        + drift_suffix(rep)
    )


def multi_ready_line(mode: str, load_once_s: float, n: int) -> str:
    return MULTI_READY_FMT.format(mprefix=MULTI_PREFIX, mode=mode, load=float(load_once_s), n=int(n))


def multi_item_line(index: int, n: int, name: str, counts: dict, wall_s: float) -> str:
    """Return the per-job line of a multi-job run."""
    rc = 0 if counts.get("failed", 0) == 0 else 1
    return MULTI_ITEM_FMT.format(
        mprefix=MULTI_PREFIX,
        index=int(index),
        n=int(n),
        name=name,
        items=counts.get("items", 0),
        ok=counts.get("ok", 0),
        failed=counts.get("failed", 0),
        wall=float(wall_s),
        rc=rc,
    )


def multi_done_line(n: int, ok: int, failed: int, load_once_s: float, wall_s: float) -> str:
    return MULTI_DONE_FMT.format(
        mprefix=MULTI_PREFIX, n=int(n), ok=int(ok), failed=int(failed), load=float(load_once_s), wall=float(wall_s)
    )


def pred_line(item: str, wall_s: float) -> str:
    return PRED_FMT.format(prefix=PREFIX, item=item, wall=float(wall_s))


def ready_line(n_replicates: int, t_load_s: float) -> str:
    return READY_FMT.format(prefix=PREFIX, n=int(n_replicates), t=float(t_load_s))


def exit_tally_line(mode: str | None = None, wall_s: float | None = None) -> str:
    from . import stack

    wall = (time.perf_counter() - _T0) if wall_s is None else float(wall_s)
    return EXIT_FMT.format(
        prefix=PREFIX,
        mode=mode or _REGISTERED["mode"] or "none",
        items=ITEMS["items"],
        ok=ITEMS["ok"],
        failed=ITEMS["failed"],
        wall=wall,
        partial=_join(stack.settle().get("components_fallback")),
    )


def warm_line(res: dict) -> str:
    tc = res.get("triton_cache_files") or {}
    return WARM_FMT.format(
        prefix=PREFIX,
        status=res.get("status"),
        mode=res.get("mode"),
        forwards=res.get("forwards"),
        before=tc.get("before"),
        after=tc.get("after"),
        wall=float(res.get("wall_s") or 0.0),
        reason=(f". Reason: {res['reason']}" if res.get("reason") else ""),
    )


def emit(line: str, stream=None) -> str:
    print(line, file=stream or sys.stderr, flush=True)
    return line


def log_activation(rep: dict, stream=None) -> str:
    """Print the ACTIVE line once per process and return it."""
    line = activation_line(rep)
    if not _ACTIVE_PRINTED["done"]:
        _ACTIVE_PRINTED["done"] = True
        emit(line, stream)
    return line


def log_refusal(reason: str, stream=None) -> str:
    return emit(not_active_line(reason), stream)


def log_fallback(reason: str) -> str:
    return emit(f"{PREFIX} WARNING: {reason}. Running the original, slower code instead.")


def aside_line(index: int, reason: str) -> str:
    return ASIDE_FMT.format(prefix=PREFIX, index=index, reason=reason)


def log_aside(index: int, reason: str, stream=None) -> str:
    return emit(aside_line(index, reason), stream)


def log_partial(detail: str, stream=None) -> str:
    return emit(partial_line(detail), stream)


def note_item(ok: bool) -> None:
    ITEMS["items"] += 1
    ITEMS["ok" if ok else "failed"] += 1


def _unconfirmed_note() -> str:
    """Return a note naming optimizations that may not have run in the user's code.

    `pred` and `warm` report these themselves.
    """
    from . import stack

    rep = stack.status()
    # Skip `pinned`, which many user scripts never use.
    names = [name for name in rep.get("components_fallback") or [] if name != "pinned"]
    # Skip the note after a detach, which is already logged.
    detached = any(getattr(r, "closed", False) for r in stack.runners())
    if not names or detached or rep.get("trigger") in ("pred", "warm"):
        return ""
    return f"{PREFIX} WARNING: could not confirm that these optimizations ran: {_join(names)}"


def _print_exit_tally() -> None:
    try:
        line = exit_tally_line()
        if not ITEMS["failed"] and os.environ.get("MODEL_OPT_VERBOSE") != "1":
            line = _unconfirmed_note()
    except Exception as e:  # noqa: BLE001
        line = f"{PREFIX} EXIT summary failed: {e!r}"
    try:
        if line:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def register_exit_tally(mode: str) -> None:
    """Register the exit summary handler once per process."""
    _REGISTERED["mode"] = mode
    if _REGISTERED["done"]:
        return
    _REGISTERED["done"] = True
    atexit.register(_print_exit_tally)


def pid() -> int:
    return os.getpid()
