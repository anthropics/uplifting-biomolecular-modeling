"""Enable a mode's optimizations inside upstream's `proteinfoundation.generate` process."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Optional

from opt_core import gates, report as core_report

from . import TAG, ActivationError, __version__, levers as _levers, modes, report

PREFIX = core_report.prefix(TAG)
KNOWN_CLASSES = {"9.0": "H100", "8.0": "A100"}  # Compute capability to GPU class. Other GPUs are reported as `other`.
_STATE: dict = {}


def _gpu() -> dict:
    """Describe the first visible GPU with nvidia-smi so torch does not initialize CUDA early."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    card = gates.nvidia_smi_probe(index=int(first) if first.isdigit() else 0)
    name, cc = card["name"], card["cc"]
    if not (first and name):
        return {"name": None, "cc": None, "label": "none", "class": "none"}
    return {
        "name": name,
        "cc": cc,
        "label": f"{name.replace(' ', '_')}(cc{cc})",
        "class": KNOWN_CLASSES.get(cc, "other"),
    }


def _upstream_version() -> str:
    try:
        from importlib.metadata import version

        return version("proteinfoundation")
    except Exception:
        return "unknown"


def _record_path() -> Optional[str]:
    d = os.environ.get(modes.ENV_RECORD)
    if not d:
        return None
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"kit_{os.getpid()}.json")


def _write_record(final: bool) -> None:
    path = _STATE.get("record_path")
    if not path:
        return
    lev = {}
    census = _levers.census()
    for n in _STATE["levers"]:
        state, reason = _levers.status(n) if final else (("on", None) if _levers.engaged(n) else ("armed", None))
        lev[n] = {"state": state, "tier": _levers.LEVERS[n].tier, "counters": census.get(n, {})}
        if reason is not None:
            lev[n]["reason"] = reason
        if n in _levers.WHY_UNUSED:
            lev[n]["why"] = _levers.WHY_UNUSED[n]
    doc = {
        "schema": "complexa_opt.kit_record/1",
        "package_version": __version__,
        "pid": os.getpid(),
        "mode": _STATE["mode"],
        "tier": _STATE["tier"],
        "levers_requested": list(_STATE["levers"]),
        "levers": lev,
        "gpu": _STATE["gpu"],
        "proteinfoundation": _STATE["upstream"],
        "torch": _STATE["torch"],
        "trigger": _STATE["trigger"],
        "t_enable": _STATE["t_enable"],
        "final": final,
    }
    doc.update(_levers.counts())
    if final:
        doc["t_exit"] = round(time.time(), 3)
        doc["peak_alloc_gib"] = _peak_gib()
        # Optimizations skipped for a known reason, such as padded batches.
        doc["gated"] = sorted(n for n in lev if _levers.gated(n))
        # Optimizations that were expected to run but never did.
        doc["partial"] = sorted(n for n, v in lev.items() if v["state"] != "on" and n not in doc["gated"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def _peak_gib() -> Optional[float]:
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    except Exception:
        return None


def active_line() -> str:
    s = _STATE
    if not report.verbose():
        return core_report.line(PREFIX, "ACTIVE", ("mode", s["mode"]), ("gpu", s["gpu"]["label"]))
    return core_report.line(
        PREFIX,
        "ACTIVE",
        ("mode", s["mode"]),
        ("tier", s["tier"]),
        ("levers", ",".join(n for n in s["levers"] if not (_levers.gated(n) or n in _levers.WHY_UNUSED)) or "none"),
        ("proteinfoundation", s["upstream"]),
        ("torch", s["torch"]),
        ("gpu", s["gpu"]["label"]),
        ("gpu_class", s["gpu"]["class"]),
        ("pid", os.getpid()),
        ("trigger", s["trigger"]),
    )


def lever_lines() -> list:
    out = []
    census = _levers.census()
    for n in _STATE.get("levers", ()):
        c = census.get(n, {})
        pairs = [(k, c[k]) for k in sorted(c)]
        state, reason = _levers.status(n)
        out.append(
            core_report.lever_line(
                TAG,
                n,
                state,
                *pairs,
                reason=reason,
                impl="complexa_opt.levers",
                origin="kit",
                tier=_levers.LEVERS[n].tier,
            )
        )
    return out


def buckets() -> dict:
    """Sort the mode's optimizations into `on`, `gated` and `skipped` lists."""
    names = _STATE.get("levers", ())
    on = [n for n in names if _levers.engaged(n)]
    gated = [n for n in names if n not in on and _levers.gated(n)]
    return {"on": on, "gated": gated, "skipped": [n for n in names if n not in on and n not in gated]}


def tally_state(b: dict) -> str:
    """Return the run's overall state: `partial`, `gated` or `complete`."""
    return "partial" if b["skipped"] else ("gated" if b["gated"] else "complete")


def tally_line() -> str:
    c = _levers.counts()
    b = buckets()
    return core_report.line(
        PREFIX,
        "TALLY",
        ("pid", os.getpid()),
        ("mode", _STATE.get("mode")),
        ("state", tally_state(b)),
        ("predict_steps", c["predict_steps"]),
        ("forwards", c["forwards"]),
        ("levers_on", ",".join(b["on"]) or "none"),
        ("levers_skipped", ",".join(b["skipped"]) or "none"),
        ("peak_alloc_gib", _peak_gib()),
        ("levers_gated", ",".join(b["gated"]) or "none"),
    )


def _at_exit() -> None:
    try:
        for ln in lever_lines():
            report.emit_status(ln)
        report.emit_status(tally_line())
        unused = [n for n in _STATE["levers"] if not _levers.engaged(n)]
        # When a record is written, `design` reports unused optimizations itself.
        if unused and _levers.counts()["forwards"] and not _STATE["record_path"]:
            core_report.emit(f"{PREFIX} NOTE this run didn't use these optimizations: {', '.join(unused)}")
        if not _STATE["record_path"]:
            for n in filter(_levers.WHY_UNUSED.get, _STATE["levers"]):
                core_report.emit(report.unused_warning(n, _levers.WHY_UNUSED[n], partly=n not in unused))
        _write_record(final=True)
    except Exception as e:  # Never let a failed exit report crash a finished run.
        sys.stderr.write(f"{PREFIX} WARNING: couldn't write the final status report ({type(e).__name__}: {e})\n")


def enable(mode: Optional[str] = None, *, strict: bool = True, trigger: Optional[str] = None) -> dict:
    """Install the optimizations of `mode` and print the ACTIVE line.

    Raises ActivationError if the mode is unknown or enables nothing.
    """
    if _STATE.get("mode"):
        return dict(_STATE)  # Already active.
    try:
        m = modes.resolve(mode, environ={})
    except modes.ModeError as e:
        core_report.emit(core_report.not_active_line(TAG, str(e), head=f"mode={mode}"))
        raise ActivationError(str(e)) from None
    names = modes.levers_of(m)
    if not names:
        words = (
            f"mode {m} has no optimizations to enable. To run the original code, unset {modes.ENV_MODE} "
            f"or use 'design --mode {m}'"
        )
        core_report.emit(core_report.not_active_line(TAG, words, head=f"mode={m}"))
        raise ActivationError(words)
    import torch

    try:
        _levers.install(names)
    except _levers.LeverError as e:
        words = (
            f"mode {m} couldn't start, because an optimization failed to load ({e}). To run the original code, use "
            f"{modes.ESCAPE} or {modes.ENV_MODE}=off"
        )
        core_report.emit(core_report.not_active_line(TAG, words, head=f"mode={m}"))
        raise ActivationError(words) from None
    _STATE.update(
        mode=m,
        tier=modes.TIERS[m],
        levers=tuple(names),
        gpu=_gpu(),
        upstream=_upstream_version(),
        torch=torch.__version__,
        trigger=trigger or "none",
        t_enable=round(time.time(), 3),
        record_path=_record_path(),
        active=True,
    )
    core_report.emit(active_line())
    _write_record(final=False)
    import atexit

    atexit.register(_at_exit)
    return dict(_STATE)
