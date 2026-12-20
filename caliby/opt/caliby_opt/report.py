"""Status lines that the Caliby kit prints."""

from __future__ import annotations

import atexit
import os
import sys
from typing import Dict, Optional

from opt_core import report as _core

from . import registry, stack

TAG = stack.TAG
PREFIX = _core.prefix(TAG)  # "[caliby-opt]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = (
    _core.EXIT_OK,
    _core.EXIT_FAIL,
    _core.EXIT_USAGE,
    _core.EXIT_NOT_ACTIVE,
)
DECLARED_GATES: Dict[str, tuple] = registry.declared_gates()  # Optimization -> skip reasons it may report.
_TALLY = {"registered": False, "mode": None, "tree_state": None, "lost": {}, "gates": {}, "exit_owned": False}


def lose(why: str, *levers: str) -> None:
    """Record optimizations that could not run."""
    if new := {lever: why for lever in levers if lever not in _TALLY["lost"]}:
        from opt_core import lost

        _TALLY["lost"].update(new)
        lost.go_on(PREFIX, _TALLY["mode"], new)


def repeat_warnings() -> None:
    if lost := sys.modules.get("opt_core.lost"):
        lost.repeat()


def words(values: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in values.items())


def in_use(rep: dict) -> dict:
    """Return the report's switches, without those that are idle on ensembles."""
    idle = ("CALIBY_X_SPARSE_EXACT", "CALIBY_X_BG_CIF", "CALIBY_X_CIF_WORKERS")
    return {k: v for k, v in rep["switches"].items() if k not in idle or rep.get("variant") != "ensemble32"}


def activation_line(rep: dict) -> str:
    if rep.get("would_refuse") or rep.get("reason"):
        return f"{PREFIX} NOT ACTIVE: {rep.get('reason')}"
    verbose = os.environ.get("MODEL_OPT_VERBOSE") == "1"
    if rep.get("mode") == "off":
        return f"{PREFIX} STOCK mode=off variant={rep.get('variant')}" + (" switches=none" if verbose else "")
    gpu = rep.get("gpu") or {}
    line = f"{PREFIX} ACTIVE mode={rep.get('mode')} variant={rep.get('variant')} gpu={gpu.get('name')}"
    if verbose:
        line += (
            f" sm={gpu.get('sm')} stack={rep.get('stack_key')}{target_gpu_part(rep)} switches={words(in_use(rep))}"
        )
    elif rep.get("target_gpu_note"):
        line += target_gpu_part(rep)
    return line + notes_part(rep)


def notes_part(rep: dict) -> str:
    notes = rep.get("notes") or []
    return (" notes=" + "; ".join(notes)) if notes else ""


def target_gpu_part(rep: dict) -> str:
    tg = rep.get("target_gpu")
    if not tg:
        return ""
    note = rep.get("target_gpu_note")
    return f" target_gpu={tg}" + (f" MISMATCH: {note}" if note else "")


def modules_not_active_line(done: dict, code: int) -> str:
    names = ", ".join(done.get("modules_wrong") or []) or "some modules"
    return (
        f'{PREFIX} NOT ACTIVE: Python did not load the '
        f'{"original" if done.get("modules_expected") == "stock" else "optimized"} version of {names}, so the outputs '
        f'may not match the selected mode. Exiting with code {code}.'
    )


def lever_gate_line(lever: str, reason: str, **evidence) -> str:
    """Format the status line for a skipped optimization."""
    if reason not in DECLARED_GATES.get(lever, ()):
        raise ValueError(
            f"Unknown reason for skipping {lever}: {reason!r}. Expected one of "
            f"{DECLARED_GATES.get(lever, ())} (see registry.py)."
        )
    impl = os.path.splitext(os.path.basename(registry.LEVERS[lever].file))[0]
    return _core.lever_line(TAG, lever, "skipped", reason=reason, impl=impl, origin="kit", **evidence)


def note_gate(lever: str, reason: str, **evidence) -> str:
    """Count a skipped optimization and return its status line, without affecting the exit code."""
    text = lever_gate_line(lever, reason, **evidence)
    per = _TALLY["gates"].setdefault(lever, {})
    per[reason] = per.get(reason, 0) + 1
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        say(text)
    return text


def check_line(rep: dict) -> str:
    verdict = "cannot run: " + str(rep.get("reason")) if rep.get("would_refuse") else "ready to run"
    return (
        f"{PREFIX} CHECK mode={rep.get('mode')} variant={rep.get('variant')} "
        f"gpu={(rep.get('gpu') or {}).get('name')} stack={rep.get('stack_key')} "
        f"compiler={rep.get('compiler')}{target_gpu_part(rep)}{notes_part(rep)} -> {verdict}"
    )


FRESH = "\n"  # Start status lines on a new line so pending progress-bar output never prefixes them.


def fresh(line: str) -> str:
    return FRESH + line


def say(line: str) -> None:
    sys.stderr.write(fresh(line) + "\n")
    sys.stderr.flush()


def register_exit_tally(mode: Optional[str], tree_state: Optional[str] = None) -> None:
    if _TALLY["registered"]:
        return
    _TALLY["registered"], _TALLY["mode"], _TALLY["tree_state"] = True, mode, tree_state
    atexit.register(_exit_gate)  # Register first so this check runs after the exit summary, since atexit is LIFO.
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _core.register_exit_tally(TAG, exit_tally_line_fresh)


def exit_owned() -> None:
    """Mark that the caller sets the exit code, which disables `_exit_gate`."""
    _TALLY["exit_owned"] = True


ENV_ROUTE_REMEDY = f' To run the original Caliby, set {stack.ENV_MODE}=off.'


def _exit_gate() -> None:
    """Exit with `EXIT_NOT_ACTIVE` if the loaded modules don't match the selected mode.

    The forced exit skips atexit hooks that were registered before activation.
    """
    if _TALLY["exit_owned"] or not _TALLY["registered"]:
        return
    from . import activate

    repeat_warnings()
    done = activate.completion()
    if activate.modules_wrong(done):
        say(modules_not_active_line(done, EXIT_NOT_ACTIVE) + ENV_ROUTE_REMEDY)
        _core.forced_exit(EXIT_NOT_ACTIVE)


def lcp_state() -> str:
    mod = sys.modules.get("chroma.layers.complexity")
    if mod is None:
        return "not_loaded"
    reason = getattr(mod, "_X_LCP_DISABLED_REASON", "n/a")
    if reason == "n/a":
        return "stock_module"  # Upstream's module lacks this attribute.
    return "available" if reason is None else f"disabled({reason!r})"


def multiseq_state() -> str:
    mod = sys.modules.get("caliby.model.seq_denoiser.denoisers.seq_design.potts")
    if mod is None:
        return "not_loaded"
    if not hasattr(mod, "sample_potts_multiseq"):
        return "stock_module"
    from . import multiseq

    return multiseq.census_word()


def cif_writers_state() -> str:
    mod = sys.modules.get("caliby.eval.eval_utils.seq_des_utils")
    if mod is None:
        return "not_loaded"
    if not hasattr(mod, "_x_write_cifs"):
        return "stock_module"
    from . import bg_writers

    return bg_writers.census_word()


def partial_part() -> str:
    from . import activate

    done = activate.completion()
    return f"partial={','.join(done['levers_fallback']) or 'none'}"


def exit_tree_state() -> str:
    if not _TALLY["registered"]:
        return "unknown"
    from . import overlay

    return overlay.exit_state(_TALLY["mode"])


def exit_tally_line(pid: Optional[int] = None) -> str:
    pid = os.getpid() if pid is None else pid
    loaded = stack.lever_modules_loaded()
    sw = stack.kit_switches_in()
    tree_state = exit_tree_state()
    if not loaded:
        return (
            f"{PREFIX} EXIT pid={pid} mode={_TALLY['mode']} tree={tree_state} touched_modules_loaded=0 "
            f"{partial_part()} switches={' '.join(f'{k}={v}' for k, v in sw.items()) or 'none'}"
        )
    return (
        f"{PREFIX} EXIT pid={pid} mode={_TALLY['mode']} tree={tree_state} touched_modules_loaded={len(loaded)} "
        f"lcp_kernel={lcp_state()} multiseq={multiseq_state()} cif_writers={cif_writers_state()} {partial_part()} "
        f"switches={' '.join(f'{k}={v}' for k, v in sw.items()) or 'none'}"
    )


def exit_tally_line_fresh() -> str:
    return fresh(exit_tally_line())


def tally() -> Dict[str, object]:
    return {
        "mode": _TALLY["mode"],
        "tree_state": exit_tree_state(),
        "touched_modules_loaded": stack.lever_modules_loaded(),
        "lcp_kernel": lcp_state(),
        "multiseq": multiseq_state(),
        "cif_writers": cif_writers_state(),
        "lost": dict(_TALLY["lost"]),
        "gates": {k: dict(v) for k, v in _TALLY["gates"].items()},
        "switches": stack.kit_switches_in(),
    }
