"""Format the status lines that the ColabFold kit prints to stderr."""

from __future__ import annotations

import atexit
import json
import os
import sys
from typing import Optional

from opt_core import report as _core_report


PREFIX = "[colabfold-opt]"
STOCK_PREFIX = "[colabfold-opt stock]"

ACTIVE_FMT = (
    "{prefix} ACTIVE mode={mode} levers={levers} tokens={tokens} queries={queries} colabfold={colabfold} "
    "alphafold_colabfold={alphafold_colabfold} jax={jax} key={key} gpu={gpu}"
)
DRY_RUN_FMT = (
    "{prefix} DRY-RUN mode={mode} levers={levers} tokens={tokens} queries={queries} "
    "colabfold={colabfold} alphafold_colabfold={alphafold_colabfold} jax={jax} key={key} gpu={gpu}"
)
NOT_ACTIVE_FMT = "{prefix} NOT ACTIVE: {reason}"
ABLATED = "ablated"  # Marks optimizations disabled by MODEL_OPT_LEVERS_OFF.
PARTIAL_EXIT_FMT = "{prefix} NOT ACTIVE: partial activation — {detail}; exit {code}"
# More kernel calls than expected fell back to upstream.
FALLBACK_EXCESS_FMT = (
    "{prefix} PARTIAL fallback_excess: {detail}; the calls that fell back used the original code; exit 0"
)
# An optimization in the mode can't run on this GPU.
LEVER_REFUSED_FMT = "{prefix} NOT ACTIVE: {detail}; exit {code} (--mode off runs the original ColabFold)"
IDLE_FMT = "{prefix} IDLE no_model_run={case} levers={levers} jobs={jobs}: {detail}; exit {code}"
IDLE_LEVERS = "not_applicable"
EXIT_NOT_ACTIVE = _core_report.EXIT_NOT_ACTIVE
OFF_FMT = "{prefix} NOT ACTIVE mode=off (stock: nothing applied)"
EXIT_FMT = "{prefix} EXIT _STATE {fields}"
EXIT_NONE_FMT = "{prefix} EXIT _STATE none: {module} was not imported in this process"
TAG = "colabfold-opt"
LEVER_VERB = _core_report.LEVER
STOCK_FMT = "{prefix} STOCK cli={cli} env_prefixes_absent={prefixes} kit_dirs={kit_dirs} proof={proof}"
FAILED_FMT = "{prefix} FAILED reason={reason} {detail}"

_TALLY = {"registered": False, "state": None, "module": None, "on_exit": None, "levers": {}}


def slug(s: Optional[str]) -> str:
    """Sanitize a value for a space-separated status line."""
    return "none" if not s else "".join(c if (c.isalnum() or c in ".+-|") else "_" for c in str(s).strip())


def _fields(rep: dict) -> dict:
    lo, hi = rep.get("tokens_min"), rep.get("tokens_max")
    return {
        "prefix": PREFIX,
        "mode": rep.get("mode"),
        "levers": ",".join(rep.get("levers_applied") or rep.get("levers") or []) or "none",
        "tokens": f"{lo}-{hi}" if lo is not None else "none",
        "queries": rep.get("queries") if rep.get("queries") is not None else "none",
        "colabfold": rep.get("colabfold_version"),
        "alphafold_colabfold": rep.get("alphafold_colabfold_version"),
        "jax": rep.get("jax_version"),
        "key": rep.get("key") or "none",
        "gpu": slug((rep.get("gpu") or {}).get("name")),
        "reason": rep.get("reason"),
    }


def activation_line(rep: dict, dry_run: bool = False) -> str:
    """Return the status line for an activation report."""
    tail = (" " + _core_report.kv(*rep["n_gpu_fields"])) if rep.get("n_gpu_fields") else ""
    if rep.get("levers_ablated"):
        tail += f" {ABLATED}=" + ",".join(rep["levers_ablated"])
    tail += (" notes=" + "; ".join(rep["notes"])) if rep.get("notes") else ""
    on = sorted(n for n, v in (rep.get("switches_not_wired") or {}).items() if v)
    if on:
        tail += " not_wired=" + ",".join(on)
    for n, w in (rep.get("lever_fallbacks") or {}).items():
        tail += f" {n}={w}"
    if rep.get("mode") == "off":
        return OFF_FMT.format(prefix=PREFIX)
    if dry_run:
        if rep.get("would_refuse"):
            tail += f" would_refuse={rep['would_refuse']!r}"
        return DRY_RUN_FMT.format(**_fields(rep)) + tail
    if rep.get("active"):
        return ACTIVE_FMT.format(**_fields(rep)) + tail
    return NOT_ACTIVE_FMT.format(prefix=PREFIX, reason=rep.get("reason"))


def partial_exit_line(detail: str) -> str:
    """Return the line for an activation where some optimizations never ran."""
    return PARTIAL_EXIT_FMT.format(prefix=PREFIX, detail=detail, code=EXIT_NOT_ACTIVE)


def idle_line(case: str, idle, jobs, detail: str, code: int = 0) -> str:
    """Return the line for a run in which colabfold_batch built no model."""
    names = list(idle or [])
    return IDLE_FMT.format(
        prefix=PREFIX,
        case=case,
        levers=(IDLE_LEVERS + ":" + ",".join(names)) if names else "none",
        jobs=jobs if jobs is not None else "none",
        detail=detail,
        code=code,
    )


def fallback_excess_line(detail: str) -> str:
    return FALLBACK_EXCESS_FMT.format(prefix=PREFIX, detail=detail)


def lever_fallback_detail(rep: dict) -> str:
    fb = rep.get("lever_fallbacks") or {}
    return (",".join(f"{n}={w}" for n, w in fb.items()) or "none") + ": this optimization cannot run on this GPU"


def lever_refused_line(rep: dict) -> str:
    """Return the error line for a mode with an optimization unsupported on this GPU."""
    return LEVER_REFUSED_FMT.format(prefix=PREFIX, detail=lever_fallback_detail(rep), code=EXIT_NOT_ACTIVE)


def stock_line(proof: dict) -> str:
    return STOCK_FMT.format(
        prefix=STOCK_PREFIX,
        cli=proof["cli"],
        prefixes=",".join(proof["prefixes"]),
        kit_dirs=",".join(proof["kit_dirs"]) or "none",
        proof="ok" if proof["ok"] else "FAILED",
    )


def failed_line(v: dict) -> str:
    return FAILED_FMT.format(prefix=PREFIX, reason=v.get("reason"), detail=v.get("detail") or "")


def exit_line(state: Optional[dict], module: str) -> str:
    """Return the EXIT line with the `af2_pallas_attn._STATE` counters as `k=v` pairs."""
    if state is None:
        return EXIT_NONE_FMT.format(prefix=PREFIX, module=module)
    return EXIT_FMT.format(prefix=PREFIX, fields=" ".join(f"{k}={v}" for k, v in state.items()))


def lever_line(name: str, state: str, reason: Optional[str] = None, **evidence) -> str:
    """Return the per-optimization status line printed at exit."""
    from . import registry as _registry

    lv = _registry.LEVERS.get(name)
    if state != "on" and not reason:
        reason = "none"
    return _core_report.lever_line(
        TAG,
        name,
        state,
        reason=reason,
        impl=lv.impl if lv else None,
        origin=lv.origin if lv else None,
        strategy=(lv.strategy or None) if lv else None,
        **evidence,
    )


def line(tag: str, **kv) -> str:
    return " ".join([PREFIX, tag] + [f"{k}={v}" for k, v in kv.items()])


def emit(text: str, stream=None) -> None:
    (stream or sys.stderr).write(text + "\n")
    (stream or sys.stderr).flush()


def print_activation(rep: dict, dry_run: bool = False) -> None:
    emit(activation_line(rep, dry_run))


def dump(rep: dict) -> str:
    return json.dumps(rep, indent=1, sort_keys=True, default=str)


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def _print_exit_tally() -> None:
    lines = []
    if _TALLY["module"] is not None:
        try:
            lines.append(exit_line(_TALLY["state"], _TALLY["module"]))
        except Exception as e:  # noqa: BLE001
            lines.append(f"{PREFIX} EXIT tally failed: {e!r}")
    for name, (state, reason, st) in _TALLY["levers"].items():
        try:
            st = st() if callable(st) else st
            if isinstance(st, str):
                lines.append(st)
                continue
            evidence = (
                {k: v for k, v in st.items() if k != "enabled"} if (state == "on" and isinstance(st, dict)) else {}
            )
            lines.append(lever_line(name, state, reason, **evidence))
        except Exception as e:  # noqa: BLE001
            lines.append(f"{PREFIX} {LEVER_VERB} name={name} tally failed: {e!r}")
    for text in lines if verbose() else ():
        try:
            emit(text)
        except Exception:  # noqa: BLE001
            pass
    if _TALLY["on_exit"]:
        try:
            _TALLY["on_exit"](_TALLY["state"])
        except Exception:  # noqa: BLE001
            pass


def register_exit_tally(
    state: Optional[dict], module: Optional[str], on_exit=None, levers: Optional[dict] = None
) -> None:
    """Print the EXIT and per-optimization lines once at interpreter exit, if verbose.

    Pass the live `_STATE` dict, not a copy, so that the final counters are reported.
    """
    _TALLY["state"], _TALLY["module"] = state, module
    _TALLY["levers"] = dict(levers or {})
    if on_exit is not None:
        _TALLY["on_exit"] = on_exit
    if _TALLY["registered"]:
        return
    _TALLY["registered"] = True
    atexit.register(_print_exit_tally)


def tally_registered() -> bool:
    return bool(_TALLY["registered"])


def reset_tally_for_tests() -> None:
    if _TALLY["registered"]:
        atexit.unregister(_print_exit_tally)
    _TALLY.update(registered=False, state=None, module=None, on_exit=None, levers={})
