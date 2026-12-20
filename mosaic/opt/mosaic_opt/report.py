"""Format mosaic_opt's stderr lines: activation status, relayed driver output and exit summary."""

from __future__ import annotations

import functools
import os
import re
import sys
from typing import Callable, List, Optional

from opt_core.report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE  # noqa: F401
from opt_core.report import PARTIAL_ALLOWED, PARTIAL_REFUSED, join as _join
from opt_core.report import register_exit_tally as _core_register_exit_tally

from . import TAG

PREFIX = f"[{TAG}]"
PARTIAL_HEAD = "NOT ACTIVE: partial activation — "
PARTIAL_TAIL = "(--allow-partial records and proceeds)"
ALLOWED_HEAD = "PARTIAL allowed: "
ALLOWED_TAIL = "(--allow-partial, recorded)"
_TALLY: dict = {"fn": None}


def gpu_label(gpu) -> str:
    """Format a GPU's name, SM version and memory size."""
    if isinstance(gpu, dict):
        name = gpu.get("name")
        sm = gpu.get("sm")
        mem = gpu.get("memory_mib")
        if not name:
            return "none"
        inner = ",".join(x for x in (sm or "", f"{mem}MiB" if mem else "") if x)
        return f"{name}({inner})" if inner else str(name)
    return str(gpu) if gpu else "none"


def _versions(rep: dict) -> str:
    up = rep.get("upstream") or {}
    return f"jax={up.get('jax')} cuda12-plugin={up.get('jax-cuda12-plugin')} mosaic={up.get('mosaic')}"


def _p1(rep: dict) -> str:
    """Format the `p1=` field: autotune state and compilation cache directory."""
    p1 = rep.get("p1") or {}
    if not p1.get("cache_dir"):
        why = p1.get("aside") or (rep.get("levers_aside") or {}).get("P1")
        return f"p1=none({str(why).replace(' ', '_')})" if why else "p1=none"
    return f"p1={p1.get('autotune') or '?'}:{p1.get('cache_dir')}"


def _levers_off(rep: dict) -> str:
    off = rep.get("levers_off") or []
    return f" levers_off={_join(off)}" if off else ""


def _fast(rep: dict) -> str:
    fc = rep.get("kit_install")
    if not fc:
        return ""
    from .stack import installed_fast_label

    return f" mosaic.fast={installed_fast_label(fc)}"


def partial_field(rep: dict | None) -> str:
    """Return the ` partial=...` field, or an empty string."""
    rep = rep or {}
    levers = partial_levers(rep)
    if not levers:
        return ""
    s = f" partial={_join(levers)}"
    if rep.get("levers_unavailable"):
        s += f" (not applied on this route: {rep.get('unavailable_reason') or 'no reason recorded'})"
    elif rep.get("levers_fallback"):
        s += " (results.json does not confirm that they ran)"
    if rep.get("allow_partial"):
        s += " allow_partial=1"
    return s


def activation_line(rep: dict | None) -> str:
    rep = rep or {}
    mode = rep.get("mode")
    head = f"mode={mode} route={rep.get('route') or 'none'}"
    if rep.get("active") and not verbose():
        return (
            f"{PREFIX} ACTIVE mode={mode}{_levers_off(rep)} gpu={gpu_label(rep.get('gpu'))}"
            + partial_field(rep)
            + _notes(rep)
        )
    if rep.get("active"):
        line = (
            f"{PREFIX} ACTIVE {head} row={rep.get('row_line') or 'none'} "
            f"levers={_join(rep.get('levers_applied'))}{_levers_off(rep)} "
            f"unavailable={_join(rep.get('levers_unavailable'))} {_p1(rep)} {_versions(rep)} "
            f"gpu={gpu_label(rep.get('gpu'))}"
        )
        return line + partial_field(rep) + _fast(rep) + _notes(rep)
    reason = rep.get("reason") or "no reason given by mosaic_opt.enable()"
    if rep.get("dry_run") and rep.get("row_line"):
        tg = rep.get("target_gpu")
        st = rep.get("shape") or {}
        shape = f" shape={st.get('key')}({st.get('tokens')} tokens)" if st.get("key") else ""
        feats = (
            f" features={'present' if (rep.get('features') or {}).get('present') else 'absent'}"
            if rep.get("route") == "driver" and rep.get("mode") != "off"
            else ""
        )
        return (
            f"{PREFIX} DRY-RUN {head} row={rep.get('row_line')}{shape} "
            f"levers={_join(rep.get('levers_planned'))}{_levers_off(rep)} {_p1(rep)}{feats} "
            f"{_versions(rep)} gpu={gpu_label(rep.get('gpu'))}"
            + (f" target_gpu={tg}" if tg else "")
            + f" env_vars={len(rep.get('env') or {})}"
            + partial_field(rep)
            + _fast(rep)
            + (f" would_refuse={rep['would_refuse']!r}" if rep.get("would_refuse") else "")
            + _notes(rep)
        )
    return f"{PREFIX} NOT ACTIVE: {reason}" + (f" ({head})" if mode else "")


def _notes(rep: dict) -> str:
    """Return the ` notes=...` field, or an empty string."""
    return (" notes=" + "; ".join(str(n) for n in rep["notes"])) if rep.get("notes") else ""


@functools.cache
def warn_slower(lever: str, why: str = "doesn't have a working kernel for this GPU and this version of jax") -> None:
    log(f"{PREFIX} WARNING: {lever} {why}, so this run may be slower and need more memory.")


def warn_unrepeatable(why: str) -> None:
    log(f"{PREFIX} WARNING: mode exact can't use its cache ({why}), so runs may not repeat exactly.")


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def log(line: str) -> str:
    if verbose() or not re.match(
        r"(\[.*?\] )?(LEVER|RUN|SETTINGS|PHASE|PEAK|TRANSITION|HALFPAIR|stock subprocess:|\[run\] kit_modules|\[run\] \S+: tokens) ",
        line,
    ):
        print(line, file=sys.stderr, flush=True)
    return line


ENV_ALLOW_PARTIAL = "MOSAIC_OPT_ALLOW_PARTIAL"  # Read only by in-process activation, not by the CLI.


def allow_partial_env(environ: Optional[dict] = None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get(ENV_ALLOW_PARTIAL) or "").strip().lower() in ("1", "true", "yes", "on")


def partial_levers(rep: Optional[dict]) -> List[str]:
    """Return the optimizations that are marked unavailable or not recorded in results.json."""
    rep = rep or {}
    if not rep.get("partial"):
        return []
    return list(rep.get("levers_fallback") or rep.get("levers_unavailable") or [])


def allow_partial(flag: bool = False) -> bool:
    return bool(flag)


def partial_detail(rep: dict, what: str) -> str:
    levers = ",".join(partial_levers(rep))
    if rep.get("levers_unavailable") and not rep.get("levers_fallback"):
        return f"{levers} can't run on this machine ({rep.get('unavailable_reason') or 'not applied'})"
    return f"results.json does not confirm that {levers} ran ({what})"


def exit_for(rc: int, failed: bool, rep: dict, allowed: bool, what: str = "design") -> int:
    """Return the exit code and print the partial-activation message if needed."""
    rep["allow_partial"] = bool(allowed)
    if failed or rc != 0:
        return EXIT_FAIL
    if partial_levers(rep):
        log(partial_verdict_line(partial_detail(rep, what), allowed, EXIT_NOT_ACTIVE))
        if not allowed:
            return EXIT_NOT_ACTIVE
    return EXIT_OK


def partial_verdict_line(detail: str, allowed: bool, exit_code: int = EXIT_NOT_ACTIVE) -> str:
    if allowed:
        return PARTIAL_ALLOWED.format(prefix=PREFIX, detail=detail)
    return PARTIAL_REFUSED.format(prefix=PREFIX, detail=detail, exit_code=exit_code)


def log_activation(rep: dict) -> None:
    log(activation_line(rep))


DRIVER_LINE_PREFIXES = ("[run]", "PEAK ", "INPUT ")  # Driver lines starting with these get PREFIX prepended.


def run_line(text: str) -> str:
    return f"{PREFIX} {text.strip()}"


def relay(text: str) -> str:
    return run_line(text) if text.startswith(DRIVER_LINE_PREFIXES) else text


def forced_field(rep: dict | None) -> str:
    return f" forced={rep['forced']}" if (rep or {}).get("forced") else ""


def done_line(
    mode: str, run: dict, out_dir: str, rc: int, rep: dict | None = None, incomplete: str | None = None
) -> str:
    sums = (
        f"loss_traj_sha256={str(run.get('loss_traj_sha256'))[:16]} best2={run.get('best2_sha16')} " if verbose() else ""
    )
    return (
        f"{PREFIX} DONE mode={mode} rc={rc} {sums}"
        f"seq={run.get('seq_stage2_x')} iptm={run.get('refold_iptm')}"
        + partial_field(rep)
        + forced_field(rep)
        + (f" incomplete={incomplete}" if incomplete else "")
        + f" out={out_dir}"
    )


def tally_line(
    mode: Optional[str],
    route: Optional[str],
    cache_dir: Optional[str],
    autotune: Optional[str] = None,
    via: Optional[str] = None,
    why_none: Optional[str] = None,
) -> str:
    """Format the exit summary line: mode, `route` and compilation cache statistics."""
    from opt_core.jax_design import pcc
    from opt_core.report import kv

    if not cache_dir:
        if mode in (None, "off"):
            return f"{PREFIX} EXIT pid={os.getpid()} no optimizations applied in this process " + kv(
                **pcc.evidence_fields(None)
            )
        why = f"P1 is not used: {why_none}" if why_none else "P1 not applied in this process"
        return (
            f"{PREFIX} EXIT pid={os.getpid()} mode={mode} route={route} p1=none ({why}; for the other "
            "optimizations, see the LEVER lines) " + kv(**pcc.evidence_fields(None))
        )
    phase = (
        autotune
        if autotune in ("load", "dump", "off")
        else ("load" if os.path.isfile(pcc.autotune_file_of(cache_dir)) else "dump")
    )
    record = {
        "cache_dir": cache_dir,
        "autotune": phase,
        "applied_via": via or ("exports" if route == "driver" else None),
    }
    return f"{PREFIX} EXIT pid={os.getpid()} mode={mode} route={route} P1 " + kv(**pcc.evidence_fields(record))


def register_exit_tally(fn: Callable[[], str]) -> None:
    """When MODEL_OPT_VERBOSE=1, print `fn()` at interpreter exit.

    The last registered `fn` is used.
    """
    _TALLY["fn"] = fn
    if verbose():
        _core_register_exit_tally(TAG, _compose_tally)


def _compose_tally() -> str:
    fn = _TALLY["fn"]
    return fn() if fn is not None else tally_line(None, None, None)
