"""Manifest shared between `pred` and the model process it launches.

The model process writes it to the launch's work directory, and `pred` reads it to decide the exit
code. The check for finished jobs follows colabfold's batch.py:1405-1412.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import zipfile
from pathlib import Path
from typing import Optional

from opt_core import manifest as _core_manifest
from opt_core.gates import sha256_file

from . import modes as _modes, registry as _registry, report as _report

ENV_LAUNCH_ID = _modes.ENV + "_LAUNCH_ID"  # Set by `pred`. Manifests from other launches are ignored.
ENV_WORK_DIR = _modes.ENV + "_WORK_DIR"  # Set by `pred`. No manifest is written without it.

FILENAME = "opt_manifest.json"


def path(out_dir: str) -> str:
    return os.path.join(out_dir, FILENAME)


def work_dir(environ: Optional[dict] = None) -> Optional[str]:
    v = (os.environ if environ is None else environ).get(ENV_WORK_DIR)
    return v or None


def read(out_dir_or_path: str) -> dict:
    p = out_dir_or_path if out_dir_or_path.endswith(".json") else path(out_dir_or_path)
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _dump(p: str, man: dict) -> str:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, p)
    return p


def build(report: Optional[dict], **extra) -> dict:
    rep = report or {}
    man = {
        "model": "colabfold",
        "package": "colabfold_opt",
        "package_version": rep.get("package_version"),
        "mode": rep.get("mode"),
        "active": bool(rep.get("active")),
        "reason": rep.get("reason"),
        "levers_applied": rep.get("levers_applied"),
        "levers_unavailable": rep.get("levers_unavailable"),
        "partial": list(rep.get("partial") or []),
        "tokens_min": rep.get("tokens_min"),
        "tokens_max": rep.get("tokens_max"),
        "queries": rep.get("queries"),
        "route": rep.get("route"),
        "key": rep.get("key"),
        "stack_key": rep.get("stack_key"),
        "gpu": rep.get("gpu"),
        "colabfold_version": rep.get("colabfold_version"),
        "alphafold_colabfold_version": rep.get("alphafold_colabfold_version"),
        "jax_version": rep.get("jax_version"),
        "python": platform.python_version(),
        "kit_env": rep.get("kit_env"),
        "kit_state_at_activation": rep.get("kit_state"),
        "activation_report": rep,
        "launch_id": os.environ.get(ENV_LAUNCH_ID),
        "no_model_run": rep.get("no_model_run"),
        "core": _core_manifest.core_block(),
    }
    if rep.get("lever_fallbacks"):
        man["lever_fallbacks"] = dict(rep["lever_fallbacks"])
    man.update(extra)
    return man


def write(result_dir: str, report: Optional[dict], **extra) -> str:
    """Write the manifest, preserving selected fields from an existing one."""
    p = path(result_dir)
    old = {}
    if os.path.isfile(p):
        try:
            old = read(p)
        except (OSError, ValueError):
            old = {}
    man = build(report, **extra)
    for k in (
        "kit_state_exit", "lever_states_exit", "command", "argv", "exit_code", "settings", "stock_proof", "outputs",
        "inputs", "verdict", "idle",
    ):
        if k in old and k not in man:
            man[k] = old[k]
    if man.get("launch_id") is None and old.get("launch_id"):
        man["launch_id"] = old["launch_id"]
    return _dump(p, man)


def lever_state_exit(man: dict, lever: str) -> Optional[dict]:
    """Return an optimization's counters as recorded at exit, or None."""
    states = man.get("lever_states_exit") or {}
    st = states.get(lever)
    if st is None and lever == _modes.LEVER:
        st = man.get("kit_state_exit")
    return st if isinstance(st, dict) else None


def partial_levers(man: dict) -> list:
    """Return applied optimizations that unexpectedly handled no calls."""
    if no_model_case(man) is not None or (man.get("activation_report") or {}).get("edited_layers"):
        return []
    return _unserved(man)


def idle_levers(man: dict) -> list:
    """Return unused optimizations when the run built no model."""
    if no_model_case(man) is None:
        return []
    return _unserved(man)


def _unserved(man: dict) -> list:
    rep = man.get("activation_report") or {}
    if not rep.get("active"):
        return []
    out = []
    for name in list(rep.get("levers_applied") or rep.get("levers") or []):
        st = lever_state_exit(man, name)
        calls = st.get("calls") if isinstance(st, dict) else None
        if (
            not (isinstance(calls, int) and calls >= 1)
            and stepped_aside_rule(st) is None
            and superseded_by(man, name) is None
        ):
            out.append(name)
    return out


def superseded_by(man: dict, name: str) -> Optional[str]:
    """Return "<opt>:<calls>" for optimizations that took over all of `name`'s calls, else None."""
    st = lever_state_exit(man, name)
    if not isinstance(st, dict):
        return None
    calls = st.get("calls")
    if not (isinstance(calls, int) and calls == 0):
        return None
    rep = man.get("activation_report") or {}
    applied = list(rep.get("levers_applied") or rep.get("levers") or [])
    out = []
    for over, under in _modes.SUPERSEDES.items():
        if name in under and over in applied:
            so = lever_state_exit(man, over)
            n = so.get("calls") if isinstance(so, dict) else None
            if isinstance(n, int) and n >= 1:
                out.append(f"{over}:{n}")
    return ",".join(out) if out else None


def superseded_calls(man: dict, name: str) -> int:
    rep = man.get("activation_report") or {}
    applied = list(rep.get("levers_applied") or rep.get("levers") or [])
    total = 0
    for over, under in _modes.SUPERSEDES.items():
        if name in under and over in applied:
            so = lever_state_exit(man, over)
            n = so.get("calls") if isinstance(so, dict) else None
            if isinstance(n, int) and n >= 1:
                total += n
    return total


def superseded(man: dict) -> dict:
    rep = man.get("activation_report") or {}
    if not rep.get("active"):
        return {}
    out = {}
    for name in list(rep.get("levers_applied") or rep.get("levers") or []):
        word = superseded_by(man, name)
        if word is not None:
            out[name] = word
    return out


def stepped_aside_rule(st: Optional[dict]) -> Optional[str]:
    """Return the fallback reasons if every call fell back by design, else None."""
    if not isinstance(st, dict):
        return None
    calls, fallbacks, by = st.get("calls"), st.get("fallbacks"), st.get("fallback_by")
    if not (
        isinstance(calls, int)
        and calls == 0
        and isinstance(fallbacks, int)
        and fallbacks >= 1
        and isinstance(by, str)
        and by
    ):
        return None
    rules, total = [], 0
    for tok in by.split(","):
        rule, _sep, count = tok.partition(":")
        if rule not in _registry.STEP_ASIDE_RULES:
            return None
        try:
            total += int(count)
        except ValueError:
            return None
        rules.append(rule)
    return ",".join(rules) if rules and total == fallbacks else None


def stepped_aside(man: dict) -> dict:
    rep = man.get("activation_report") or {}
    if not rep.get("active"):
        return {}
    out = {}
    for name in list(rep.get("levers_applied") or rep.get("levers") or []):
        rule = stepped_aside_rule(lever_state_exit(man, name))
        if rule is not None:
            out[name] = rule
    return out


def fallback_census(state: Optional[dict], superseded_calls: int = 0) -> Optional[dict]:
    if not isinstance(state, dict):
        return None
    calls, fallbacks = state.get("calls"), state.get("fallbacks")
    if not (isinstance(calls, int) and isinstance(fallbacks, int)):
        return None
    n = calls + int(superseded_calls or 0) + fallbacks
    share = (fallbacks / n) if n > 0 else None
    return {
        "calls": calls,
        "fallbacks": fallbacks,
        "superseded_calls": int(superseded_calls or 0),
        "share": share,
        "max_share": _registry.FALLBACK_MAX_SHARE,
        "within": (share <= _registry.FALLBACK_MAX_SHARE) if share is not None else None,
        "classes": list(_registry.FALLBACK_CLASSES),
    }


def excess_fallbacks(man: dict) -> list:
    """Return ["AF_PALLAS_ATTN"] if its fallback share exceeds `FALLBACK_MAX_SHARE`, else []."""
    rep = man.get("activation_report") or {}
    census = fallback_census(lever_state_exit(man, _modes.LEVER), superseded_calls(man, _modes.LEVER))
    applied = list(rep.get("levers_applied") or rep.get("levers") or [])
    if rep.get("active") and _modes.LEVER in applied and census is not None and census["within"] is False:
        return [_modes.LEVER]
    return []


def fallback_detail(levers: list, census: Optional[dict]) -> str:
    c = census or {}
    share = c.get("share")
    return (
        (
            f"{','.join(levers)}: EXIT calls={c.get('calls')} fallbacks={c.get('fallbacks')} share={share:.3f} above "
            f"{c.get('max_share')} (more attention calls fell back than expected. Normally only these do: "
            f"{'; '.join(c.get('classes') or [])})"
        )
        if share is not None
        else f"{','.join(levers)}: no attention calls were recorded"
    )


def record_exit(result_dir: str, state: Optional[dict], lever_states: Optional[dict] = None) -> Optional[str]:
    """Record final optimization counters and derived states in the manifest at exit."""
    p = path(result_dir)
    if not os.path.isfile(p):
        return None
    man = read(p)
    man["kit_state_exit"] = dict(state) if state is not None else None
    man["lever_states_exit"] = {n: (dict(s) if isinstance(s, dict) else None) for n, s in (lever_states or {}).items()}
    man["fallback_census"] = fallback_census(state, superseded_calls(man, _modes.LEVER))
    man["partial"] = partial_levers(man)
    man["idle"] = idle_levers(man)
    man["stepped_aside"] = stepped_aside(man)
    man["superseded"] = superseded(man)
    man["fallback_excess"] = excess_fallbacks(man)
    return _dump(p, man)


def listing(result_dir: str, exclude=()) -> list:
    out = []
    for dp, _dirs, fns in os.walk(result_dir):
        for f in fns:
            rel = os.path.relpath(os.path.join(dp, f), result_dir)
            if rel in exclude:
                continue
            with contextlib.suppress(OSError):  # Another run may rename a file while the directory is being walked.
                out.append(
                    {
                        "file": rel,
                        "bytes": os.path.getsize(os.path.join(dp, f)),
                        "sha256": sha256_file(os.path.join(dp, f)),
                    }
                )
    return sorted(out, key=lambda e: e["file"])


DONE_SUFFIX = ".done.txt"  # Per-job completion marker written by colabfold.
ZIP_SUFFIX = ".result.zip"  # Per-job archive that replaces the marker under --zip.
COMPLETION_SUFFIXES = (ZIP_SUFFIX, DONE_SUFFIX)

NUM_MODELS_0 = "num_models_0"  # No model requested, as with --msa-only.
ALL_JOBS_DONE = "all_jobs_done"
AF3_JSON = "af3_json"
NO_MODEL_RUN_CASES = (NUM_MODELS_0, ALL_JOBS_DONE, AF3_JSON)


def done_marker(result_dir: str, item_id: str) -> str:
    return os.path.join(result_dir, item_id + DONE_SUFFIX)


def _archive(result_dir: str, item_id: str) -> Path:
    """Return the job's zip file.

    ColabFold cuts the name at its last dot, so `a.1` and `a.2` share one.
    """
    return Path(result_dir, item_id).absolute().with_suffix(ZIP_SUFFIX)


def _artefacts(result_dir: str, item_id: str) -> dict:
    paths = {
        ZIP_SUFFIX: "" if _archive_taken(result_dir, item_id) else _archive(result_dir, item_id),
        DONE_SUFFIX: done_marker(result_dir, item_id),
    }
    return {suffix: paths[suffix] for suffix in COMPLETION_SUFFIXES if os.path.isfile(paths[suffix])}


def _archive_taken(result_dir: str, item_id: str) -> bool:
    """Return whether another job owns this zip."""
    path = _archive(result_dir, item_id)
    with contextlib.suppress(OSError, zipfile.BadZipFile), zipfile.ZipFile(path) as archive:
        held = [name[:-4] for name in archive.namelist() if name.endswith(".a3m") and "/" not in name]
        return item_id not in held and any(_archive(result_dir, job) == path for job in held)
    return False


def completion(result_dir: Optional[str], item_id: str) -> Optional[str]:
    """Return "result.zip" or "done.txt" if job `item_id` finished, else None."""
    if not result_dir:
        return None
    return next((suffix[1:] for suffix in _artefacts(result_dir, item_id)), None)


def no_model_run(
    num_models, item_ids, result_dir: Optional[str], keep_existing: bool = True, af3_json: bool = False
) -> Optional[str]:
    """Return the reason colabfold_batch will build no model, or None."""
    if af3_json:
        return AF3_JSON
    try:
        n = int(num_models)
    except (TypeError, ValueError):
        n = None
    if n == 0:
        return NUM_MODELS_0
    ids = list(item_ids or [])
    if keep_existing and ids and result_dir and all(completion(result_dir, i) is not None for i in ids):
        return ALL_JOBS_DONE
    return None


def no_model_case(man: Optional[dict]) -> Optional[str]:
    man = man or {}
    word = man.get("no_model_run") or (man.get("activation_report") or {}).get("no_model_run")
    return word if word in NO_MODEL_RUN_CASES else None


def no_model_detail(
    case: str, how: Optional[str] = None, done: Optional[dict] = None, idle: Optional[list] = None
) -> str:
    if case == NUM_MODELS_0:
        text = (
            f"only MSAs and input features were requested ({how or '--num-models 0'}), so no structures or "
            f"{DONE_SUFFIX[1:]} files were written"
        )
    elif case == ALL_JOBS_DONE:
        done = dict(done or {})
        shown = ", ".join(f"{i}.{a}" for i, a in list(done.items())[:3]) + (
            f", … (+{len(done) - 3})" if len(done) > 3 else ""
        )
        text = (
            f"all jobs already have results ({len(done)}/{len(done)}: {shown}), so nothing was predicted. "
            "To run them again, use --overwrite-existing-results"
        )
    elif case == AF3_JSON:
        text = "colabfold_batch only wrote the AlphaFold 3 input JSON (--af3-json), so no optimizations were applied"
    else:
        text = str(case)
    if idle:
        text += ". The optimizations were not needed"
    return text


def verdict(
    manifest_dir: str,
    mode: str,
    item_ids,
    child_rc: int,
    launch_id: Optional[str] = None,
    n_gpu: int = 1,
    result_dir: Optional[str] = None,
    no_model_run: Optional[str] = None,
    no_model_how: Optional[str] = None,
    done_before: Optional[dict] = None,
    overwritten: Optional[dict] = None,
) -> dict:
    """Decide `pred`'s exit code from the manifest and completion markers.

    colabfold's run() swallows per-query failures, so the child's exit code is not enough.
    """
    man = {}
    p = path(manifest_dir)
    if os.path.isfile(p):
        try:
            man = read(p)
        except (OSError, ValueError):
            man = {}
    if mode != "off" and launch_id is not None and man.get("launch_id") != launch_id:
        man = {}  # Ignore a manifest written by another launch.
    rep = man.get("activation_report") or {}
    exit_state = man.get("kit_state_exit") or {}
    calls = exit_state.get("calls") if isinstance(exit_state, dict) else None
    case = (no_model_case(man) if mode != "off" else None) or (
        no_model_run if no_model_run in NO_MODEL_RUN_CASES else None
    )
    if case is not None and man and no_model_case(man) is None:
        # partial_levers and idle_levers read the no-model case from the manifest, so record it here.
        man = dict(man, no_model_run=case)
    item_ids = list(item_ids or [])
    done = {i: completion(result_dir, i) for i in item_ids}
    if overwritten is not None:  # Count only results that this run wrote.
        done = {
            i: next((a for a, t in now.items() if t != overwritten.get(i, {}).get(a)), None)
            for i, now in stamps(result_dir, item_ids).items()
        }
    # No completion marker is written when no model was requested.
    missing = [] if case in (NUM_MODELS_0, AF3_JSON) else [i for i in item_ids if done[i] is None]
    partial = partial_levers(man) if mode != "off" else []
    idle = idle_levers(man) if mode != "off" else []
    aside = stepped_aside(man) if mode != "off" else {}
    sup = superseded(man) if mode != "off" else {}
    excess = excess_fallbacks(man) if mode != "off" else []
    census = fallback_census(exit_state, superseded_calls(man, _modes.LEVER)) if exit_state else None
    fallbacks = dict(rep.get("lever_fallbacks") or {}) if (mode != "off" and rep) else {}
    active_p = ngpu_active(man) if rep else None
    v = {
        "ok": False,
        "rc": 1,
        "reason": None,
        "detail": "",
        "missing": missing,
        "active": rep.get("active"),
        "calls": calls,
        "child_rc": child_rc,
        "launch_id": launch_id,
        "partial": partial,
        "idle": idle,
        "no_model_run": case,
        "completion": done,
        "stepped_aside": aside,
        "superseded": sup,
        "fallback_excess": excess,
        "lever_fallbacks": fallbacks,
        "fallback_census": census,
        "exit_by": "verdict",
        "n_gpu_requested": int(n_gpu),
        "n_gpu_active": active_p,
    }
    if child_rc == _report.EXIT_NOT_ACTIVE:
        v["exit_by"] = "model_process"
        if fallbacks:
            v.update(rc=_report.EXIT_NOT_ACTIVE, reason="lever_fallback", detail=_report.lever_fallback_detail(rep))
        elif partial:
            v.update(rc=_report.EXIT_NOT_ACTIVE, reason="kernel_not_engaged", detail=engaged_detail(partial, man))
        else:
            v.update(
                rc=_report.EXIT_NOT_ACTIVE,
                reason="not_active",
                detail="the mode could not be activated in colabfold_batch (see the NOT ACTIVE line above)",
            )
    elif child_rc != 0:
        v.update(reason="model_process_failed", detail=f"rc={child_rc}")
    elif mode != "off" and not rep and case != AF3_JSON:  # --af3-json returns before run(), so the hook never fires.
        v.update(
            rc=_report.EXIT_NOT_ACTIVE,
            reason="hook_never_fired",
            detail=(
                "colabfold_batch finished without activating the optimizations. Make sure that colabfold_opt is "
                "installed (bash run.sh install)"
            ),
        )
    elif mode != "off" and rep.get("active") and active_p != int(n_gpu) and not rep.get("one_gpu_because"):
        # Reject runs whose GPU count differs from the requested one.
        v.update(
            rc=_report.EXIT_NOT_ACTIVE,
            reason="n_gpu_mismatch",
            detail=f"n_gpu_mismatch requested={int(n_gpu)} active={active_p}",
        )
    elif fallbacks:
        v.update(rc=_report.EXIT_NOT_ACTIVE, reason="lever_fallback", detail=_report.lever_fallback_detail(rep))
    elif taken := [i for i in missing if result_dir and _archive_taken(result_dir, i)]:
        v.update(
            reason="missing_outputs",
            detail=(
                f"No result for {len(missing)} of {len(item_ids)} inputs: {','.join(missing)}. colabfold_batch names "
                f"each zip file after the input's name up to the last dot, so the name for {','.join(taken)} is "
                "already used by another input. Rename these inputs and run the command again."
            ),
        )
    elif missing:
        v.update(
            reason="missing_outputs",
            detail=(
                f"No result{' from this run' * (overwritten is not None)} for {len(missing)} of {len(item_ids)} "
                f"inputs: {','.join(missing)}. See the 'Could not' lines above"
            ),
        )
    elif partial and not only_slower(partial, man):
        v.update(rc=_report.EXIT_NOT_ACTIVE, reason="kernel_not_engaged", detail=engaged_detail(partial, man))
    else:
        v.update(ok=True, rc=0)
        if partial:
            v["warning"] = unused_warning(partial, man)
        if case is not None:
            v["detail"] = no_model_detail(
                case,
                how=no_model_how or (rep.get("no_model_run_how") if rep else None),
                done=done_before if done_before is not None else {i: a for i, a in done.items() if a},
                idle=idle,
            )
        elif excess:
            v["detail"] = fallback_detail(excess, census)
    return v


def stamps(result_dir: str, item_ids) -> dict:
    """Return the mtimes of each job's completion files."""
    return {
        i: {suffix[1:]: os.stat(file).st_mtime_ns for suffix, file in _artefacts(result_dir, i).items()}
        for i in item_ids
    }


def ngpu_active(man: dict) -> Optional[int]:
    """Return the number of GPUs the model process ran on, or None if unconfirmed."""
    rep = man.get("activation_report") or {}
    try:
        p = int(rep.get("n_gpu", 1))
    except (TypeError, ValueError):
        return None
    tp = (man.get("lever_states_exit") or {}).get(_modes.TP_LEVER)
    if isinstance(tp, dict) and tp.get("enabled"):
        try:
            return p if int(tp.get("n_gpu")) == p else None
        except (TypeError, ValueError):
            return None
    return p if p == 1 else None


def only_slower(partial: list, man: dict) -> bool:
    """Return whether leaving these optimizations unused affects only speed and memory.

    Unused sharding or a missing call count could mean wrong results.
    """
    needed = (
        (_modes.TP_LEVER, _modes.HOST_LEVER)
        if (man.get("activation_report") or {}).get("n_gpu", 1) > 1
        else (_modes.TP_LEVER,)
    )
    return all(name not in needed and (lever_state_exit(man, name) or {}).get("calls") == 0 for name in partial)


def unused_warning(partial: list, man: dict) -> str:
    reasons = {name: lever_state_exit(man, name).get("fallback_by") or "none" for name in partial}
    causes = "; ".join(
        f"{name} ({'the model made no call that it handles' if why == 'none' else f'fallbacks: {why}'})"
        for name, why in reasons.items()
    )
    return (
        f"{_report.PREFIX} WARNING: this run may have been slower and used more memory, because these "
        f"optimizations were not used: {causes}"
    )


def engaged_detail(partial: list, man: Optional[dict] = None) -> str:
    man = man or {}
    parts = []
    for name in partial:
        st = lever_state_exit(man, name)
        calls = st.get("calls") if isinstance(st, dict) else None
        what = (
            "no attention calls were recorded"
            if name == _modes.LEVER
            else "no calls to this optimization were recorded"
        )
        parts.append(f"{name}: EXIT calls={calls} ({what})")
    return "; ".join(parts) + ("" if _report.verbose() else ". Set MODEL_OPT_VERBOSE=1 for details")


def final(manifest_dir: str, report: Optional[dict], **fields) -> dict:
    """Return the final manifest without writing it."""
    p = path(manifest_dir)
    if os.path.isfile(p):
        old = read(p)
        report = report if report is not None else old.get("activation_report")
        man = build(
            report,
            **{
                k: v
                for k, v in old.items()
                if k
                in ("kit_state_exit", "lever_states_exit", "fallback_census", "stepped_aside", "superseded", "idle")
            },
        )
    else:
        man = build(report)
    man.update(fields)
    return man
