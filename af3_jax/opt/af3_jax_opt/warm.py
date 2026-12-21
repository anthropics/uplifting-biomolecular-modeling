"""Prebuild a mode's compilation cache, plus the tokamax autotune table if tuning succeeds.

Use the same GPU type and model flags as for `pred` to avoid recompiling. Mode `big` needs an input
size from --input_dir, --json_path or --n_est.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from typing import Optional, Sequence

from . import settings as _settings
from . import det, inputs as _inputs, modes as _modes, outputs as _outputs, report as _report, stack, stock_pred
from . import variants as _variants
from .cli import _without_logins

WARM_INPUTS = os.path.join("tests", "inputs")  # Default warm-up inputs, relative to opt/forward/fast_inference.


def warm(
    variant: str,
    mode: str = _modes.DEFAULT_MODE,
    input_dir: Optional[str] = None,
    n_gpu: int = 1,
    model_dir: Optional[str] = None,
    n_est: Optional[int] = None,
    user_args: Sequence[str] = (),
    json_path: Optional[str] = None,
) -> dict:
    """Run the model once to fill the mode's caches, and return a status dict."""
    if json_path and input_dir:
        raise ValueError("warm takes --json_path or --input_dir, but not both")
    input_path = stack.absolute(json_path) if json_path else (stack.absolute(input_dir) if input_dir else None)
    # Resolve the mode config first so that `big` without a size fails before activation.
    line = _modes.effective_line(mode, input_path=input_path, n_est=n_est, n_gpu=n_gpu, require_size=True)
    user_args = list(user_args or [])
    _settings.refuse_stray_values(user_args)
    rep = stack.activate(
        mode,
        variant,
        n_gpu=n_gpu,
        model_dir=model_dir,
        stated=_settings.stated(user_args),
        region=line["record"],
        caller_cache_dir=stock_pred.caller_cache_dir(user_args),
    )
    caller_cache = stock_pred.caller_cache_dir(user_args)
    if mode == "off" and caller_cache is not None:
        rep["cache_dir"] = caller_cache
    rep["autotune"] = (
        ("caller_cache_dir" if caller_cache is not None else "skipped(cache_dir empty)")
        if mode == "off"
        else "class_cache"
    )
    _report.emit(_report.activation_line(rep))
    if rep.get("region"):
        _report.emit(f"{_report.PREFIX} {_modes.region_note(rep['region'])}")
    wl = _variants.weights_line(rep.get("params"))
    if wl:
        _report.emit(wl)
    if not rep["active"]:
        return {
            "status": "NOT_ACTIVE",
            "mode": mode,
            "variant": variant,
            "reason": rep["reason"],
            "activation": rep,
            "region": rep.get("region"),
        }
    eff = rep.get("mode_effective") or mode
    cache_dir = rep["cache_dir"]
    # Without --cache_dir, mode `off` uses a fresh JAX cache per run, so there is nothing to warm.
    if mode == "off" and caller_cache is None:
        out = {
            "status": "SKIP",
            "mode": mode,
            "variant": variant,
            "key": rep["key"],
            "cache_dir": cache_dir,
            "reason": (
                "mode off keeps its JAX cache in each run's output directory, so there is nothing to warm. Pass "
                "--cache_dir to warm a cache of your own"
            ),
        }
        _report.emit(summary_line(out) + f" reason={out['reason'].split(', so ')[0].replace(' ', '_')}")
        return out
    before = det.cache_digest(cache_dir)
    _report.emit(det.cache_line(cache_dir, "before"))
    tk_before = det.tokamax_table(cache_dir)
    tk_lines = []
    ck_lines = []
    # `input_dir` is the JSON file path when --json_path is given.
    input_dir = (
        stack.absolute(json_path)
        if json_path
        else stack.absolute(input_dir or os.path.join(stack.kit_home(), WARM_INPUTS))
    )
    input_flag = stack.input_flag(input_dir, bool(json_path))
    tmp = tempfile.mkdtemp(prefix="af3_jax_opt_warm_")
    # Build the model command exactly as `pred` does.
    res = _modes.with_levers_off(
        _modes.with_n_gpu(_modes.resolve(eff, cache_dir, size=rep.get("region")), rep["n_gpu"] or n_gpu),
        rep.get("levers_ablated") or [],
        rep["n_gpu"] or n_gpu,
    )
    os.makedirs(cache_dir, exist_ok=True)
    if mode != "off":
        from .cli import ensure_fast_script

        res["script"] = ensure_fast_script()["path"]
    argv = stock_pred.compose(
        variant,
        cache_dir,
        [f"--output_dir={tmp}", input_flag, *user_args],
        script=res["script"],
        mode_flags=res["flags"],
        launcher=res["launcher"],
        model_dir=model_dir,
    )
    env = stack.model_process_env(
        mode_env=res["env"], core_path=bool(res["launcher"]), n_gpu=int(rep.get("n_gpu") or 1)
    )
    if "SAMPLER_BF16" in res["levers"] and not rep["params"]["pinned"]:
        env["AF3_JAX_SAMPLER_BF16"] = "check"
    _report.emit(
        _report.line(
            "COMMAND",
            argv=_without_logins(argv),
            lever_env=" ".join(f"{k}={v}" for k, v in res["env"].items()) or "none",
        )
    )
    log_path = os.path.join(tmp, "warm.log")
    lever_lines = []
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:

        def on_line(ln: str) -> None:
            log.write(ln)
            log.flush()
            if _modes.is_evidence_line(ln):
                lever_lines.append(ln.rstrip("\n"))
            if det.is_tokamax_line(ln):
                tk_lines.append(ln.rstrip("\n"))
            if det.is_cachekey_line(ln):
                ck_lines.append(ln.rstrip("\n"))
            if _report.shown(ln) and not _modes.cannot_start([ln]):
                sys.stderr.write(ln)
                sys.stderr.flush()

        stack.launched(mode, variant, rep["n_gpu"] or n_gpu, region=(rep.get("region") or {}).get("region"))
        rc = stock_pred.run_logged(argv, env, None, on_line)
    wall = time.time() - t0
    after = det.cache_digest(cache_dir)
    evidence = _modes.lever_evidence(
        eff, lever_lines, _settings.expected_levers(res["levers"], user_args), n_gpu=int(res.get("n_gpu") or 1)
    )
    _report.emit(det.cache_line(cache_dir, "after", key=det.cache_key_word(ck_lines)))
    _report.emit(det.detclass_line(cache_dir, env))
    tokamax = det.tokamax_account(tk_before, det.tokamax_table(cache_dir), tk_lines, argv)
    _report.emit(det.tokamax_line(tokamax))
    n_pred = _outputs.count_predictions(tmp)
    expected = _outputs.expected_predictions(argv, _inputs.seeds_in(input_dir, _outputs.num_seeds(argv)))
    for ln in _report.lever_lines(eff, {**evidence["per_lever"], **_modes.ablated_per_lever(res.get("ablated") or [])}):
        _report.emit(ln)
    failures, partial = [], []
    if rc != 0:
        failures.append(f"model process exited {rc}")
    if n_pred != expected:
        failures.append(f"predictions={n_pred} expected={expected}")
    if evidence.get("softened"):
        _report.emit(_report.partial_line(f"levers_short: {evidence['reason']}"))
    elif not evidence["ok"] and n_pred and not failures and _modes.only_lost_speed(evidence):
        _report.emit(_report.lost_line(evidence["reason"]))
    elif not evidence["ok"]:
        partial.append(f"levers_short: {evidence['reason']}")
    status = "FAIL" if failures else ("PARTIAL" if partial else "PASS")
    if rc == 3 and (cause := _modes.cannot_start(lever_lines)):
        _report.emit(
            f"{_report.PREFIX} WARNING: mode {mode} can't start ({cause}), so nothing was warmed, "
            "and pred will run mode off."
        )
        status, failures, partial = "SKIP", ["mode off will run"], []
    out = {
        "status": status,
        "mode": mode,
        "variant": variant,
        "key": rep["key"],
        "cache_dir": cache_dir,
        "cache": {"before": before, "after": after},
        "cache_key": det.cache_key_word(ck_lines),
        "tokamax": tokamax,
        "predictions": n_pred,
        "predictions_expected": expected,
        "lever_evidence": evidence,
        "exit_code": rc,
        "wall_s": round(wall, 1),
        "log": log_path,
        "command": argv,
        "input_dir": input_dir,
        "activation": rep,
        "reasons": failures,
        "partial": bool(partial),
        "partial_conditions": partial,
        "mode_effective": eff,
        "region": rep.get("region"),
    }
    if failures or partial:
        out["reason"] = "; ".join(failures + partial)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def summary_line(res: dict) -> str:
    c = res.get("cache") or {}
    after = (c.get("after") or {}).get("sha256", "")[:16] if c else ""
    return (
        f"{_report.PREFIX} WARM {res.get('status')} mode={res.get('mode')} variant={res.get('variant')} "
        f"key={res.get('key')} cache={res.get('cache_dir')} cache_sha256={after or 'absent'} "
        + (f"partial={'; '.join(res['partial_conditions'])} " if res.get("partial_conditions") else "")
        + f"predictions={res.get('predictions')} rc={res.get('exit_code')} "
        f"wall={res.get('wall_s')}s log={res.get('log')}" + (f" reason={res['reason']}" if res.get("reason") else "")
    )
