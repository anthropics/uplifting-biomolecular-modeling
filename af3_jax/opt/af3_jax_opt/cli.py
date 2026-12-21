"""Run, check or warm AlphaFold 3 (JAX) in one of the kit's modes.

Usage:
    python -m af3_jax_opt {pred,check,warm} --variant p2 [--mode off|exact|fast|big] [--n_gpu N] ...

`--mode` and `--variant` fall back to AF3_JAX_OPT and AF3_JAX_VARIANT. A flag that disagrees with
its variable is an error.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from . import (
    __version__,
    ablation as _ablation,
    det,
    edits as _edits,
    inputs as _inputs,
    carry as _carry,
    modes as _modes,
    outputs as _outputs,
    report as _report,
    settings as _settings,
)
from . import kernels as _kernels, peakmem as _peakmem, stack, stock_pred, traps, variants as _variants
from opt_core.report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

EXIT_KERNELS = _kernels.EXIT_KERNELS

INFER_RX = re.compile(r"Running model inference with seed (\d+) took ([0-9.]+) seconds")
JOB_RX = re.compile(r"Running fold job (.+?)\.\.\.\s*$")  # Upstream's per-input log line.
LOG_NAME = "af3_jax_opt.log"


def _resolve_switch(cli_value: Optional[str], env_name: str, what: str, default: Optional[str]) -> str:
    env_value = os.environ.get(env_name) or None
    if cli_value and env_value and cli_value != env_value:
        raise SystemExit(
            f"{_report.PREFIX} --{what} {cli_value} conflicts with {env_name}={env_value} in the environment. Remove "
            "one of them (exit code 2)"
        )
    v = cli_value or env_value or default
    if v is None:
        raise SystemExit(
            f"{_report.PREFIX} --{what} is required. Pass it or set {env_name}. See --help for "
            "the choices (exit code 2)"
        )
    return v


def _n_gpu(a) -> int:
    """Return the GPU count from --n_gpu, else AF3_JAX_N_GPU, else 1."""
    if a.n_gpu is not None:
        return a.n_gpu
    raw = os.environ.get(stack.ENV_N_GPU, "").strip()
    try:
        return int(raw) if raw else 1
    except ValueError:
        return raw


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--variant",
        choices=_variants.VARIANTS,
        default=None,
        help="which weights to use (required unless AF3_JAX_VARIANT is set)",
    )
    p.add_argument(
        "--mode", default=None, help=f"{' | '.join(_modes.MODES)} (default: AF3_JAX_OPT, or {_modes.DEFAULT_MODE})"
    )
    p.add_argument(
        "--n_gpu",
        dest="n_gpu",
        type=int,
        default=None,
        help=(
            "number of GPUs to split each prediction across (default: AF3_JAX_N_GPU, or 1). More "
            "than one requires --mode big"
        ),
    )
    p.add_argument(
        "--model_dir",
        dest="model_dir",
        default=None,
        help=f"directory that contains {_variants.PARAMS_FILE} (default: <AF3_JAX_PARAMS_ROOT>/<variant>). "
        "You can use your own weights, which are reported as NOT PINNED",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="af3-jax-opt",
        description=(
            "Runs AlphaFold 3 (JAX) in one of the kit's modes. Flags that aren't listed go to run_alphafold.py."
        ),
    )
    ap.add_argument("--version", action="version", version=f"af3_jax_opt {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pred", help="predict structures")
    _common(p)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--json_path", default=None)
    p.add_argument("--input_dir", default=None)
    _region_option(p)
    p = sub.add_parser("check", help="check whether the mode can run on this machine, without running the model")
    _common(p)
    p.add_argument("--json", action="store_true", help="also print the report as JSON")
    _region_option(p)
    p = sub.add_parser("warm", help="compile the model ahead of time and cache the result")
    _common(p)
    p.add_argument(
        "--json_path", default=None, help="input JSON file to compile for. Can't be combined with --input_dir"
    )
    p.add_argument(
        "--input_dir",
        default=None,
        help=(
            "directory of input JSON files to compile for. One per bucket size is enough (default: a 199-residue "
            "test input). On one GPU, --mode big needs your own input or --n_est"
        ),
    )
    _region_option(p)
    return ap


def _region_option(p: argparse.ArgumentParser) -> None:
    """Add the `big` mode's --n_est sizing option."""
    p.add_argument(
        _modes.N_EST_FLAG,
        dest="n_est",
        type=int,
        default=None,
        help=(
            "for --mode big, the input size in tokens (about one per residue or ligand atom), which decides whether "
            "to save memory (default: estimated from the input)"
        ),
    )


def _big_region(a: argparse.Namespace, mode: str, n_gpu: int, input_path: Optional[str]) -> Optional[dict]:
    """Decide whether mode `big` needs its memory optimizations for this input."""
    return _modes.effective_line(mode, input_path=input_path, n_est=getattr(a, "n_est", None), n_gpu=n_gpu)["record"]


def ensure_fast_script() -> dict:
    """Copy the patched run_alphafold.py into place if it is missing or out of date."""
    src = os.path.join(stack.kit_home("fast_inference"), _modes.PATCHED_SCRIPT_RELPATH)
    dst = os.path.join(stack.repo_dir(), stack.FAST_SCRIPT)
    want = stack.sha256_file(src)
    state = "present"
    if not os.path.isfile(dst) or stack.sha256_file(dst) != want:
        try:
            saved = os.path.isfile(dst) and shutil.copyfile(dst, f"{dst}.{stack.sha256_file(dst)[:8]}.bak")
            shutil.copyfile(src, dst)
            state = "copied"
            if saved:
                _report.emit(
                    f"{_report.PREFIX} NOTE {dst} differed from the kit's script, so it was saved as {saved} and "
                    f"replaced. To change the script, edit {src}"
                )
        except OSError:
            dst, state = src, "not_copied"
    return {"path": dst, "sha256": stack.sha256_file(dst), "state": state}


def _without_logins(argv: List[str]) -> str:
    return re.sub(r"://[^/\s]*@", "://", " ".join(argv))


def _prepare_search(a: argparse.Namespace, extra: List[str]) -> None:
    """Prepare the inputs and flags for the MSA server, and say where any sequences will be sent."""
    try:
        for name in ("json_path", "input_dir"):
            if _settings.uses_msa_server(extra) and getattr(a, name, None):
                setattr(a, name, _inputs.for_msa_server(stack.absolute(getattr(a, name))))
    except ValueError as e:
        raise SystemExit(f"{_report.PREFIX} {e} (exit code 2)")
    if _settings.uses_msa_server(extra):
        if chosen := stock_pred.effective_flag(extra, "msa_server_url")[0]:
            extra += [f"--msa_server_url={chosen}"] * 2  # Repeated in case a preceding flag consumes it.
        _report.emit(
            f"{_report.PREFIX} NOTE --use_msa_server sends your protein sequences to "
            + ("the server given by --msa_server_url" if chosen else "the public server https://api.colabfold.com")
        )
    else:
        extra[:] = ["--nouse_msa_server" if word.partition("=")[0] == "--use_msa_server" else word for word in extra]
        extra[:0] = ["--nouse_msa_server"] * _settings.flag_false(extra, "use_msa_server")


def _hide_server_login(a: argparse.Namespace, extra: List[str]) -> None:
    """Pass an address that has a login in a private file, since other users can read a command line."""
    url = stock_pred.effective_flag(extra, "msa_server_url")[0] or ""
    if ("@" in url or _without_logins(extra) != " ".join(extra)) and url.isprintable():
        a.flagfile = tempfile.TemporaryFile("w")
        print(f"--msa_server_url={url}", file=a.flagfile, flush=True)
        # The blank address keeps an unread file from selecting the public server.
        hidden = ["--msa_server_url=", f"--flagfile={os.path.realpath('/proc/self')}/fd/{a.flagfile.fileno()}"]
        for i in reversed(range(len(extra))):
            if extra[i].partition("=")[0] == "--msa_server_url":
                extra[i : i + 1 + ("=" not in extra[i])] = hidden if "@" in url else [f"--msa_server_url={url}"] * 2


def _old_gpu_warning(mode: str, extra: List[str]) -> Optional[str]:
    """Return a warning if the call is set up for a CPU or GPU that supports only mode `off`."""
    if mode in ("exact", "fast", "big") and _settings.on_cpu(extra):
        return f"{_report.PREFIX} WARNING: mode {mode} needs a GPU, so mode off runs instead."
    if (
        mode in ("exact", "fast", "big")
        and stock_pred.effective_flag(extra, "flash_attention_implementation")[0] == "xla"
    ):
        if ((stack.gpu_info() or {}).get("compute_cap") or 8) < 8:
            return (
                f"{_report.PREFIX} WARNING: mode {mode} needs compute capability 8.0 or newer, so mode off runs "
                "instead, on one GPU. It is slower and may need more GPU memory."
            )


def _switch_to_off(a: argparse.Namespace, extra: List[str]) -> List[str]:
    for name in (stack.ENV_MODE, stack.ENV_N_GPU, _ablation.ENV):
        os.environ.pop(name, None)
    a.mode, a.n_gpu, a.n_est, stack._REPORT = "off", None, None, None
    a.switched_to_off = True
    return _edits.for_mode_off(extra)


def _startup_code(a: argparse.Namespace, extra: List[str]) -> str:
    """Return code for the model process to run at startup."""
    code = ""
    if getattr(a, "switched_to_off", False) and any(
        job.get("userCCD") or job.get("userCCDPath") for _, job in _inputs.jobs(a.json_path or a.input_dir)
    ):  # Keep each input's userCCD out of the shared table, as the kit's script does.
        code += (
            "import collections; from alphafold3.constants import chemical_components as ccd\n"
            "ccd._load_ccd_pickle_cached = lambda p, f=ccd._load_ccd_pickle_cached: collections.ChainMap({}, f(p))\n"
        )
    return code


def cmd_pred(a: argparse.Namespace, extra: List[str]) -> int:
    mode = _resolve_switch(a.mode, stack.ENV_MODE, "mode", _modes.DEFAULT_MODE)
    variant = _resolve_switch(a.variant, stack.ENV_VARIANT, "variant", None)
    if not (a.json_path or a.input_dir) or (a.json_path and a.input_dir):
        _report.emit(f"{_report.PREFIX} pred needs exactly one of --json_path or --input_dir (exit code 2)")
        return EXIT_USAGE
    md_extra, extra = _variants.split_model_dir(extra)
    model_dir = a.model_dir = md_extra or a.model_dir
    caller_cache = stock_pred.caller_cache_dir(extra)
    try:
        region = _big_region(
            a, mode, _n_gpu(a), stack.absolute(a.json_path) if a.json_path else stack.absolute(a.input_dir)
        )
        rep = stack.activate(
            mode,
            variant,
            n_gpu=_n_gpu(a),
            model_dir=model_dir,
            region=region,
            stated=_settings.stated(extra) + ["--norun_inference"] * _settings.flag_false(extra, "run_inference"),
            caller_cache_dir=caller_cache if mode != "off" else None,
        )
    except ValueError as e:
        _report.emit(f"{_report.PREFIX} {e} (exit code 2)")
        return EXIT_USAGE
    if mode == "off" and caller_cache is not None:
        rep["cache_dir"] = caller_cache
    rep["autotune"] = (
        ("caller_cache_dir" if caller_cache is not None else "skipped(cache_dir empty)")
        if mode == "off"
        else "class_cache"
    )
    _report.emit(_report.activation_line(rep))
    for note in rep.get("gpu_notes") or []:
        _report.emit(f"{_report.PREFIX} GPU NOTE {note}")
    if rep.get("region"):
        _report.emit(f"{_report.PREFIX} {_modes.region_note(rep['region'])}")
    if (rep.get("xla_pool") or {}).get("applies"):
        _report.emit(_report.xla_pool_note(rep["xla_pool"]))
    eff = rep.get("mode_effective") or mode
    wl = _variants.weights_line(rep.get("params"))
    if wl:
        _report.emit(wl)
    if not rep["active"]:
        return EXIT_NOT_ACTIVE
    for line in traps.warnings(a.json_path or a.input_dir, _settings.uses_msa_server(extra)):
        _report.emit(line)
    out_dir = stack.absolute(a.output_dir)
    if remote := a.output_dir.startswith("gs://"):
        out_dir = tempfile.mkdtemp(prefix="af3_jax_opt_")
        _report.emit(f"{_report.PREFIX} NOTE the log is saved in {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    # Predictions already in the directory, which this run does not count.
    preexisting = _outputs.prediction_files(out_dir)
    empty_cache = mode == "off" and caller_cache is None  # Mode `off` passes an empty --cache_dir by default.
    # Without a cache dir, run upstream in the output directory for a fresh cache.
    proc_cwd = out_dir if empty_cache else None
    if empty_cache:
        rep["cache_dir"] = os.path.join(out_dir, "jax")
    cache_dir = rep["cache_dir"]
    res = _modes.with_levers_off(
        _modes.with_n_gpu(_modes.resolve(eff, cache_dir, size=rep.get("region")), rep["n_gpu"]),
        rep.get("levers_ablated") or [],
        rep["n_gpu"],
    )
    if not empty_cache:
        os.makedirs(cache_dir, exist_ok=True)
    fast = ensure_fast_script() if mode != "off" else None
    if fast:
        _report.emit(_report.line("SCRIPT", path=fast["path"], sha256=fast["sha256"][:16], state=fast["state"]))
    # Caller's flags go last so they win under absl.
    user = [
        f"--output_dir={a.output_dir if remote else out_dir}",
        stack.input_flag(a.json_path or a.input_dir, bool(a.json_path)),
    ] + extra
    launcher = res["launcher"]
    argv = stock_pred.compose(
        variant,
        cache_dir,
        user,
        script=fast["path"] if fast else res["script"],
        mode_flags=res["flags"],
        launcher=launcher,
        model_dir=model_dir,
    )
    # Use the final argv, since the caller can override --buckets.
    _report.emit(stock_pred.buckets_line(stock_pred.effective_buckets(argv)))
    env = stack.model_process_env(mode_env=res["env"], core_path=bool(res["launcher"]), n_gpu=rep["n_gpu"])
    if "SAMPLER_BF16" in res["levers"] and not rep["params"]["pinned"]:
        env["AF3_JAX_SAMPLER_BF16"] = "check"
    peak_hook = _peakmem.arm(env)
    kexp = _kernels.expected(mode, res["levers"], stock_pred.effective_flash_impl(argv)["impl"])
    _kernels.arm(env, peak_hook["hook"], {} if _settings.on_cpu(extra) else kexp, _startup_code(a, extra))
    pr = stock_pred.proof(env, argv) if mode == "off" else None
    if pr:
        _report.emit(stock_pred.proof_line(pr))
        if not pr["ok"]:
            return EXIT_NOT_ACTIVE
    _report.emit(
        _report.line(
            "COMMAND",
            argv=_without_logins(argv),
            lever_env=" ".join(f"{k}={v}" for k, v in res["env"].items()) or "none",
        )
    )
    for ln in _report.phase_notes():
        _report.emit(ln)
    _report.emit(det.cache_line(cache_dir, "before"))
    tk_dir = None if empty_cache else cache_dir  # An empty --cache_dir disables upstream's tokamax autotune cache.
    tk_before = det.tokamax_table(tk_dir)
    log_path = os.path.join(out_dir, LOG_NAME)
    tk_lines = []
    ck_lines = []
    infer, lever_lines, klines, job, jobs = [], [], [], [None], []
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:

        def on_line(ln: str) -> None:
            log.write(ln)
            log.flush()
            m = JOB_RX.search(ln)
            if m:
                job[0] = m.group(1)
                jobs.append(m.group(1))
            m = INFER_RX.search(ln)
            if m:
                infer.append({"seed": int(m.group(1)), "took_s": float(m.group(2))})
                _report.emit(_report.phase_line(int(m.group(1)), float(m.group(2)), job=job[0]))
            if _modes.is_evidence_line(ln):
                lever_lines.append(ln.rstrip("\n"))
            if _kernels.is_kernels_line(ln):
                klines.append(ln.rstrip("\n"))
            if det.is_tokamax_line(ln):
                tk_lines.append(ln.rstrip("\n"))
            if det.is_cachekey_line(ln):
                ck_lines.append(ln.rstrip("\n"))
            if _report.shown(ln) and not _modes.cannot_start([ln]):
                sys.stderr.write(ln)
                sys.stderr.flush()

        stack.launched(mode, variant, rep["n_gpu"], region=(rep.get("region") or {}).get("region"))
        rc = stock_pred.run_logged(argv, env, proc_cwd, on_line)
    wall = time.time() - t0
    # Without the persistent XLA autotune cache, `exact` is not expected to match `off`.
    if not empty_cache and not det.xla_caches_state(env)["carried"]:
        _report.emit(det.detclass_line(cache_dir, env))
    _report.emit(det.cache_line(cache_dir, "after", key=det.cache_key_word(ck_lines)))
    tokamax = det.tokamax_account(tk_before, det.tokamax_table(tk_dir), tk_lines, argv)
    _report.emit(det.tokamax_line(tokamax))
    peak = _peakmem.collect(peak_hook)
    _report.emit(_peakmem.line(peak))
    for ln in _report.peak_item_lines(peak, jobs):
        _report.emit(ln)
    kacc = _kernels.account(
        mode=mode,
        n_gpu=rep["n_gpu"],
        levers=res["levers"],
        argv=argv,
        env=env,
        lines=klines,
        rc=rc,
        caller_environ=os.environ,
    )
    _report.emit(kacc["line"])
    shutil.rmtree(peak_hook["hook"], ignore_errors=True)
    n_pred = _outputs.count_predictions(out_dir, before=preexisting)
    input_path = stack.absolute(a.json_path) if a.json_path else stack.absolute(a.input_dir)
    # With --num_seeds N, upstream expands every input to N seeds.
    expected = _outputs.expected_predictions(argv, _inputs.seeds_in(input_path, _outputs.num_seeds(argv)))
    if remote and rc == 0 and not _settings.flag_false(argv, "run_inference"):
        n_pred = expected
    templates = _modes.templates_census(lever_lines, _inputs.templates_declared(input_path), eff)
    evidence = _modes.lever_evidence(
        eff, lever_lines, _settings.expected_levers(res["levers"], extra), n_gpu=int(res.get("n_gpu") or 1)
    )
    for ln in _report.lever_lines(eff, {**evidence["per_lever"], **_modes.ablated_per_lever(res.get("ablated") or [])}):
        _report.emit(ln)
    failures, partial, named = [], [], list(rep["partial_conditions"])
    if _settings.flag_false(argv, "run_inference") and rc == 0:
        _report.emit(
            f"{_report.PREFIX} NOTE no inference requested (--norun_inference), so the optimizations weren't checked; "
            f"predictions={n_pred} expected=0"
        )
        _report.emit(
            _report.line(
                "DONE",
                status="ok",
                rc=rc,
                predictions=f"{n_pred}/0",
                templates=templates["token"],
                wall=f"{wall:.1f}s",
                reason=None,
                partial="no_inference_requested",
            )
            + " "
            + _report.ngpu_fields(rep["n_gpu"])
            + _ablation.token(rep.get("levers_ablated") or [])
        )
        return EXIT_OK
    # Check whether the model process stopped because an optimization can't run on this GPU.
    refused = _modes.refusal_reason(lever_lines) if rc == EXIT_NOT_ACTIVE else None
    # The launcher stopped before the script began, so nothing was written or sent.
    if refused and mode != "off" and (cause := _modes.cannot_start(lever_lines)):
        _report.emit(
            f"{_report.PREFIX} WARNING: mode {mode} can't start ({cause}), so mode off runs instead, on one GPU. "
            "It is slower and may need more GPU memory."
        )
        stack._LAUNCHED.pop()
        return cmd_pred(a, _switch_to_off(a, extra))
    # The kernels check failed and the process did not fail for another reason.
    krefused = not kacc["ok"] and (rc in (0, EXIT_KERNELS) or kacc["scan"]["refused_inprocess"])
    complete, lost = rc == 0 and n_pred >= expected > 0, []
    if krefused and complete and not any(reason.startswith(("dpa_calls", "glu_calls")) for reason in kacc["reasons"]):
        krefused, lost = False, list(kacc["reasons"])
    if krefused and not refused:
        failures.append(_kernels.done_reason(kacc))
    if rc != 0 and not krefused and not refused:
        failures.append(
            f"model process exited {rc}" + ("" if kacc["ok"] else f" (kernel check: {kacc['words']['verdict']})")
        )
    # Other runs sharing the output directory may add predictions, so only check for too few.
    if n_pred < expected and not refused:
        failures.append(f"predictions={n_pred} expected={expected}")
    soft = []  # Kernel fallbacks that do not change the exit code.
    if complete and not evidence["ok"] and not evidence.get("softened") and _modes.only_lost_speed(evidence):
        lost.append(evidence["reason"])
    elif not evidence["ok"]:
        (soft if evidence.get("softened") else partial).append(f"levers_short: {evidence['reason']}")
    if lost:
        named.append("levers_short")
        _report.emit(_report.lost_line("; ".join(lost)))
    status = "FAILED" if failures else ("not_active" if refused else ("partial" if partial else "ok"))
    for cond in soft:
        _report.emit(_report.partial_line(cond))
    _report.emit(
        _report.line(
            "DONE",
            status=status,
            rc=rc,
            predictions=f"{n_pred}/{expected}",
            templates=templates["token"],
            wall=f"{wall:.1f}s",
            reason="; ".join(failures) if failures else (refused if refused else None),
            partial="; ".join(named + partial + soft) if (named or partial or soft) else None,
        )
        + " "
        + _report.ngpu_fields(rep["n_gpu"])
        + _ablation.token(rep.get("levers_ablated") or [])
    )
    if krefused and not refused:
        return EXIT_KERNELS
    return EXIT_OK if status == "ok" else (EXIT_FAIL if status == "FAILED" else EXIT_NOT_ACTIVE)


def cmd_check(a: argparse.Namespace, extra: Optional[List[str]] = None) -> int:
    mode = _resolve_switch(a.mode, stack.ENV_MODE, "mode", _modes.DEFAULT_MODE)
    variant = _resolve_switch(a.variant, stack.ENV_VARIANT, "variant", "") or None
    extra = list(extra or [])
    try:
        model_dir = a.model_dir
        rep = stack.check(
            mode,
            variant,
            n_gpu=_n_gpu(a),
            model_dir=model_dir,
            refresh_digest=True,
            stated=_settings.stated(extra),
            region=_big_region(a, mode, _n_gpu(a), None),
        )
    except ValueError as e:
        _report.emit(f"{_report.PREFIX} {e} (exit code 2)")
        return EXIT_USAGE
    caller_cache = stock_pred.caller_cache_dir(extra)
    if mode == "off" and caller_cache is not None:
        rep["cache_dir"] = caller_cache
    carry = _carry.carry_check()
    rep["carry_all"] = {k: carry[k] for k in ("kits", "files", "ok", "missing")}
    if rep.get("active"):
        eff = rep.get("mode_effective") or mode
        res = _modes.with_levers_off(
            _modes.with_n_gpu(_modes.resolve(eff, rep["cache_dir"] or "$CACHE", size=rep.get("region")), rep["n_gpu"]),
            rep.get("levers_ablated") or [],
            rep["n_gpu"],
        )
        rep["command"] = _without_logins(
            stock_pred.compose(
                variant,
                rep["cache_dir"] or "$CACHE",
                ["--output_dir=<out>", "--json_path=<json>", *extra],
                script=res["script"],
                mode_flags=res["flags"],
                launcher=res["launcher"],
                model_dir=model_dir,
            )
        )
    else:
        rep["command"] = None
    rep["autotune"] = (
        ("caller_cache_dir" if caller_cache is not None else "skipped(cache_dir empty)")
        if mode == "off"
        else "class_cache"
    )
    _report.emit(_report.activation_line(rep))
    if rep.get("region"):
        _report.emit(f"{_report.PREFIX} {_modes.region_note(rep['region'])}")
    if rep.get("command"):
        _report.emit(stock_pred.buckets_line(stock_pred.effective_buckets(rep["command"].split())))
    if (rep.get("xla_pool") or {}).get("applies"):
        _report.emit(_report.xla_pool_note(rep["xla_pool"]))
    wl = _variants.weights_line(rep.get("params"))
    if wl:
        _report.emit(wl)
    _report.emit(
        _report.line(
            "CARRY", status="ok" if carry["ok"] else "FAILED", files=carry["files"], missing=carry["missing"] or None
        )
    )
    if a.json:
        print(_report.dump(rep))
    return EXIT_OK if rep["active"] else EXIT_NOT_ACTIVE


def cmd_warm(a: argparse.Namespace, extra: Optional[List[str]] = None) -> int:
    from . import warm as _warm

    mode = _resolve_switch(a.mode, stack.ENV_MODE, "mode", _modes.DEFAULT_MODE)
    variant = _resolve_switch(a.variant, stack.ENV_VARIANT, "variant", None)
    extra = list(extra or [])
    if a.json_path and a.input_dir:
        _report.emit(f"{_report.PREFIX} warm takes --json_path or --input_dir, but not both (exit code 2)")
        return EXIT_USAGE
    try:
        res = _warm.warm(
            variant,
            mode=mode,
            input_dir=a.input_dir,
            json_path=a.json_path,
            n_gpu=_n_gpu(a),
            model_dir=a.model_dir,
            n_est=a.n_est,
            user_args=extra,
        )
    except ValueError as e:
        _report.emit(f"{_report.PREFIX} {e} (exit code 2)")
        return EXIT_USAGE
    _report.emit(_warm.summary_line(res))
    # SKIP means nothing was warmed, which is not an error.
    return EXIT_OK if res["status"] in ("PASS", "SKIP") else (EXIT_FAIL if res["status"] == "FAIL" else EXIT_NOT_ACTIVE)


def main(argv: Optional[List[str]] = None) -> int:
    from ._autoload import TAG
    from ._core_gate import gate

    gate(__file__, tag=TAG)  # Check the installed opt_core version first.
    stack.avoid_shared_tmpdir()
    ap = build_parser()
    try:
        a, extra = ap.parse_known_args(_settings.spelled_out(argv := sys.argv[1:] if argv is None else argv))
    except OSError as e:
        ap.error(f"can't read the --flagfile: {e}")
    # run.sh puts --mode first, so a later --flagfile value would override it.
    if (typed := stock_pred.effective_flag(argv, "mode")[0]) not in (None, a.mode):
        ap.error(f"got two modes, {typed} and {a.mode}. Check --mode, the --flagfile and AF3_JAX_OPT")
    if a.cmd not in ("pred", "check", "warm") and extra:
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        _settings.refuse_stray_values(extra)
    except ValueError as e:
        _report.emit(f"{_report.PREFIX} {e} (exit code 2)")
        return EXIT_USAGE
    if "://" in getattr(a, "output_dir", "").removeprefix("gs://"):
        ap.error("--output_dir must be a local folder, or a gs:// path if gcsfs is installed")
    bad = stack.undeclared_env()
    if bad:
        _report.emit(
            f"{_report.PREFIX} NOT ACTIVE: unknown environment variable(s) {', '.join(bad)} (valid names: "
            f"{', '.join(stack.DECLARED_ENV)}); exit 3"
        )
        return EXIT_NOT_ACTIVE
    if a.model_dir == "":
        ap.error("--model_dir has no value. Give a directory, or remove the flag to use the installed weights")
    if stock_pred.effective_flag(extra, "of3_checkpoint")[0] and not a.model_dir:
        ap.error(
            "--of3_checkpoint would be ignored, and the kit's installed weights used instead. To use those, drop the "
            f"flag. To use your own, run '{stack.venv_python()} {stack.repo_dir()}/convert_of3_weights.py "
            "--of3_checkpoint FILE --output_dir DIR', then pass --model_dir DIR"
        )
    missing = _modes.missing_producers()  # Fail with a clear message, not a traceback, if opt_core is outdated.
    if missing:
        _report.emit(
            f"{_report.PREFIX} NOT ACTIVE mode={getattr(a, 'mode', None) or os.environ.get(stack.ENV_MODE) or '?'} "
            f"reason={_modes.producer_missing_reason(missing)}; exit 3"
        )
        return EXIT_NOT_ACTIVE
    try:
        for name in ("json_path", "input_dir"):
            if (url := getattr(a, name, None) or "").startswith("gs://"):
                setattr(a, name, _inputs.from_bucket(url, name == "json_path", stack.venv_python()))
        if getattr(a, "json_path", None) and Path(a.json_path).is_fifo():  # A pipe can be read only once.
            folder, data = tempfile.TemporaryDirectory(), _inputs.with_absolute_paths(stack.absolute(a.json_path))
            a.json_path = os.path.join(folder.name, "input.json")
            Path(a.json_path).write_bytes(data)
        _prepare_search(a, extra)
        _hide_server_login(a, extra)
        mode = _resolve_switch(a.mode, stack.ENV_MODE, "mode", _modes.DEFAULT_MODE)
        if warning := _edits.warning(mode) or _old_gpu_warning(mode, extra):
            _report.emit(warning)
        # With --norun_inference, only the data pipeline runs, and it needs no GPU.
        if warning or a.cmd == "pred" and _settings.flag_false(extra, "run_inference") and not stack.gpu_info():
            extra = _switch_to_off(a, extra)
        if a.cmd == "pred":
            return cmd_pred(a, extra)
        if a.cmd == "check":
            return cmd_check(a, extra)
        if a.cmd == "warm":
            return cmd_warm(a, extra)
    except SystemExit as e:
        if isinstance(e.code, str):
            _report.emit(e.code)
            return EXIT_USAGE
        raise
    except stack.ActivationError as e:
        _report.emit(f"{_report.PREFIX} {e}")
        return EXIT_NOT_ACTIVE
    except FileNotFoundError as e:
        _report.emit(f"{_report.PREFIX} {e}")
        return EXIT_NOT_ACTIVE
    return EXIT_USAGE
