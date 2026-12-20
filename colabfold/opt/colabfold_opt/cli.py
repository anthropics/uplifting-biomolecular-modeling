"""Command line for running ColabFold with the kit's optimizations.

Usage:
    python -m colabfold_opt {pred,check,warm} [--mode off|exact|fast|big] [--n_gpu P] ...

`pred` takes colabfold_batch's own arguments.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

from . import _autoload, ablation, advice, inputs, manifest, modes, report, settings, stack, stock_pred

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, report.EXIT_NOT_ACTIVE
COMMANDS = ("pred", "check", "warm")
# The kit's own flags that take a value.
KIT_VALUED = {"--mode": "mode", "--n_gpu": "n_gpu", "--det": "det", "--out": "out"}
KIT_BARE = {"--json": "json", "-h": "help", "--help": "help"}

USAGE = f"""usage: colabfold-opt <command> [--mode {'|'.join(modes.MODES)}] [--n_gpu N] [options]

commands:
  pred <input> <results> [colabfold_batch options]
      Predict structures. <input> is an A3M, FASTA or CSV file, or a directory.
      Other options, such as --num-recycle and --num-models, are passed to colabfold_batch.
  check [--json]
      Check that the mode can run on this machine, without predicting anything.
  warm [--out DIR] [--json] [colabfold_batch options]
      Run a test prediction on an example complex.

options:
  --mode MODE  Default: {modes.ENV}, or {modes.DEFAULT_MODE} if that is unset. Mode off runs the original ColabFold.
  --n_gpu N    Number of GPUs (default: 1). More than 1 requires --mode big.
  --data DIR   Directory that contains AlphaFold2's params/ folder, for pred and warm. Default: {stack.ENV_DATA}.
  --det 0      Has no effect. --det 1 is not supported.

{modes.NO_DET_REASON}

exit codes: 0 success, 1 failure or missing results, 2 usage error, 3 a setup check failed or the mode could not run
"""


def _usage(msg: Optional[str] = None) -> int:
    if msg:
        report.emit(f"{report.PREFIX} usage: {msg}")
    sys.stderr.write(USAGE)
    return EXIT_USAGE


def parse(argv: List[str]):
    """Split argv into the kit's flags, the command and colabfold_batch's arguments.

    Tokens after a bare `--` go to colabfold_batch unchanged.
    """
    a = SimpleNamespace(command=None, mode=None, n_gpu=None, det=0, out=None, json=False, help=False)
    rest: List[str] = []
    i = 0
    while i < len(argv):
        t = argv[i]
        if t == "--":
            rest += argv[i:]
            break
        name, eq, val = t.partition("=")
        if name in KIT_VALUED and (eq or i + 1 < len(argv)):
            value = val if eq else argv[i + 1]
            i += 1 if eq else 2
            if name in ("--n_gpu", "--det"):
                try:
                    value = int(value)
                except ValueError:
                    raise ValueError(f"{name} {value!r}: an integer is required") from None
            if name == "--det" and value not in (0, 1):
                raise ValueError(f"--det {value}: expected 0 or 1")
            setattr(a, KIT_VALUED[name], value)
            continue
        if name in KIT_VALUED:
            raise ValueError(f"{name}: a value is required")
        if t in KIT_BARE:
            setattr(a, KIT_BARE[t], True)
        elif a.command is None and not t.startswith("-"):
            a.command = t
        else:
            rest.append(t)
        i += 1
    return a, rest


def resolve_mode(flag: Optional[str]) -> str:
    """Return the mode from `--mode`, the environment or the default."""
    env = (os.environ.get(modes.ENV) or "").strip().lower()
    if flag and env and flag != env:
        raise ValueError(f"--mode {flag} disagrees with {modes.ENV}={env}. Remove one of them")
    mode = flag or env or modes.DEFAULT_MODE
    modes.resolve(mode)
    return mode


def n_gpu_mem_fraction(n_gpu: int, env: dict) -> Optional[str]:
    """Return the JAX memory fraction for `big --n_gpu P`, or None to leave it unchanged.

    A fraction the user set is kept unless it equals the Docker image's default.
    """
    want = modes.N_GPU_MEM_FRACTION.get(int(n_gpu))
    if want is None or (env.get(modes.MEM_FRACTION_ENV_ALT) or "").strip():
        return None
    current = (env.get(modes.MEM_FRACTION_ENV) or "").strip()
    if not current:
        return want
    try:
        preset = str(((stack.pins().get("image") or {}).get("env") or {}).get(modes.MEM_FRACTION_ENV) or "").strip()
    except (OSError, ValueError):
        preset = ""
    return want if preset and _same_fraction(current, preset) else None


def _same_fraction(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return a == b


def cmd_check(a, mode: str) -> int:
    rep = stack.check(mode, n_gpu=a.n_gpu, refresh_digests=True)
    if a.json:
        print(report.dump(rep))
    return EXIT_NOT_ACTIVE if rep.get("would_refuse") else EXIT_OK


NO_SERVER = "no-server-was-chosen"  # An invalid URL, so sequences are never sent.


def pred(a, mode: str, tokens: List[str]) -> Tuple[int, Optional[dict]]:
    """Run colabfold_batch in the given mode and return (exit code, launch record).

    The record is None if the launch was rejected before it ran.
    """
    try:
        inp, results, options, dashdash = inputs.split_argv(tokens)
        if settings.AF3_JSON not in options:
            inputs.refuse_databases(
                settings.flag_value(options, "--custom-template-path"),
                "--templates" in options
                and inp.endswith((".csv", ".tsv"))
                and settings.flag_value(options, "--custom-template-cache-path"),
            )
    except inputs.UsageError as e:
        return _usage(f"pred: {e}"), None
    try:
        job_ids = inputs.jobs(inp, options, unaligned := set(), chains := [], clashing := set())
    except (OSError, ValueError, AssertionError) as e:
        return _usage(f"{inp}: {e}"), None
    if settings.AF3_JSON in options:  # AF3 JSON output needs no GPU or parameters.
        options = [*options, settings.MSA_ONLY]
    a.jobs, a.unaligned, a.clashing = list(zip(job_ids, chains)), unaligned, clashing
    passed_data = settings.flag_value(options, "--data")
    data_dir = passed_data or stack.data_dir_env()
    if not data_dir:
        return _usage(
            f"no directory was given for the AlphaFold2 parameters. Use --data DIR or set {stack.ENV_DATA}"
        ), None
    results_dir = os.path.realpath(results)
    # Jobs already complete, which colabfold may skip.
    done_before = {j: art for j in job_ids if (art := manifest.completion(results_dir, j)) is not None}
    kept = {} if settings.flag_present(options, settings.OVERWRITE) else done_before
    if (
        settings.flag_present(options, settings.OVERWRITE)
        and settings.AF3_JSON not in options
        and (names := advice.replacing_others(a.jobs, unaligned, results_dir, "--zip" in options, clashing))
    ):
        return _usage(
            f"pred: with {settings.OVERWRITE}, {names} would replace another input's results. Give each input a "
            "unique name. With --zip, names must differ before their last dot"
        ), None
    asked = (
        settings.flag_present(options, "--host-url")
        or unaligned
        and settings.flag_present(options, "--msa-mode")
        and settings.flag_value(options, "--msa-mode") != "single_sequence"
    )
    asked = asked or "api.colabfold.com" in os.environ.get("MODEL_OPT_SERVERS", "").replace(",", " ").split()
    asked = asked and (settings.flag_present(options, "--host-url") or not inputs.unused_copy_sets_server())
    searches = inputs.would_search([job for job in job_ids if job not in kept], unaligned, results_dir, options)
    # opt_core prints this notice in other modes.
    if searches and asked and mode == "off" and not settings.flag_present(options, "--host-url"):
        report.emit(f"{report.PREFIX} Sending sequences to the public server {inputs.PUBLIC_SERVER}")
    if searches and not asked:
        return _usage(
            "pred: this input needs an MSA or template search, but no server was chosen. Nothing was sent. To send "
            "your sequences to ColabFold's public server, add --host-url https://api.colabfold.com (or use your own "
            "server's URL). To stay offline, use an A3M file or --msa-mode single_sequence, and add "
            "--custom-template-path or --pdb-hit-file if you use --templates"
        ), None
    refused, gate_rep = pred_gates(mode, data_dir, a.n_gpu, predicts=settings.models_per_seed(options) != 0)
    if refused:
        return refused, None
    expect = manifest.no_model_run(
        settings.models_per_seed(options),
        job_ids,
        results_dir,
        keep_existing=not settings.flag_present(options, settings.OVERWRITE),
        af3_json=settings.flag_present(options, settings.AF3_JSON),
    )
    how = (
        settings.MSA_ONLY
        if settings.flag_present(options, settings.MSA_ONLY)
        else ("--num-models 0" if expect == manifest.NUM_MODELS_0 else None)
    )
    os.makedirs(results_dir, exist_ok=True)
    try:
        argv = stock_pred.compose(
            options if asked else ["--host-url", NO_SERVER, *options],
            inp,
            results,
            None if passed_data else data_dir,
            dashdash,
        )
    except stock_pred.LaunchError as e:
        report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=str(e)))
        return EXIT_NOT_ACTIVE, None
    launch_id = uuid.uuid4().hex
    work = tempfile.mkdtemp(prefix="colabfold_opt_")  # Temporary work directory for the model process's manifest.
    try:
        return _launch(
            a, mode, options, argv, results_dir, inp, data_dir, job_ids, launch_id, gate_rep, work,
            (expect, how, done_before), kept,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _launch(
    a, mode, options, argv, results_dir, inp, data_dir, job_ids, launch_id, gate_rep, work,
    no_model=(None, None, None),
    kept=(),
) -> Tuple[int, dict]:
    rep, proof = None, None
    expect, how, done_before = no_model
    fields = dict(
        command="pred",
        argv=argv,
        mode=mode,
        result_dir=results_dir,
        settings=settings.describe(options),
        det=a.det,
        inputs=[{"id": j, "input": inp} for j in job_ids],
        data_dir=data_dir,
        launch_id=launch_id,
        gates=gate_rep,
    )
    on_cpu = mode != "off" and settings.models_per_seed(options) == 0 and a.n_gpu == 1
    if mode == "off":
        env = stock_pred.stock_env()
        proof = stock_pred.proof(env, argv)
        if report.verbose() or not proof["ok"]:
            report.emit(stock_pred.proof_line(proof))
        if not proof["ok"]:
            return EXIT_FAIL, manifest.final(work, None, exit_code=EXIT_FAIL, stock_proof=proof, **fields)
        rep = stack.activate("off", route="stock")
    else:
        env = stock_pred.fast_env(mode, launch_id=launch_id, work_dir=work)
        env.pop(modes.ENV_N_GPU, None)
        if on_cpu:  # MSA-only runs need no GPU, but the Docker image's JAX_PLATFORMS would require one.
            env["JAX_PLATFORMS"] = "cpu"
        elif a.command == "warm" and mode != "exact":  # Don't let the trial fall back to the CPU.
            env["JAX_PLATFORMS"] = env.get("JAX_PLATFORMS") or "cuda,cpu"
        if mode in modes.TP_MODES:
            env[modes.ENV_N_GPU] = str(a.n_gpu)
            fraction = n_gpu_mem_fraction(a.n_gpu, env)
            if fraction is not None:
                env[modes.MEM_FRACTION_ENV] = fraction

    def on_line(ln: str) -> None:
        sys.stderr.write(ln)
        sys.stderr.flush()

    overwritten = manifest.stamps(results_dir, job_ids) if settings.flag_present(options, settings.OVERWRITE) else None

    def fold(_told) -> int:
        with inputs.keeping_edits(results_dir, set(job_ids) - set(kept)), advice.warning(
            a.jobs, inp, results_dir, options
        ):
            return stock_pred.run_logged(argv, env, None, on_line)

    # Handle SIGTERM so that unneeded a3m backups are still removed.
    rc = stock_pred._core_process.passing_sigterm_on(fold)
    # Determine the outcome from this launch's manifest and colabfold's completion markers.
    v = manifest.verdict(
        work,
        mode,
        job_ids,
        rc,
        launch_id=launch_id,
        n_gpu=a.n_gpu,
        result_dir=results_dir,
        no_model_run=expect,
        no_model_how=how,
        done_before=done_before,
        overwritten=overwritten,
    )
    if v["ok"] and advice.without_result(a.jobs, a.unaligned, Path(results_dir), options, a.clashing):
        v.update(ok=False, rc=EXIT_FAIL, exit_by="advice", reason="missing_outputs")
    rec = manifest.final(
        work,
        rep,
        exit_code=v["rc"],
        stock_proof=proof,
        outputs=manifest.listing(results_dir),
        verdict=v,
        partial=v["partial"],
        idle=v["idle"],
        no_model_run=v["no_model_run"],
        fallback_excess=v["fallback_excess"],
        child_rc=rc,
        **fields,
    )
    if v["ok"] and v["no_model_run"]:
        report.emit(report.idle_line(v["no_model_run"], v["idle"], len(job_ids), v["detail"], code=v["rc"]))
    elif v["ok"] and v["fallback_excess"]:
        report.emit(report.fallback_excess_line(v["detail"]))
    if "warning" in v:
        report.emit(v["warning"])
    if not v["ok"] and v["exit_by"] == "verdict":  # Other failures were already reported.
        if v["reason"] in ("hook_never_fired", "n_gpu_mismatch"):
            report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=v["detail"]))
        elif v["reason"] == "lever_fallback":
            report.emit(report.lever_refused_line({"lever_fallbacks": v["lever_fallbacks"]}))
        elif v["reason"] == "kernel_not_engaged":
            report.emit(report.partial_exit_line(v["detail"]))
        else:
            report.emit(report.failed_line(v))
    return v["rc"], rec


def pred_gates(mode: str, data_dir: str, n_gpu: int = 1, predicts: bool = True) -> tuple:
    """Check the model parameters and, unless the mode is `off`, the mode's requirements.

    Call before launch so that colabfold doesn't download missing parameters. Returns (exit code or
    None, check report).
    """
    if mode == "off":
        try:
            reasons, det = stack.weights_check(data_dir)
        except Exception as e:  # noqa: BLE001
            reasons, det = [f"could not check the model parameters: {e!r}"], None
        rep = {"mode": mode, "weights": det, "would_refuse": "; ".join(reasons) or None}
        stack.print_weights(det)
        if reasons and predicts:
            report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=rep["would_refuse"]))
            return EXIT_NOT_ACTIVE, rep
        return None, rep
    rep = stack.check(mode, data_dir=data_dir, print_line=False, n_gpu=n_gpu, predicts=predicts)
    stack.print_weights(rep.get("weights"))
    if rep.get("would_refuse"):
        report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=rep["would_refuse"]))
        return EXIT_NOT_ACTIVE, rep
    return None, rep


def main(argv: Optional[List[str]] = None) -> int:
    return run(argv)[0]


def run(argv: Optional[List[str]] = None) -> Tuple[int, Optional[dict]]:
    """Run the command line and return (exit code, launch record or None)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        a, rest = parse(argv)
    except ValueError as e:
        return _usage(str(e)), None
    if a.help or not a.command:
        sys.stdout.write(USAGE)
        return (EXIT_OK if a.help else EXIT_USAGE), None
    if a.command not in COMMANDS:
        return _usage(f"unknown command {a.command!r}"), None
    if a.det:
        return _usage(f"--det {a.det} is not supported. {modes.NO_DET_REASON}"), None
    if a.command == "check" and rest:
        return _usage(f"check does not accept colabfold_batch arguments ({' '.join(rest)})"), None
    if a.command != "warm" and a.out is not None:
        return _usage("--out only applies to warm. For pred, use: pred <input> <results>"), None
    if _autoload.undeclared():  # Reject unknown environment variables with the kit's prefix, which are likely typos.
        return _usage(
            f"unknown environment variable(s) {', '.join(_autoload.undeclared())} (valid names: "
            f"{', '.join(_autoload.ENV_NAMES)})"
        ), None
    try:
        mode = resolve_mode(a.mode)
    except modes.UnsupportedMode as e:
        return _usage(str(e)), None
    except ValueError as e:
        return _usage(str(e)), None
    if mode == "off" and ablation.requested():
        try:
            ablation.validate("off", ablation.requested(), ())
        except ablation.AblationError as e:
            report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=str(e)))
            return EXIT_NOT_ACTIVE, None
    a.n_gpu = 1 if a.n_gpu is None else a.n_gpu
    if a.n_gpu < 1:
        return _usage(f"--n_gpu {a.n_gpu}: a positive GPU count is required"), None
    g = stack.gate_n_gpu(mode, a.n_gpu, (stack.gpu_info() or {}).get("count") if a.n_gpu > 1 else None)
    if g:
        report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=g) + f" (mode={mode} n_gpu={a.n_gpu})")
        return EXIT_NOT_ACTIVE, None
    if a.command == "check":
        return cmd_check(a, mode), None
    if a.command == "pred":
        return pred(a, mode, rest)
    if mode != "off" and (g := stack.gate_gpu(stack.gpu_info())):  # A trial on the CPU would prove nothing.
        report.emit(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=g))
        return EXIT_NOT_ACTIVE, None
    from . import warm

    return warm.main(a, mode, rest)
