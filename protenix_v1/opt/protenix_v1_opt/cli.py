"""Usage: protenix-v1-opt COMMAND [options]

Run Protenix v1 with inference optimizations.

Commands:
  pred --input PATH --out_dir DIR  Predict structures. Also accepts the options of 'protenix pred'.
  check                            Check the installation and GPU without running the model.
  warm --out_dir DIR               Compile the GPU kernels ahead of time with one test prediction.

Options:
  --mode MODE      fast   Fastest (default). Results differ slightly from the original code.
                   exact  Should match the original code when both runs use --det 1.
                   big    Uses less GPU memory, for large inputs.
                   off    Runs the original code.
  --det 0|1        1 makes results deterministic. Default: 0.
  --n_gpu P        Split one prediction across P GPUs of one machine (2, 4 or 8). Big mode only.
  --allow-partial  Let pred succeed even if the kit cannot confirm that its optimizations ran correctly.

Set PROTENIX_ROOT_DIR to the weights directory before running pred, check or warm.
The directory of the --input file must be writable.
pred stops if a protein chain has no MSA file. PROTENIX_REMOTE_MSA=1 allows an MSA search, which
sends your protein sequences to Protenix's public server (see SECURITY.md at the top of the
repository). To send no sequences, give every chain an MSA or pass --use_msa false.

Run 'protenix pred --help' for the options of Protenix. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error or a result that the kit could not confirm.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from opt_core import cli as CORE_CLI
from opt_core import stock_proof as SP
from opt_core.process import sigterm_on_parent_exit

from . import __version__
from . import kit as K
from . import modes as M
from . import remote_msa
from . import report as R
from .modes import DEFAULT_MODE, MODES
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

USAGE = __doc__


class CliError(CORE_CLI.CliError):
    """Usage error that carries its exit code."""

    def __init__(self, msg, code=EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def _parser(cmd: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"protenix-v1-opt {cmd}", add_help=True)
    p.add_argument("--mode", choices=MODES, default=None)
    p.add_argument(
        "--det",
        choices=("0", "1"),
        default=None,
        help="Whether to use deterministic settings (1) or not (0). Default: 0, or the value of PROTENIX_V1_OPT_DET.",
    )
    p.add_argument(
        R.ALLOW_PARTIAL_FLAG,
        dest="allow_partial",
        action="store_true",
        default=False,
        help="Succeed even if the kit cannot confirm that its optimizations ran correctly. Default: exit with code 3.",
    )
    p.add_argument(
        "--n_gpu",
        default=None,
        metavar="P",
        help=(
            "Number of GPUs per prediction. Values above 1 require --mode big. Default: 1, or the value "
            "of PROTENIX_V1_OPT_N_GPU."
        ),
    )
    return p


def _effective_mode(args) -> str:
    from .stack import ENV_MODE

    env = (os.environ.get(ENV_MODE) or "").strip().lower() or None
    if args.mode and env and args.mode != env:
        raise CliError(
            f"--mode {args.mode} disagrees with {ENV_MODE}={env} from the environment. Set only one of them."
        )
    return M.check_mode(args.mode or env or DEFAULT_MODE)


def _effective_det(args) -> bool:
    from .stack import ENV_DET

    if args.det is not None:
        return args.det == "1"
    return (os.environ.get(ENV_DET) or "").strip() == "1"


def _effective_allow_partial(args) -> bool:
    """Return whether --allow-partial was given on the command line."""
    return bool(getattr(args, "allow_partial", False))


def _effective_n_gpu(args) -> int:
    from . import ngpu

    try:
        return ngpu.effective(getattr(args, "n_gpu", None))
    except ValueError as e:
        raise CliError(f"--n_gpu: {e}")


def _admit_n_gpu(n_gpu: int, mode: str):
    """Return None if `n_gpu` is allowed, else the logged reason."""
    from . import ngpu

    try:
        ngpu.admit(n_gpu, mode)
        return None
    except ngpu.NG.NGpuRefused as e:
        R.log(R.not_active_line(str(e.reason)))
        return str(e.reason)


def _out_dir(stock_args: List[str]) -> str:
    """Return the output directory passed to upstream's CLI (default ./output)."""
    out = "./output"
    it = iter(range(len(stock_args)))
    for i in it:
        a = stock_args[i]
        if a in ("-o", "--out_dir") and i + 1 < len(stock_args):
            out = stock_args[i + 1]
        elif a.startswith("--out_dir="):
            out = a.split("=", 1)[1]
    return out


def _stock_env() -> tuple:
    """Build upstream's subprocess environment without the kit's variables or PYTHONPATH entries."""
    from . import stack

    env, stripped = SP.strip_env(os.environ, stack.pins()["stock_environment"]["must_be_absent_prefixes"])
    kept, removed = SP.strip_pythonpath(env.get("PYTHONPATH"), [K.kit_home()])
    if kept:
        env["PYTHONPATH"] = kept
    else:
        env.pop("PYTHONPATH", None)
    return env, stripped, removed


def _run_stock(stock_args: List[str], det: bool) -> int:
    from . import stock_pred

    env, _stripped, _removed = _stock_env()
    out_dir = _out_dir(stock_args)
    os.makedirs(out_dir, exist_ok=True)
    # Keep `stock_env_proof.json` out of the output directory.
    scratch = tempfile.mkdtemp(prefix="protenix_v1_opt_stock_")
    cmd = stock_pred.command(
        sys.executable,
        proof_json=os.path.join(scratch, "stock_env_proof.json"),
        kit_dirs=[K.kit_home()],
        stock_args=stock_args,
        det=det,
    )
    try:
        proc = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, text=True, preexec_fn=sigterm_on_parent_exit())
        for line in proc.stderr:
            sys.stderr.write(line)
        rc = proc.wait()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if rc != 0 or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log(R.exit_line("off", rc, 1))
    return rc


def _no_input(path: str) -> bool:
    try:
        json.loads(text := Path(path).read_text())
    except (OSError, ValueError):
        return False
    return '"sequence' not in text


def _count_skipped(record: logging.LogRecord) -> bool:
    """Logging filter: record a failure when upstream skips an input."""
    from . import rowpair, stack

    what, _, why = record.getMessage().partition(": ")
    if what == "Run inference failed":
        for path, error in ast.literal_eval(why).items():
            if not _no_input(path):
                stack.item_featurisation_failed({"sample_name": path}, error)
    elif (
        what == "Dataloader initialization failed"
        or what.startswith("Data error for ")
        and not rowpair.is_rank_process()
    ):
        # Rank processes already record their data errors in rowpair.py.
        stack.item_featurisation_failed({"sample_name": what.partition(" for ")[2] or None}, why.partition("\n")[0])
    elif (
        record.levelno >= logging.ERROR
        and what.startswith("[Rank ")
        and not any(item.get("failed") for item in stack.items()[-1:])
    ):
        stack.item_featurisation_failed(
            {"sample_name": what.partition("] ")[2].removesuffix(" failed")},
            why.partition("\n")[0],
            "outside_the_model",
        )
    return True


def cmd_pred(argv: List[str]) -> int:
    p = _parser("pred")
    args, stock_args = p.parse_known_args(argv)
    mode = _effective_mode(args)
    det = _effective_det(args)
    allow = _effective_allow_partial(args)
    n_gpu = _effective_n_gpu(args)
    refused = _admit_n_gpu(n_gpu, mode)  # Check --n_gpu before loading any weights.
    if refused:
        R.log(R.exit_line(mode, EXIT_NOT_ACTIVE, n_gpu))
        return EXIT_NOT_ACTIVE
    why = remote_msa.check(os.environ, ["pred", *stock_args])
    if why:
        R.log(R.not_active_line(why))
        R.log(R.exit_line(mode, EXIT_NOT_ACTIVE, n_gpu))
        return EXIT_NOT_ACTIVE
    try:
        K.frozen_weights_check(argv=stock_args)  # Check the weights files, failing if one is missing.
    except K.FrozenWeightsError as e:
        R.log(R.not_active_line(f"model weights check failed: {e}"))
        return EXIT_NOT_ACTIVE
    if mode == "off":
        from . import ablation as A

        if A.requested():
            R.log(R.not_active_line(A.off_refusal(A.requested())))
            R.log(R.exit_line(mode, EXIT_NOT_ACTIVE, n_gpu))
            return EXIT_NOT_ACTIVE
        return _run_stock(stock_args, det)
    from . import rowpair

    if n_gpu > 1 and not rowpair.is_rank_process():  # Launcher process: start one rank process per GPU.
        return _run_ranks(n_gpu, argv, _out_dir(stock_args), mode)
    import protenix_v1_opt
    from . import stack

    try:
        protenix_v1_opt.enable(mode, strict=True, det=det, allow_partial=allow, n_gpu=n_gpu)
    except protenix_v1_opt.ActivationError:
        R.log(R.exit_line(mode, EXIT_NOT_ACTIVE, n_gpu))
        return EXIT_NOT_ACTIVE
    from runner.batch_inference import protenix_cli

    if rowpair.is_rank_process():
        upstream = sys.modules["runner.batch_inference"]
        upstream.preprocess_input = rowpair.prepared_by_rank0(upstream.preprocess_input)
    for name in ("runner.inference", "runner.batch_inference"):
        logging.getLogger(name).addFilter(_count_skipped)
    rc = EXIT_OK
    try:
        protenix_cli.main(args=["pred"] + stock_args, prog_name="protenix", standalone_mode=False)
        rowpair.end_of_run()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (EXIT_OK if e.code is None else EXIT_FAIL)
    except protenix_v1_opt.ActivationError as e:
        if stack.status().get("reason") != str(e):
            R.log(R.not_active_line(str(e)))
        rc = EXIT_NOT_ACTIVE
    except Exception as e:  # With standalone_mode=False, click raises its usage errors.
        if not type(e).__module__.startswith("click"):
            raise
        print(f"protenix pred: {e}", file=sys.stderr, flush=True)
        rc = EXIT_USAGE
    rep = stack.refresh_levers()
    if rc == EXIT_OK and not rep.get("active"):
        R.log(R.not_active_line("at exit: the Protenix runner was never built, so no optimizations were applied"))
        rc = EXIT_NOT_ACTIVE
    res = M.resolve(mode)
    v = R.verdict(rep, res.trimul, res.levers, allow, run_ok=(rc == EXIT_OK and bool(rep.get("active"))))
    R.log_exit_lines(v, rep)
    if v["exit_code"] is not None:
        rc = v["exit_code"]
    # Exit 1 on a failed or unfinished item, even if upstream's CLI returned 0.
    rc = R.items_exit_code(rc, rep.get("items_census"))
    if rc != 0 or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log(R.exit_line(mode, rc, n_gpu))
    return rc


def _relay_lost(logs: List[str]) -> None:
    """Print other ranks' warnings about optimizations they couldn't use.

    Otherwise, only rank 0's output is shown.
    """
    shown, *others = (
        [
            line
            for line in Path(log).read_text(errors="replace").splitlines()
            if "couldn't use these optimizations" in line
        ]
        for log in logs
    )
    for line in dict.fromkeys(line for lines in others for line in lines if line not in shown):
        R.log(line)


def _run_ranks(n_gpu: int, argv: List[str], out_dir: str, mode: str) -> int:
    """Launch `n_gpu` rank processes and return the run's exit code."""
    from . import ngpu, rowpair

    t0 = time.time()
    try:
        # Export multi-GPU settings the caller has not set, so every rank inherits them.
        ngpu.large_input_regime(os.environ)
        recs = rowpair.run_ranks(n_gpu, argv, out_dir)
        rc = int(next((r.get("rc", EXIT_FAIL) for r in recs if r.get("rank") == 0), EXIT_FAIL) or 0)
        if rc == 0:  # Fail unless every rank reports running sharded across `n_gpu` devices.
            try:
                ngpu.assert_ranks_report(n_gpu, [rowpair.rank_log(out_dir, r) for r in range(len(recs))])
                _relay_lost([rowpair.rank_log(out_dir, r) for r in range(len(recs))])
            except ngpu.NG.NGpuRefused as e:
                R.log(R.not_active_line(str(e.reason)))
                rc = EXIT_NOT_ACTIVE
    except rowpair.L.RankFailed as e:
        R.log(rowpair.rank_failed_line(e))
        code = getattr(e, "exitcode", None)
        rc = code if isinstance(code, int) and code > 0 else EXIT_FAIL
    except rowpair.D.RowpairRefused as e:
        R.log(R.not_active_line(str(getattr(e, "reason", e))))
        rc = EXIT_NOT_ACTIVE
    except ngpu.NG.NGpuRefused as e:
        R.log(R.not_active_line(str(e.reason)))
        rc = EXIT_NOT_ACTIVE
    if rc != 0 or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log(
            f"{R.PREFIX} ROWPAIR event=ranks_done n_gpu={n_gpu} rc={rc} wall_s={round(time.time() - t0, 1)} "
            f"logs={os.path.join(out_dir, 'rowpair')}"
        )
    if rc != 0 or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log(R.exit_line(mode, rc, n_gpu))
    return rc


def dry_run_report(mode: str, det: bool = False, allow_partial: bool = False, n_gpu: int = 1) -> dict:
    """Return the resolved mode and its checks on this machine, without enabling anything."""
    from . import ngpu, stack

    rep = {
        "mode": mode,
        "det": bool(det),
        "allow_partial": bool(allow_partial),
        "partial": [],
        "package_version": __version__,
        "kit": K.kit_home(),
        "protenix_version": stack.dist_version("protenix"),
        **ngpu.record(n_gpu),
    }
    try:
        ngpu.admit(n_gpu, mode)
        ngpu_reasons = []
    except ngpu.NG.NGpuRefused as e:
        ngpu_reasons = [str(e.reason)]
    if mode == "off":
        from . import ablation as A

        abl_reasons = [A.off_refusal(A.requested())] if A.requested() else []
        rep.update(
            arm=M.STOCK_ARM,
            gates=ngpu_reasons + abl_reasons,
            ok=not (ngpu_reasons or abl_reasons),
            stock_env_violations=stack.stock_env_violations(),
        )
        return rep
    try:
        res = M.resolve(mode)
    except RuntimeError as e:
        rep.update(gates=ngpu_reasons + [f"mode {mode}: {e}"], ok=False)
        return rep
    rep.update(arm=res.arm, line=res.line, tier=res.tier, trimul=res.trimul, levers=list(res.levers))
    if res.capped or res.graph_cap:
        rep.update(levers_capped=list(res.capped), graph_cap=res.graph_cap)
    if res.ablated:
        rep.update(levers_ablated=list(res.ablated), mode_arm=res.mode_arm)
    # `check` rehashes the weights and updates the cached checksum.
    reasons = ngpu_reasons + stack.gates(res, det, refresh_weights=True)
    rep.update(gates=reasons, ok=not reasons, gpu=stack.torch_gpu_info(), kit_files=K.check_files())
    return rep


def cmd_check(argv: List[str]) -> int:
    p = _parser("check")
    args = p.parse_args(argv)
    mode = _effective_mode(args)
    n_gpu = _effective_n_gpu(args)
    rep = dry_run_report(mode, _effective_det(args), _effective_allow_partial(args), n_gpu)
    print(json.dumps(rep, indent=1, default=str))
    if not rep["ok"]:
        R.log(R.not_active_line("; ".join(rep["gates"])))
    rc = EXIT_OK if rep["ok"] else EXIT_NOT_ACTIVE
    if rc or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        R.log(R.exit_line(mode, rc, n_gpu))
    else:
        R.log(f"{R.PREFIX} Check finished.")
    return rc


WARM_INPUT = "p995_1brs"  # Input for `warm`: the bundled 1BRS example, one seed, one sample.
WARM_SEEDS = "101"
WARM_SAMPLE = "1"


def kit_input_json(name: str, work_dir: str) -> str:
    """Copy a bundled input to `work_dir`, making relative MSA directories absolute."""
    kit = K.kit_home()
    src = os.path.join(kit, "inputs", f"{name}.json")
    if not os.path.isfile(src):
        raise CliError(f"kit input {name!r} not found in {os.path.join(kit, 'inputs')}")
    with open(src, "r", encoding="utf-8") as fh:
        items = json.load(fh)
    for item in items:
        for entry in item.get("sequences", []):
            msa = (entry.get("proteinChain") or {}).get("msa") or {}
            d = msa.get("precomputed_msa_dir")
            if d and not os.path.isabs(d):
                d = os.path.join(K.tree_home(), d)
                if not os.path.isdir(d):
                    raise CliError(f"kit input {name!r}: MSA directory {d} does not exist")
                msa["precomputed_msa_dir"] = d
    dst = os.path.join(work_dir, "inputs", f"{name}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(items, fh, indent=1)
    return dst


def cmd_warm(argv: List[str]) -> int:
    p = _parser("warm")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args(argv)
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    js = kit_input_json(WARM_INPUT, tempfile.mkdtemp(prefix="protenix_v1_opt_warm_"))
    fwd = ["--input", js, "--out_dir", out, "--seeds", WARM_SEEDS, "--sample", WARM_SAMPLE, "--use_msa", "true"]
    modeargs = (
        (["--mode", args.mode] if args.mode else [])
        + (["--det", args.det] if args.det is not None else [])
        + [R.ALLOW_PARTIAL_FLAG]
        + (["--n_gpu", str(args.n_gpu)] if args.n_gpu is not None else [])
    )
    R.log(f"{R.PREFIX} Warming up with a test input. Ignore its scores.")
    return cmd_pred(modeargs + fwd)


COMMANDS = {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm}


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"protenix-v1-opt: unknown command {cmd!r}\n{USAGE}", file=sys.stderr)
        return 2
    try:
        return int(COMMANDS[cmd](rest) or 0)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    except CliError as e:
        print(f"protenix-v1-opt {cmd}: {e}", file=sys.stderr)
        return e.code
    except ValueError as e:
        print(f"protenix-v1-opt {cmd}: {e}", file=sys.stderr)
        return 2
