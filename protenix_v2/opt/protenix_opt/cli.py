"""Command-line entry point for the Protenix kit.

Usage:
    python -m protenix_opt {pred,check,warm} [--mode exact|fast|big|off] ...

If an optimization fails to activate, `pred` warns and may continue without it. The command exits
with code 3 instead of 0 if the results may be wrong.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

from . import _core  # noqa: F401
from . import _frozen, det, manifest, outputs, remote_msa, report, tp
from opt_core import stock_proof as _proof
from opt_core.process import sigterm_on_parent_exit
from opt_core.report import EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE

PROG = "python -m protenix_opt"
DEFAULT_MODES = ("exact", "fast", "big", "off")
DEFAULT_MODE = "fast"
LEVER_REPORT_NAME = "opt_lever_report.jsonl"


def records_dir() -> str:
    """Create a temporary directory for run records, outside the output directory."""
    import tempfile

    d = tempfile.mkdtemp(prefix="protenix_opt_records_")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{report.PREFIX} records: {d} ({LEVER_REPORT_NAME}, {tp.PHASE_LOG_DIR}/)", file=sys.stderr, flush=True)
    return d


STOCK_PROOF_NAME = "stock_env_proof.json"  # File where the `off` subprocess records its environment check.


USAGE = f"""usage: {PROG} <command> [--mode exact|fast|big|off] ...

commands
  pred    [--mode exact|fast|big|off] [--det 0|1] <`protenix pred` arguments>
          Run `protenix pred` with the optimizations of the selected mode. With --mode off, run the original
          Protenix in a clean subprocess. The output directory contains only the usual Protenix files.
          All Protenix options (--seeds, --cycle, --step, --sample, --dtype, ...) are passed through unchanged
          and keep their defaults.
          --det 1 enables deterministic settings in any mode, including off:
          {' '.join(f'{k}={v}' for k, v in det.DET_ENV.items())} and a deterministic scatter. Default: --det 0.
          If an optimization cannot start, pred prints a WARNING and continues without it. On one GPU, it may continue
          without any speedups instead. On several GPUs, it may stop.
          pred exits with code 3 if the results may be wrong. An untested environment is reported but does not stop the run.
  check   [--mode exact|fast|big|off] [--det 0|1] [--json]
          Check the required versions and the GPU, and show what would be enabled, without running a prediction.
          With --det 1, also check the requirements for deterministic runs (DET lines).
          Exits with code 3 if the mode cannot be enabled, even if pred could run without optimizations.
          Also checks whether PROTENIX_OPT=<mode> works with the `protenix` command. Prints CHECK FAIL and exits
          with code 1 if this package is installed but the interpreter that runs `protenix` does not import it.
          Prints only a note if the package is on PYTHONPATH but not installed.
  warm    [--mode exact|fast|big|off] [--det 0|1] [--out_dir DIR]
          Compile the kernels for the mode ahead of time by running one small prediction on the bundled example
          (warm_input.json: one 76-residue chain, no MSA) with --cycle 1 --step 2 --sample 1.
          --out_dir defaults to a new temporary directory. Other Protenix options are not accepted.
          Exit codes are the same as for pred.

exit codes:
  0  success
  1  outputs are missing, a score is NaN, or a check failed (--det requirements, console script)
  2  usage error
  3  setup error, mode not enabled, or a check found that the results may be wrong
  Otherwise, pred and warm return the Protenix exit code.
"""


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def valid_modes(core=None) -> tuple[str, ...]:
    modes = getattr(core, "MODES", None) if core is not None else None
    return tuple(modes) if isinstance(modes, dict) and modes else DEFAULT_MODES


def check_mode(core, mode: str) -> str:
    modes = valid_modes(core)
    if mode not in modes:
        raise CliError(f"unknown --mode {mode!r} (choose from {', '.join(modes)})")
    return mode


def activate(core, mode: str, dry_run: bool = False, det_level: int | None = None) -> dict:
    """Enable a mode, or dry-run it, and return the activation report.

    Exceptions become an inactive report instead of a traceback.
    """
    from . import stack

    try:
        if dry_run:
            rep = stack.activate(mode, dry_run=True, det=True if det_level else None)
        else:
            rep = core.enable(mode)
    except Exception as e:  # noqa: BLE001
        return {"active": False, "mode": mode, "reason": f"protenix_opt.enable({mode!r}) raised {e!r}"}
    if not isinstance(rep, dict):
        return {
            "active": False,
            "mode": mode,
            "reason": f"protenix_opt.enable({mode!r}) returned {type(rep).__name__}, not the activation report dict",
        }
    rep.setdefault("mode", mode)
    return rep


def split_option(argv: list[str], option: str, values: str) -> tuple[str | None, list[str]]:
    """Remove every `option X` or `option=X` from argv and return (last value, rest)."""
    value = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == option:
            if i + 1 >= len(argv):
                raise CliError(f"{option} needs a value ({values})")
            value = argv[i + 1]
            i += 2
            continue
        if a.startswith(option + "="):
            value = a.split("=", 1)[1]
            i += 1
            continue
        rest.append(a)
        i += 1
    return value, rest


def split_mode(argv: list[str], default: str | None = DEFAULT_MODE) -> tuple[str | None, list[str]]:
    mode, rest = split_option(argv, "--mode", "exact|fast|big|off")
    return (mode if mode is not None else default), rest


def split_det(argv: list[str], default: int = det.DEFAULT) -> tuple[int, list[str]]:
    raw, rest = split_option(argv, "--det", "|".join(str(l) for l in det.LEVELS))
    if raw is None:
        return default, rest
    try:
        level = int(raw)
    except ValueError:
        raise CliError(f"--det {raw!r}: expected {'|'.join(str(l) for l in det.LEVELS)}") from None
    if level not in det.LEVELS:
        raise CliError(f"--det {level}: expected {'|'.join(str(l) for l in det.LEVELS)}")
    return level, rest


EXIT_GATE_CLI = "cli"


def outputs_gate(
    out_dir: str | None, params: dict | None, rc: int, failures: list | None = None, before: dict | None = None
) -> tuple[dict, int]:
    """Count the outputs that `params` requests and return (counts, rc).

    A zero exit code with incomplete outputs becomes EXIT_FAIL.
    """
    cen = outputs.census(out_dir, params, before)
    # Subfolders may hold JSON files that aren't inputs, so ignore upstream's failure to read them.
    if failures and os.path.isdir(folder := (params or {}).get("input") or ""):
        inputs = set(map(os.path.abspath, outputs.files_in(folder)))
        failures = [
            f
            for f in failures
            if f["reason_class"] != "file"
            or any(os.path.dirname(os.path.abspath(path)) == os.path.abspath(folder) for path in f["files"])
            or inputs.intersection(map(os.path.abspath, f["files"]))
        ]
        # With --use_msa false, each entry of such a file fails instead, and again if upstream has removed its ERR folder.
        # outputs.entries still reports files that look like inputs.
        lack_sequences = {f["item"] for f in failures if f["text"].startswith("'sequences'")}
        expected = ("'sequences'", "[Errno 2]")
        failures = [f for f in failures if not (f["item"] in lack_sequences and f["text"].startswith(expected))]
    if failures:
        cen["failures"] = list(failures)
    print(outputs.line(cen, report.PREFIX), file=sys.stderr, flush=True)
    if failures and cen["status"] == "complete":
        print(f"{report.PREFIX} ERROR: an input failed (see above).", file=sys.stderr, flush=True)
    if rc == 0 and (cen["status"] != "complete" or failures or remote_msa.FAILED):
        return cen, EXIT_FAIL
    return cen, rc


def partial_gate(rep: dict, when: str) -> bool:
    """Print why and return False if the mode activated only partly."""
    if not rep.get("partial"):
        return True
    print(report.partial_refusal_line(rep, when), file=sys.stderr, flush=True)
    return False


def layer_norm_works() -> bool:
    """Check Protenix's LayerNorm against PyTorch's on this GPU.

    The fused LayerNorm can fail silently on a GPU that it wasn't built for.
    """
    layers, torch = sys.modules.get("protenix.model.triangular.layers"), sys.modules.get("torch")
    if not (getattr(layers, "fastln_is_installed", False) and torch.cuda.is_available()):
        return True
    try:
        x = torch.arange(8 * 128, dtype=torch.float32, device="cuda").sin().view(8, 128)
        expected, fused = torch.nn.functional.layer_norm(x, (128,)), layers.LayerNorm(128).cuda()
    except RuntimeError as e:
        print(f"{report.PREFIX} ERROR: can't use the GPU: {e}", file=sys.stderr, flush=True)
        return False
    with contextlib.suppress(RuntimeError), torch.no_grad():
        if torch.allclose(fused(x), expected, atol=1e-3):
            return True
    print(
        f"{report.PREFIX} ERROR: Protenix's fused LayerNorm doesn't work on this GPU. Rebuild it (see STOCK.md), or "
        "set LAYERNORM_TYPE=torch, and run again.",
        file=sys.stderr,
        flush=True,
    )
    return False


def edited_files() -> list[str]:
    """Return upstream source files that differ from the pinned wheel."""
    import runpy
    from . import digest_memo, stack

    wheel = os.path.join(stack.tree_home(), stack.pins()["wheel"]["file"])
    init = getattr(sys.modules.get("protenix"), "__file__", None)
    if not (init and os.path.isfile(wheel)):
        return []
    root = os.path.dirname(os.path.dirname(init))
    record = runpy.run_path(os.path.join(os.path.dirname(wheel), "check_pins.py"))["wheel_record"](wheel)
    return [
        name
        for name, sha256 in record.items()
        if name.startswith(("protenix/", "runner/", "configs/configs_"))
        and os.path.isfile(path := os.path.join(root, name))
        and digest_memo.sha256_file(path) != sha256
    ]


def only_lost_speed(rep: dict, when: str) -> bool:
    """Return False if the run's results may be wrong."""
    from opt_core import lost
    from . import runner_seam, stack
    from .registry import LEVERS

    why = rep.get("fallback_reasons") or {}
    if runner_seam.patched():
        no_model = rep.get("partial") and not runner_seam.state()["runners"]
    else:  # Multi-GPU launchers build no model.
        no_model = (
            rep.get("partial")
            and rep.get("n_gpu", 1) == 1
            and stack.instance_check() == {"n": 0, "method": "counted", "built": 0}
        )
    if no_model or ((rep.get("big") or {}).get("exit") or {}).get("no_item_unit"):
        print(f"{report.PREFIX} ERROR: nothing was predicted.", file=sys.stderr, flush=True)
        return False
    # Results may be wrong if a rank left no record, used the wrong precision or ran different code,
    # or the sampler's CUDA graph failed its self-test.
    if rep.get("ranks_differ") or any(
        name not in LEVERS or "prep_poison=failed" in str(why.get(name)) for name in rep.get("levers_fallback") or ()
    ):
        return partial_gate(rep, when)
    if rep.get("partial") and (edited := edited_files()):
        report.warn_of_lost(rep)
        print(
            f"{report.PREFIX} ERROR: Protenix's {edited[0]} was edited, and the optimizations may have ignored that "
            "edit. Use --mode off to run the edited code.",
            file=sys.stderr,
            flush=True,
        )
        return False
    lost.repeat()
    report.warn_of_lost(rep)
    return True


def det_env() -> None:
    """Check preconditions and export deterministic settings before protenix is imported."""
    if problems := det.plan()["problems"]:
        raise CliError("cannot use --det 1: " + "; ".join(problems), EXIT_FAIL)
    det.apply_env()


def stock_cli():
    """Return the upstream `protenix` click group."""
    try:
        from runner.batch_inference import protenix_cli
    except ImportError as e:
        raise CliError(f"failed to import the Protenix CLI (runner.batch_inference): {e!r}", EXIT_NOT_ACTIVE) from e
    return protenix_cli


def stock_pred_params(rest: list[str]) -> tuple[dict | None, str | None]:
    """Parse `rest` with upstream's pred parser and return (params, error)."""
    try:
        cmd = stock_cli().commands["pred"]
        ctx = cmd.make_context("pred", list(rest), resilient_parsing=True)
        return dict(ctx.params), None
    except CliError:
        raise
    except Exception as e:  # noqa: BLE001
        return None, f"failed to parse the `protenix pred` arguments: {e!r}"


def run_stock_cli(args: list[str]) -> int:
    cli = stock_cli()
    from . import phase_timing

    phase_timing.install()
    try:
        cli.main(args=list(args), prog_name="protenix", standalone_mode=True)
    except SystemExit as e:
        code = e.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    return 0


def stock_env_names(environ, keep: tuple[str, ...] = ()) -> list[str]:
    from . import stack

    return [k for k in _proof.forbidden(environ, stack.stock_env_absent()) if k not in keep]


def strip_stock_env(environ, keep: tuple[str, ...] = ()) -> list[str]:
    names = stock_env_names(environ, keep)
    for k in names:
        environ.pop(k, None)
    return names


def stock_command(
    rest: list[str], proof_path: str, environ: dict | None = None, det_exception: dict | None = None
) -> tuple[list[str], dict, dict]:
    """Build the command and cleaned environment for the `off` subprocess.

    Returns (command, env, stripped).
    """
    from . import stack

    environ = os.environ if environ is None else environ
    absent = stack.stock_env_absent()
    kit_dirs = stack.kit_class_dirs()
    env, stripped_names = _proof.strip_env(environ, absent)
    kept, stripped_entries = _proof.strip_pythonpath(environ.get("PYTHONPATH"), kit_dirs)
    keep = [p for p in kept.split(os.pathsep) if p] if kept else []
    if det_exception:
        env.update(det_exception["env"])
        keep = list(det_exception["pythonpath"]) + [p for p in keep if p not in det_exception["pythonpath"]]
    cmd = _proof.stock_command(
        sys.executable,
        "protenix_opt.stock_pred",
        proof_json=proof_path,
        env_absent=absent,
        kit_dirs=kit_dirs,
        args=["pred", *rest],
        det=det_exception,
    )
    stripped = {
        "env": sorted(k for k in stripped_names if k not in env),
        "pythonpath": [p for p in stripped_entries if p not in keep],
    }
    if keep:
        env["PYTHONPATH"] = os.pathsep.join(keep)
    else:
        env.pop("PYTHONPATH", None)
    return cmd, env, stripped


def stock_pred_route(core, rest: list[str], record: dict | None = None, level: int = 0) -> int:
    """Run upstream `pred` in a clean subprocess that verifies its environment."""
    rep = activate(core, "off")
    if rep.get("refused") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        report.log_activation(rep)
    if rep.get("refused"):
        return EXIT_NOT_ACTIVE
    params, perr = stock_pred_params(rest)
    out_dir = (params or {}).get("out_dir")
    proof_path = os.path.join(tempfile.mkdtemp(prefix="protenix_opt_stock_"), STOCK_PROOF_NAME)
    exception = det.stock_exception() if level else None
    cmd, env, stripped = stock_command(rest, proof_path, det_exception=exception)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{report.PREFIX} Running the original Protenix in a subprocess: {' '.join(cmd[:4])} ... (removed "
            f"{','.join(stripped['env']) or 'nothing'} from the environment and "
            f"{','.join(stripped['pythonpath']) or 'nothing'} from PYTHONPATH"
            + (
                (
                    f"; added for --det 1: {' '.join(f'{k}={v}' for k, v in exception['env'].items())} "
                    f"PYTHONPATH+={':'.join(exception['pythonpath'])}"
                )
                if exception
                else ""
            )
            + ")",
            file=sys.stderr,
            flush=True,
        )
    before = outputs.before_run(params)
    rc = subprocess.call(cmd, env=env, preexec_fn=sigterm_on_parent_exit())
    failures = None
    with contextlib.suppress(OSError, ValueError), open(proof_path, encoding="utf-8") as proof:
        failures = json.load(proof).get("failures")
    cen, rc = outputs_gate(out_dir, params, rc, failures, before)
    return rc


def tp_pred_route(core, n: int, rest: list[str], record: dict, level: int) -> int:
    """Launch a multi-GPU `pred --mode big` run and check its ranks and outputs."""
    from . import stack

    stack._disarm_autoload()
    pf = tp.preflight(n)
    if not pf["ok"]:
        print(
            f"{report.PREFIX} NOT ACTIVE: {pf['reason']} (mode={tp.LINE_MODE} line={tp.LINE})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_ACTIVE
    report.SHOW_DRY_RUN = os.environ.get("MODEL_OPT_VERBOSE") == "1"
    rep = activate(core, tp.BASE_MODE, dry_run=True, det_level=level)
    if rep.get("env") is None:
        report.log_activation(rep)
        return EXIT_NOT_ACTIVE
    if too_old_for_ranks(rep):
        print(f"{report.PREFIX} WARNING: this GPU is too old for --n_gpu, so this run uses one GPU.", file=sys.stderr)
        return _pred_routes(core, tp.LINE_MODE, 1, rest, record, level)
    if not ranks_can_start(rep):
        return EXIT_NOT_ACTIVE
    params, perr = stock_pred_params(rest)
    out_dir = (params or {}).get("out_dir")
    if not out_dir:
        raise CliError(f"multi-GPU runs require --out_dir: {perr or 'no out_dir found in the Protenix arguments'}")
    why = tp.gate_refusal()
    if why:
        print(
            f"{report.PREFIX} NOT ACTIVE: {why} (mode={tp.LINE_MODE} line={tp.LINE} {tp.active_fields(n)})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_ACTIVE
    rec_dir = records_dir()
    env, seed_word, seed_fields = tp.launch_env(n, rec_dir, exports=rep.get("env"), det_level=level)
    rep = dict(
        rep,
        mode=tp.LINE_MODE,
        line=tp.LINE,
        base_mode=tp.BASE_MODE,
        n_gpu=n,
        sharding=tp.SCHEME,
        active=True,
        dry_run=False,
        gates=dict(tp.TP_GATES),
        census={k: list(v) for k, v in tp.CENSUS.items()},
        **seed_fields,
    )
    print(
        report.shortened(tp.active_line(report.PREFIX, n, rep, det_level=level, hashseed=seed_word)),
        file=sys.stderr,
        flush=True,
    )
    inp = tp.input_path(rest)
    toks = tp.item_tokens(inp) if inp and os.path.exists(inp) else []
    if params.get("need_atom_confidence"):  # Other ranks wait while rank 0 writes the large `full_data` files.
        env.setdefault(
            "ROWPAIR_NCCL_TIMEOUT_S",
            str(tp.PG_TIMEOUT_S + max(toks, default=0) ** 2 * (params.get("sample") or 5) // 100_000),
        )
    if inp and os.path.isdir(inp):
        # Ranks default to this block, but the `tp.events` call below gets it from `env`.
        env.setdefault(tp.ENV_BLOCK, str(tp.BLOCKS[0]))
    elif inp and os.path.isfile(inp):
        block, why = tp.block_for(toks, n)
        if block is None:
            print(
                f"{report.PREFIX} NOT ACTIVE: {why} (mode={tp.LINE_MODE} line={tp.LINE} {tp.active_fields(n)})",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_NOT_ACTIVE
        env[tp.ENV_BLOCK] = str(block)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{report.PREFIX} TP-LAYOUT items={len(toks)} tokens_min={min(toks)} tokens_max={max(toks)} n_gpu={n} "
                f"block={block} {tp.rows_line(toks, n, block)} ({why})",
                file=sys.stderr,
                flush=True,
            )
    if level:
        env.update(det.DET_ENV)
    before = outputs.before_run(params)
    rc, log_path = tp.run(n, rest, rec_dir, env=env)
    remote_msa.add_failures(log_path)
    ev = tp.events(rec_dir, n, block=int(env[tp.ENV_BLOCK]) if env.get(tp.ENV_BLOCK) else None)
    from .runner_hooks import logged_failures

    cen, rc = outputs_gate(out_dir, params, rc, logged_failures(log_path), before)
    if rc == 0 and not ev["ok"]:
        rc = EXIT_FAIL
    rep = tp.reconcile_ranks(rep, env["PTX_LEVER_REPORT"], n)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(tp.execution_line(report.PREFIX, rep), file=sys.stderr, flush=True)
    if rc != 0 or not ev["ok"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(tp.final_line(report.PREFIX, rep, ev, n), file=sys.stderr, flush=True)
    if not only_lost_speed(rep, "after the run, as reported by the ranks"):
        rc = EXIT_NOT_ACTIVE if rc == 0 else rc
    return rc


def weights_note(refresh: bool = False) -> dict:
    """Report, without failing, whether the checkpoint matches the pinned hash."""
    from . import stack

    ws = manifest.weights_status((stack.pins().get("checkpoint") or {}).get("sha256"), refresh=refresh)
    if refresh or ws["digest"] != "pinned" or ws.get("memo_note") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{report.PREFIX} {ws['line']}", file=sys.stderr, flush=True)
    return ws


def cmd_pred(argv: list[str]) -> int:
    mode, rest = split_mode(argv)
    level, rest = split_det(rest)  # Remove our own options first, since the upstream parser rejects them.
    try:
        n_gpu_flag, rest = tp.split_n_gpu(rest)
        n_gpu, _selector = tp.selection(n_gpu_flag)
    except tp.TpError as e:
        raise CliError(str(e))
    if any(a in ("-h", "--help") for a in rest):
        from . import stack

        # Disable the autoload hook so that importing the upstream CLI enables no optimizations.
        stack._disarm_autoload()
        print(
            f"{PROG} pred [--mode exact|fast|big|off] [{tp.FLAG_NGPU} P] [--det 0|1] <`protenix pred` arguments>. The "
            "Protenix arguments are:",
            file=sys.stderr,
        )
        return run_stock_cli(["pred", "--help"])
    record = {}
    import protenix_opt as core

    check_mode(core, mode)
    why = tp.refusal(mode, n_gpu)
    if why:
        raise CliError(why)
    why = _frozen.check(os.environ, rest)
    if why:
        print(f"{report.PREFIX} NOT ACTIVE: {why}", file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    if why := remote_msa.check(os.environ, ["pred", *rest]):
        print(f"{report.PREFIX} NOT ACTIVE: {why}", file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    if (model := _frozen.effective(rest)["model_name"]) == manifest.CHECKPOINT_NAME:
        if (root := os.environ.get(_frozen.ROOT_ENV)) and not os.path.isfile(
            checkpoint := os.path.join(root, manifest.CHECKPOINT_RELPATH)
        ):
            print(
                f"{report.PREFIX} NOT ACTIVE: the checkpoint is missing. If you have the weights and may use them, "
                f"save them as {checkpoint}",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_NOT_ACTIVE
        weights_note()
    else:
        print(
            f"{report.PREFIX} WARNING: this run uses {model}, not Protenix v2. For v2, pass --model_name "
            f"{manifest.CHECKPOINT_NAME}",
            file=sys.stderr,
            flush=True,
        )
    if level:
        det_env()
    return _pred_routes(core, mode, n_gpu, rest, record, level)


RUNS_WITHOUT = (
    "fastln_prebuilt", "lazy_init", "lever_report", "ln_core", "stackgraph", "triatt_prologue_cuda",
    "sampler_admit", "sampler_graph", "sampler_graph_cache_policy", "sampler_prep", "sampler_reach",
)


def needed_but_lost(rep: dict) -> list[str]:
    return [name for name in rep.get("levers_fallback") or () if name not in RUNS_WITHOUT]


def can_start(rep: dict, when: str) -> bool:
    return not needed_but_lost(rep) or partial_gate(rep, when)


def too_old_for_ranks(rep: dict) -> bool:
    return float((rep.get("gpu") or {}).get("cc") or 8) < 8


def ranks_can_start(rep: dict) -> bool:
    """Check whether a multi-GPU run can start."""
    from .registry import BLK2_LEVERS

    if too_old_for_ranks(rep):
        print(
            f"{report.PREFIX} NOT ACTIVE: this GPU is too old for --n_gpu. Run on one GPU.", file=sys.stderr, flush=True
        )
        return False
    # Some GPUs can't run the kit's Pairformer block kernels, but multi-GPU runs never use them.
    rep = dict(rep, levers_fallback=[name for name in rep.get("levers_fallback") or () if name not in BLK2_LEVERS])
    return can_start(rep, f"dry run of the base mode {tp.BASE_MODE}")


def unoptimized_route(mode: str, rest: list[str], level: int, environ: dict, cause: str) -> int:
    """Predict without speedups in a new interpreter.

    This process may already have applied some optimizations.
    """
    from . import stack

    # Big mode's memory savings need none of our kernels, so keep them if they installed and Protenix is unedited.
    line = getattr(sys.modules.get("protenix_opt.big"), "LINE", ())
    installed = line and set(line) <= set(stack.status().get("levers_applied") or ()) and not cause.startswith(line)
    savings = "savings" if installed and not edited_files() else ""
    _, env, _ = stock_command(
        rest, os.devnull, environ, det.stock_exception() if level or det.is_det(environ) else None
    )
    # Put the working directory on sys.path only if this process has it there.
    safe_path = [] if {"", os.getcwd()} & set(sys.path) else ["-P"]
    imported = getattr(sys.modules.get("protenix"), "__file__", None) or ""
    cmd = [sys.executable, *safe_path, "-m", "protenix_opt.unoptimized", mode, cause[:2000], imported, savings, *rest]
    if (
        getattr(sys.modules["__main__"], "__package__", None) == __package__
        or os.path.basename((sys.argv or [""])[0]) == "protenix-opt"
    ):
        sys.stdout.flush()
        sys.stderr.flush()
        # Replace this process to free its GPU memory.
        # Skip this when another program called main(), since exec would replace that program.
        os.execve(cmd[0], cmd, env)
    if remote_msa.would_lose_server(env, ["pred", *rest]):
        raise CliError(
            "this run can't use an MSA server set in Python, so nothing was run. Set the environment variable "
            f"{remote_msa.HOST_ENV} before starting Python"
        )
    return subprocess.call(cmd, env=env, preexec_fn=sigterm_on_parent_exit())


def _pred_routes(core, mode: str, n_gpu: int, rest: list[str], record: dict, level: int) -> int:
    """Dispatch `pred` to the multi-GPU, subprocess or in-process code path."""
    if tp.line_selected(mode, n_gpu):
        return tp_pred_route(core, n_gpu, rest, record, level)
    if mode == "off":
        return stock_pred_route(core, rest, record, level)
    from . import stack

    user_lever_report = os.environ.get("PTX_LEVER_REPORT")
    report.register_exit_tally()  # Register this first so it runs after the optimizations' exit hooks (atexit is LIFO).
    report.set_exit_gate(EXIT_GATE_CLI)
    rc = None
    out_dir = None
    perr = None
    params = None
    cen = None
    environ = dict(os.environ)  # Copy the environment before activation, which changes os.environ.
    rep = activate(core, mode)
    os.environ["PROTENIX_OPT"] = mode  # So that child processes autoload the same mode.
    report.log_activation(rep)
    if not rep.get("active"):
        if stack.status().get("cannot_start"):
            return unoptimized_route(mode, rest, level, environ, stack.status()["reason"])
        return EXIT_NOT_ACTIVE
    for name, why in (rep.get("fallback_reasons") or {}).items():
        if why == stack.NOT_APPLIED:  # Recheck against `environ`, since activation unsets some variables that were 0.
            rep["fallback_reasons"][name] = stack.why_not_applied(name, environ)
    if stack.why_inexact(mode) == stack.OTHER_TRITON:
        return unoptimized_route(mode, rest, level, environ, stack.OTHER_TRITON)
    if needed := needed_but_lost(rep):
        cause = "; ".join(f"{name}: {(rep.get('fallback_reasons') or {}).get(name)}" for name in needed)
        if stack.NO_BLK2_CELLS in cause:
            cause = f"the kit doesn't support this GPU ({rep['gpu']['name']})"
        return unoptimized_route(mode, rest, level, environ, cause)
    if rep.get("partial") and (edited := edited_files()):
        cause = "; ".join(f"{name}: {rep['fallback_reasons'].get(name)}" for name in rep["levers_fallback"])
        return unoptimized_route(
            mode,
            rest,
            level,
            environ,
            f"{cause}. The other optimizations might ignore the edit to Protenix's {edited[0]}, so the "
            "edited code runs without them",
        )
    if rep.get("partial") and not layer_norm_works():
        return EXIT_NOT_ACTIVE
    report.warn_of_lost(rep)
    params, perr = stock_pred_params(rest)
    out_dir = (params or {}).get("out_dir")
    rec_dir = records_dir()  # Records stay outside --out_dir, which holds only upstream's files.
    if not user_lever_report:
        os.environ["PTX_LEVER_REPORT"] = os.path.join(rec_dir, LEVER_REPORT_NAME)
    from . import runner_hooks, runner_seam

    runner_hooks.install_failure_record()
    before = outputs.before_run(params)
    try:
        rc = run_stock_cli(["pred", *rest])
    except runner_seam.CannotInstall as e:
        # CannotInstall is raised during model setup, before any search or prediction starts.
        return unoptimized_route(mode, rest, level, environ, str(e))
    cen, rc = outputs_gate(out_dir, params, rc, runner_hooks.failures(), before)
    rep = stack.reconcile(rep, stack.late_records(os.environ.get("PTX_LEVER_REPORT"), os.getpid()))
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(report.final_line(rep), file=sys.stderr, flush=True)
        report.log_lever_lines(rep)
    if (rep.get("partial") and not layer_norm_works()) or not only_lost_speed(rep, "after the run"):
        rc = EXIT_NOT_ACTIVE if rc == 0 else rc
    return rc


STOCK_CONSOLE_SCRIPT = "protenix"


def tp_check(core, n: int, a) -> int:
    pf = tp.preflight(n)
    rep = activate(core, tp.BASE_MODE, dry_run=True, det_level=a.det)
    report.log_activation(rep)
    ok = pf["ok"] and rep.get("env") is not None and ranks_can_start(rep)
    print(
        f"{report.PREFIX} {'DRY-RUN' if ok else 'NOT ACTIVE:'} mode={tp.LINE_MODE} line={tp.LINE} "
        f"{tp.active_fields(n)} impl={tp.IMPL} base={tp.BASE_MODE} "
        f"visible_gpus={pf.get('visible_gpus', 'unknown')} unit_files={pf.get('unit_files', 0)} "
        f"nccl={pf.get('nccl', 'unknown')} line_args={','.join(tp.LINE_ARGS)} strategy={tp.STRATEGY}"
        + ("" if pf["ok"] else f" reason={pf['reason']}"),
        file=sys.stderr,
        flush=True,
    )
    if a.json:
        print(json.dumps({"tp_preflight": pf, "base": rep}, indent=1, default=str))
    return EXIT_OK if ok else EXIT_NOT_ACTIVE


def console_script_interpreter(script: str) -> str | None:
    try:
        with open(script, "rb") as fh:
            first = fh.readline(200)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    line = first[2:].decode("utf-8", "replace").strip().split()
    if not line:
        return None
    if os.path.basename(line[0]) == "env" and len(line) > 1:
        return shutil.which(line[1]) or line[1]
    return line[0]


PACKAGE_DIST = "protenix_opt"
NOT_INSTALLED_REASON = (
    "protenix_opt is on PYTHONPATH but not installed (run.sh and python -m protenix_opt are not affected)"
)


def package_installed(name: str = PACKAGE_DIST) -> dict:
    import importlib.metadata

    try:
        return {"installed": True, "version": importlib.metadata.distribution(name).version}
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False, "version": None}


def check_console_script(core, script_name: str = STOCK_CONSOLE_SCRIPT) -> dict:
    """Check that the `protenix` script's interpreter imports this package."""
    ours = os.path.abspath(core.__file__)
    script = shutil.which(script_name)
    dist = package_installed()
    out = {
        "status": None,
        "script": script,
        "interpreter": None,
        "ours": sys.executable,
        "package": ours,
        "installed": dist["installed"],
        "version": dist["version"],
        "imports_this_package": None,
        "ok": None,
        "reason": None,
    }
    if script is None:
        out["status"] = "advisory"
        out["reason"] = (
            f"`{script_name}` command not found on PATH (needed for PROTENIX_OPT=<mode> {script_name} pred, but not "
            "for run.sh or python -m protenix_opt)"
        )
        return out
    interp = console_script_interpreter(script)
    out["interpreter"] = interp
    if interp is None:
        out["status"] = "advisory"
        out["reason"] = f"{script} is not a `#!` console script; its interpreter could not be read"
        return out
    try:
        r = subprocess.run(
            [interp, "-I", "-c", "import protenix_opt, os; print(os.path.abspath(protenix_opt.__file__))"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        theirs = r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired) as e:
        theirs = None
        r = None
        out["reason"] = f"could not run {interp}: {e!r}"
    out["imports_this_package"] = theirs is not None and os.path.realpath(theirs) == os.path.realpath(ours)
    if out["imports_this_package"]:
        out["status"], out["ok"] = "ok", True
        return out
    if not dist["installed"]:
        out["status"], out["ok"] = "advisory", None
        out["reason"] = NOT_INSTALLED_REASON + (f"; {out['reason']}" if out["reason"] else "")
        return out
    out["status"], out["ok"] = "fail", False
    if out["reason"] is None:
        if theirs is None:
            out["reason"] = (
                f"the `{script_name}` command on PATH ({script}) uses {interp}, which cannot import protenix_opt "
                f"(installed for {sys.executable}). PROTENIX_OPT=<mode> {script_name} pred would run the original "
                "Protenix with no optimizations and no warning. Install protenix_opt for the interpreter that runs "
                f"{script_name}: {interp} -m pip install -e {os.path.dirname(os.path.dirname(ours))}"
            )
        else:
            out["reason"] = (
                f"{interp} imports a different protenix_opt ({theirs}) than this one ({ours}). Keep only one "
                "installation per interpreter."
            )
    return out


def console_script_line(cs: dict) -> str | None:
    if cs["status"] == "fail":
        return f"{report.PREFIX} CHECK FAIL: {cs['reason']}"
    if cs["status"] == "advisory":
        return (
            f"{report.PREFIX} CHECK console script: selecting a mode with PROTENIX_OPT is unavailable: {cs['reason']}"
        )
    return None


def cmd_check(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog=f"{PROG} check", allow_abbrev=False)
    p.add_argument("--mode", default=DEFAULT_MODE)
    p.add_argument("--det", type=int, default=det.DEFAULT, choices=det.LEVELS, help="set to 1 to also check the requirements for deterministic runs (printed as DET lines)")
    p.add_argument("--json", action="store_true", help="also print the full activation report as JSON")
    p.add_argument(tp.FLAG_NGPU, type=int, default=None, help=f"number of GPUs (default: 1). With --mode {tp.LINE_MODE} and more than one GPU, checks the multi-GPU setup and does a dry run of the mode each GPU will use")
    a = p.parse_args(argv)
    import protenix_opt as core

    mode = check_mode(core, a.mode)
    try:
        n_gpu, _selector = tp.selection(a.n_gpu)
    except tp.TpError as e:
        raise CliError(str(e))
    why = tp.refusal(mode, n_gpu)
    if why:
        raise CliError(why)
    if tp.line_selected(mode, n_gpu):
        return tp_check(core, n_gpu, a)
    det_plan = det.plan() if a.det else None
    if det_plan is not None:
        for line in det.lines(det_plan, report.PREFIX):
            print(line, file=sys.stderr, flush=True)
    rep = activate(core, mode, dry_run=True, det_level=a.det)
    weights_note(refresh=True)
    report.log_activation(rep)
    would_activate = (mode == "off" and not rep.get("refused")) or rep.get("env") is not None
    would_run = would_activate and can_start(rep, "dry run")
    if would_run:
        report.warn_of_lost(rep)
    elif would_activate:
        print(
            f"{report.PREFIX} NOTE: pred would still run here, but without any speedups.",
            file=sys.stderr,
            flush=True,
        )
    rep["det"] = det_plan
    cs = check_console_script(core)
    rep["console_script"] = cs
    line = console_script_line(cs)
    if line:
        print(line, file=sys.stderr, flush=True)
    if a.json:
        print(json.dumps(rep, indent=1, default=str), flush=True)
    if cs["ok"] is False or (det_plan is not None and det_plan["problems"]):
        return EXIT_FAIL
    return EXIT_OK if would_run else EXIT_NOT_ACTIVE


WARM_INPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "warm_input.json")
# Upstream pred options for a small warm-up run.
WARM_STOCK_ARGS = (
    "--model_name", manifest.CHECKPOINT_NAME, "--seeds", "101", "--cycle", "1", "--step", "2",
    "--sample", "1", "--use_msa", "false",
)
WARM_PORT_FLAGS = ("--mode", "--det")


def warm_argv(argv: list[str]) -> tuple[list[str], str]:
    port, out_dir, i = [], None, 0
    while i < len(argv):
        a = argv[i]
        name = a.split("=", 1)[0]
        if name in WARM_PORT_FLAGS or name == "--out_dir":
            if "=" in a:
                val = a.split("=", 1)[1]
                i += 1
            elif i + 1 < len(argv):
                val = argv[i + 1]
                i += 2
            else:
                raise CliError(f"warm: {name} needs a value")
            if name == "--out_dir":
                out_dir = val
            else:
                port += [name, val]
        else:
            raise CliError(
                f"warm accepts only [--mode M] [--det 0|1] [--out_dir DIR], got {a!r}. It runs one small prediction "
                f"with fixed settings ({' '.join(WARM_STOCK_ARGS)})."
            )
    out_dir = out_dir or tempfile.mkdtemp(prefix="protenix_opt_warm_")
    return port + ["--input", WARM_INPUT, "--out_dir", out_dir, *WARM_STOCK_ARGS], out_dir


def cmd_warm(argv: list[str]) -> int:
    """Run one small pred to compile the mode's kernels before real use."""
    pargv, out_dir = warm_argv(argv)
    print(
        f"{report.PREFIX} WARM: running a prediction on {os.path.basename(WARM_INPUT)} (one 76-residue chain) with "
        f"{' '.join(WARM_STOCK_ARGS)}. Output directory: {out_dir}",
        file=sys.stderr,
        flush=True,
    )
    return cmd_pred(pargv)


COMMANDS = {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm}


def main(argv: list[str] | None = None) -> int:
    from . import _autoload

    # Reject undeclared PROTENIX_OPT* variables, even without the .pth hook installed.
    _autoload.refuse_undeclared(os.environ)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    cmd = argv[0]
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"{report.PREFIX} unknown command {cmd!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except CliError as e:
        print(f"{report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return e.code
