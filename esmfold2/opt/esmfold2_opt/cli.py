"""Command-line interface for the ESMFold2 kit.

Usage:
    python -m esmfold2_opt {pred,check,warm} --variant fast|full_msa|full_nomsa [--mode exact|fast|big|off] ...

Mode `off` runs upstream in a subprocess.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from . import ActivationError, report, tp, warm
from .inputs import absolute
from ._core_gate import gate as core_gate
from ._producers import kit_anchor
from .modes import DEFAULT_MODE, MODES, VARIANTS, kit_mode
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

PROG = "python -m esmfold2_opt"

USAGE = f"""usage: {PROG} <command> --variant fast|full_msa|full_nomsa [--mode exact|fast|big|off] ...

commands
  pred    --variant V [--mode M] --input FILE --out_dir DIR [--seeds 0,1] [--num_loops N] [--num_sampling_steps N] [--num_diffusion_samples N] [--msa_max_depth N]
          [--lm_dropout F] [--msa_column_mask_rate F] [--remove_insertions true|false] [--max_sequences N] [--det 0|1|2] [--backend fused|shipped]
          [--noise_scale F] [--step_scale F] [--max_inference_sigma F] [--lm_mask_pct F] [--early_exit true|false] [--device cuda]
          Run predictions. Results are written to <out_dir>/cif_all/<id>__<fast|full>__s<seed>_x<k>.cif
          (each with a matching _pae.npz) and <out_dir>/<tag>_rows.jsonl.
          --mode off runs the original ESMFold2 in a subprocess. The other modes enable the kit's optimizations.
          --backend (--mode off only) selects the model as loaded (shipped, the default) or its fused kernels (fused).
          --det 1 uses deterministic settings. --det 2 also sets lm_encoder.lm_dropout=0 in the model config.
  check   --variant V [--mode M] [--json]
          Check the installation, GPU and weights without running the model.
  warm    --variant V [--mode M] [--log FILE] [--quiet] [--json] [--keep]
          Run one prediction on an example input to compile Triton kernels and capture CUDA graphs.
exit codes: 0 success | 1 failure | 2 usage error | 3 setup error or a required optimization did not run (reason printed) | otherwise the exit code of the prediction process
"""


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise CliError(f"unknown --mode {mode!r} (choose from {', '.join(MODES)})")
    return mode


def check_variant(variant: str | None) -> str | None:
    if variant is None:
        return None
    if variant not in VARIANTS:
        raise CliError(f"unknown --variant {variant!r} (choose from {', '.join(VARIANTS)})")
    return variant


def split_flags(argv: list[str], names=("--mode", "--variant")) -> tuple[dict, list[str]]:
    """Extract the given flags from argv and return (values, remaining args)."""
    found: dict = {}
    rest: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        hit = next((n for n in names if a == n or a.startswith(n + "=")), None)
        if hit is None:
            rest.append(a)
            i += 1
            continue
        if a == hit:
            if i + 1 >= len(argv):
                raise CliError(f"{hit} needs a value")
            found[hit] = argv[i + 1]
            i += 2
        else:
            found[hit] = a.split("=", 1)[1]
            i += 1
    return found, rest


def activate(mode: str, variant: str | None, dry_run: bool = False, line: str | None = None) -> dict:
    """Enable or dry-run the mode and return its activation report."""
    import esmfold2_opt as core
    from . import stack
    from opt_core.oom import is_oom

    if dry_run:
        stack.set_weights_afresh(True)
    try:
        rep = (
            stack.activate(mode, variant, dry_run=True, line=line) if dry_run else core.enable(mode, variant, line=line)
        )
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # Out-of-memory is not an activation failure, so re-raise it.
        return {
            "active": False,
            "mode": mode,
            "variant": variant,
            "line": line,
            "reason": f"esmfold2_opt.enable({mode!r}, {variant!r}, line={line!r}) raised {e!r}",
        }
    if not isinstance(rep, dict):
        return {
            "active": False,
            "mode": mode,
            "variant": variant,
            "reason": f"enable() returned {type(rep).__name__}, not the activation report dict",
        }
    rep.setdefault("mode", mode)
    return rep


def _resolve_settings(a):
    from . import settings, stack

    p = stack.pins() if os.path.isfile(stack.pins_path()) else None
    return settings.resolve(a, pins=p)


def _samples_gate(a):
    """Return the run's diffusion sample count and its source.

    Raise a usage error if the inputs or the flag give conflicting counts.
    """
    from . import inputs  # This import must not load esm, since the mode is not active yet.

    try:
        return inputs.run_samples(inputs.load(a.input), flag=a.num_diffusion_samples)
    except inputs.InputError as e:
        raise CliError(str(e), EXIT_USAGE) from e


def _run_settings(a):
    st = _resolve_settings(a)
    for flag in "noise_scale", "step_scale", "max_inference_sigma", "early_exit":
        if flag in st.fold_kwargs():
            print(
                f"{report.PREFIX} WARNING: --{flag} has no effect, because the original models ignore it",
                file=sys.stderr,
                flush=True,
            )
    typed = {name: getattr(a, name) for name in ("lm_dropout", "msa_column_mask_rate") if getattr(a, name)}
    if a.det and typed:  # --det changes only their defaults.
        st.fold_overrides = {**(st.fold_overrides or {}), **typed}
    if st.lm_dropout == 0 and a.mode in ("off", "exact") and a.det != 2 and not getattr(a, "with_fixes", False):
        print(
            f"{report.PREFIX} WARNING: in this mode, as in the original ESMFold2, lm_dropout=0 uses the checkpoint's "
            "own dropout rate. Use --det 2 to disable dropout.",
            file=sys.stderr,
            flush=True,
        )
    n, source = getattr(a, "run_samples", (None, "default"))
    if source == "inputs":
        st.num_diffusion_samples = int(n)
        st.source += f" + inputs: num_diffusion_samples {int(n)}"
    return st


def _seeds_gate(a, st, det_level: int = 0) -> None:
    """Require seeds when --det is nonzero."""
    if a.seeds or st.seeds or not det_level:
        return
    from . import inputs

    missing = [item["id"] for item in inputs.load(a.input) if not item.get("seeds")]
    if missing:
        raise CliError(
            f"--det {det_level} requires a seed. Pass --seeds (inputs without seeds: {len(missing)}, "
            f"including {missing[0]!r})",
            EXIT_USAGE,
        )


def pred_parser() -> argparse.ArgumentParser:
    from .settings import add_stock_flags

    p = argparse.ArgumentParser(prog=f"{PROG} pred", allow_abbrev=False)
    p.add_argument("--mode", default=DEFAULT_MODE, choices=MODES)
    p.add_argument("--variant", default=None, choices=VARIANTS, help="default: $ESMFOLD2_VARIANT")
    p.add_argument(
        "--n_gpu",
        default=None,
        help=(
            f"Number of GPUs to use on this machine. Supported: {','.join(map(str, tp.N_GPU_SHIPPED))}. More than one "
            f"GPU requires --mode {tp.MODE}. Default: 1"
        ),
    )
    p.add_argument(
        "--input",
        required=True,
        help="JSON file in the ESMFold2 input format, containing one input or a list of inputs.",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument(
        "--seeds",
        default=None,
        help=(
            "Comma-separated list of seeds. --det 1|2 requires a seed. Default: each input's seeds key if set, "
            "otherwise one unseeded prediction per input."
        ),
    )
    add_stock_flags(p)
    p.add_argument(
        "--det",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help=(
            "Determinism level. 1: use deterministic settings. 2: also set lm_encoder.lm_dropout=0 in the model config."
        ),
    )
    p.add_argument(
        "--backend",
        default=None,
        choices=("fused", "shipped"),
        help=(
            "Model calls to make after loading (--mode off only). fused: set_kernel_backend('fused') and "
            "set_chunk_size(None). shipped (default): no calls, the model as loaded."
        ),
    )
    p.add_argument("--device", default="cuda")
    # `pred` passes these to itself when it starts again.
    p.add_argument("--with-fixes", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--for-exact", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--finished-inputs", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--failed-inputs", type=json.loads, default="[]", help=argparse.SUPPRESS)
    return p


def stock_command(a, st, pins: dict) -> tuple[list[str], dict]:
    """Return the command and stripped environment for running upstream in a subprocess.

    PYTHONPATH is kept so that a source install of upstream still imports.
    """
    from . import outputs, stack

    absent = stack.stock_env_absent(pins)
    env = {
        k: v for k, v in os.environ.items() if not any((k.startswith(s) if s.endswith("_") else k == s) for s in absent)
    }
    # A random stage directory avoids reusing a killed run's results.
    cmd = [
        sys.executable, "-s", "-m", "esmfold2_opt.stock_fold", "--variant", a.variant,
        "--hf-repo", stack.variant_repo(a.variant, pins), "--input", absolute(a.input),
        "--out_dir", os.path.abspath(a.out_dir), "--settings-json", json.dumps(st.as_dict()), "--det", str(int(a.det)),
        "--env-absent", ",".join(absent), "--device", a.device,
        "--stage-dir", os.path.join(os.path.abspath(a.out_dir), f"{outputs.STAGE_DIRNAME}_{os.urandom(4).hex()}"),
    ]
    if a.seeds:
        cmd += ["--seeds", a.seeds]
    if getattr(a, "with_fixes", False):
        cmd += ["--with-fixes"]
    if getattr(a, "for_exact", False):
        cmd += ["--for-exact"]
    if getattr(a, "backend", None):
        cmd += ["--backend", a.backend]
    return cmd, env


def n_gpu_census(requested: int, *, adapter: dict | None, world: int) -> str | None:
    """Return a reason if the GPU setup does not match --n_gpu, else None."""
    active = int(report.N_GPU["P"])
    adapter_p = int((adapter or {}).get("n_gpu", 1))
    installed = bool((adapter or {}).get("installed", requested == 1))
    if active == requested == int(world) == adapter_p and (requested == 1 or installed):
        return None
    return f"n_gpu_mismatch requested={requested} active={active} world={int(world)} adapter={adapter_p}" + (
        "" if requested == 1 or installed else " adapter_installed=False"
    )


def _refused(e: BaseException) -> int:
    """Print a NOT ACTIVE message for `e` and return EXIT_NOT_ACTIVE."""
    print(report.not_active_line(f"{type(e).__name__}: {e}"), file=sys.stderr, flush=True)
    return EXIT_NOT_ACTIVE


ENV_RANK_NOTES = "MODEL_OPT_RANK_NOTES"  # The directory where a rank tells its launcher why it failed.
_LOADED = {}  # The latest `pred` call's model, keyed by its HF_HOME.
_RENAMED = {}  # A --device's new name after CUDA_VISIBLE_DEVICES was changed.


class _CannotStart(Exception):
    """The mode can't predict the remaining inputs."""


def _give_way(n_gpu: int, why: str, model=None) -> None:
    """Free GPU memory and raise _CannotStart to fall back to mode `off`.

    With several GPUs, leave that to the launcher.
    """
    if n_gpu > 1:
        return _tell_launcher("setup", why, [])
    if model is not None:
        with contextlib.suppress(Exception):
            model.to("meta")
            sys.modules["torch"].cuda.empty_cache()
    raise _CannotStart(why)


def _start_again(a, argv: list, *more: str, warning: str = "") -> None:
    """Replace this process with a new `pred`, which releases all GPU memory. Return if user code called `pred`."""
    from .stack import ENV_MODE

    command = sys.orig_argv[-len(argv) - 2 :]
    if command[1:] == ["pred", *argv] and os.path.basename(command[0]) in (__package__, "esmfold2-opt"):
        environ = {name: value for name, value in a.environ.items() if name != ENV_MODE}
        more += "--input", a.input, "--seeds", a.seeds or "", "--device", a.device
        more += "--finished-inputs", str(a.finished_inputs), "--failed-inputs", json.dumps(a.failed_inputs)
        with contextlib.suppress(AttributeError, OSError):  # Under OMP_PROC_BIND, torch pins this thread to one core.
            os.sched_setaffinity(0, a.cores)
        with contextlib.suppress(OSError):
            sys.stdout.flush()
            print(warning, end="", file=sys.stderr, flush=True)
            os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:], *more], environ)


def _remaining(a, items: list, outcome) -> list:
    """Return the input in progress and those after it, each with its unfinished seeds."""
    rest = [dict(item) for item in items[[item["id"] for item in items].index(outcome.current["id"]) :]]
    for item in rest:
        if seeds := a.seeds.split(",") if a.seeds else item.get("seeds"):
            item["seeds"] = [*map(int, seeds)]
    if outcome.current["seed"] is not None:
        del rest[0]["seeds"][: rest[0]["seeds"].index(outcome.current["seed"])]
    return rest


def _go_on_with(a, rest: list) -> None:
    """Replace the call's input by `rest`, in a nameless file that outlives an exec and that children can read."""
    with tempfile.TemporaryFile("w") as file:
        json.dump(rest, file)
        os.set_inheritable(kept := os.dup(file.fileno()), True)
    if a.input.startswith(ours := f"/proc/{os.getpid()}/fd/"):
        os.close(int(a.input.removeprefix(ours)))
    a.input, a.seeds = f"{ours}{kept}", ""


def _skip_to_current(a, items: list, outcome) -> None:
    _go_on_with(a, rest := _remaining(a, items, outcome))
    a.finished_inputs += len(outcome.items_complete)
    passed, done = [item["id"] for item in items[: -len(rest)]], {*outcome.items_complete}
    a.failed_inputs = a.failed_inputs + [name for name in passed if name not in done]


def _tell_launcher(what: str, why: str, rest: list) -> None:
    if folder := os.environ.get(ENV_RANK_NOTES):
        (draft := Path(folder, str(os.getpid()))).write_text(json.dumps([what, why, rest]))
        draft.rename(draft.with_suffix(".json"))


def _launch_ranks(a, argv: list, rowpair, n_gpu: int) -> int:
    """Run the ranks, and start them again after an input runs out of memory or a kernel fails."""
    from opt_core import lost

    given = a.input
    while True:
        with tempfile.TemporaryDirectory() as os.environ[ENV_RANK_NOTES]:
            rc = rowpair.launch([*argv, *["--input", a.input, "--seeds", ""] * (a.input != given)], a.mode, n_gpu)
            notes = [json.loads(note.read_text()) for note in Path(os.environ.pop(ENV_RANK_NOTES)).glob("*.json")]
        if not (rc and notes):
            return rc
        what, why, rest = max(notes, key=lambda note: len(str(note[2])))  # The rank that is furthest behind.
        if what == "memory":
            a.failed_inputs.append(rest.pop(0)["id"])
            print(f"{report.PREFIX} FAILED: {a.failed_inputs[-1]} ran out of memory.", file=sys.stderr, flush=True)
        if rest:
            _go_on_with(a, rest)
        if what == "memory":
            if not rest:
                return rc
        elif what == "trimul_rows" and os.environ.get("ROWPAIR_TRIMUL_KERNELS") != "torch":
            lost.go_on(report.PREFIX, a.mode, {what: why})
            os.environ["ROWPAIR_TRIMUL_KERNELS"] = "torch"
        else:
            raise _CannotStart(f"{why}. The original code uses only one GPU")


def _with_earlier_failures(a, rc: int) -> int:
    return rc or (EXIT_FAIL if a.failed_inputs else EXIT_OK)


def _forget_earlier_call() -> None:
    """Drop the model and MSAs of an earlier `pred` call in this process."""
    if _LOADED:
        from . import inputs, phases, watch

        if (home := os.environ.get("HF_HOME")) not in _LOADED:  # The library would load the earlier weights.
            raise CliError("a process can use only one HF_HOME. Restart to change it", EXIT_NOT_ACTIVE)
        watch._hold_weakly(_LOADED.pop(home))  # Loading the next model then frees this one.
        phases._fresh(None)
        inputs._MSA_CACHE.clear()
        inputs._MSA_LETTERS.clear()


def cmd_pred(argv: list[str]) -> int:
    from . import stack

    a = pred_parser().parse_args(argv)
    if a.mode != tp.MODE:
        check_mode(a.mode)
    a.line = None
    with contextlib.suppress(AttributeError, OSError):
        a.cores = os.sched_getaffinity(0)
    if not os.path.isfile(a.input):
        raise CliError(f"--input {a.input}: no such file")
    try:
        variant = stack._effective_variant(a.variant)
    except ValueError as e:
        raise CliError(str(e)) from e
    if variant is None:
        raise CliError(f"--variant is required ({'|'.join(VARIANTS)}) or set {stack.ENV_VARIANT}")
    a.variant = variant
    if not os.path.isfile(stack.pins_path()):
        raise CliError(f"file of required versions not found: {stack.pins_path()}", EXIT_NOT_ACTIVE)
    pins = stack.pins()
    for repo, _rel, _size in stack.pinned_weight_files(pins, variant):
        if os.path.isdir(repo):
            raise CliError(
                f"the library would load the directory ./{repo} instead of the weights in HF_HOME. Run the "
                "command from another directory",
                EXIT_NOT_ACTIVE,
            )
    from . import det as _det, outputs

    outputs._replaced_dir.cache_clear()  # Give each call its own backup directory.
    det_level = _det.level(a.det)
    if a.backend and a.mode != "off":
        raise CliError("--backend is only supported with --mode off")
    stack._disarm_autoload()  # Ignore ESMFOLD2_OPT, since `pred` takes its mode from the command line.
    a.run_samples = _samples_gate(a)
    try:
        n_gpu = report.set_n_gpu(tp.precheck(a.mode, a.n_gpu))
    except tp.TpError as e:
        raise CliError(str(e), e.code) from e
    a.device = _RENAMED.get(a.device, a.device)
    index = a.device.removeprefix("cuda:")
    # The kit's kernels run on the first visible GPU, so remap CUDA_VISIBLE_DEVICES before torch loads.
    if a.mode != "off" and n_gpu == 1 and index.isdecimal() and int(index) and "torch" not in sys.modules:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "," * int(index) + index).split(",")[int(index) :]
        if not visible:
            raise CliError(f"--device {a.device} is not one of this process's GPUs")
        _RENAMED[a.device] = "cuda"
        os.environ["CUDA_VISIBLE_DEVICES"], a.device = ",".join(visible), "cuda"
    refusals: tuple = ()
    if n_gpu > 1:  # With --n_gpu > 1, relaunch this command as one process per GPU.
        from . import rowpair
        from opt_core.mem.primitives import MemLeverRefused
        from opt_core.modes import ModeError

        refusals = (ModeError, MemLeverRefused)
        if not rowpair.is_rank_process():
            try:
                rowpair.refuse_unless_visible(n_gpu)
            except refusals as e:
                return _refused(e)
            os.environ[stack.ENV_WEIGHTS_MEMO_DIR] = stack.weights_memo_dir()
            # Check the weights here so the ranks do not hash them.
            why, _notes = stack.data_path_gate(None, variant=variant, pins=pins)
            if why:
                raise CliError(why, EXIT_NOT_ACTIVE)
            # If the weights hash cache is unwritable, pass the hashes to the ranks through a private directory.
            stack.weights_memo_relay_for_ranks(os.environ.get("HF_HOME", ""), variant)
        elif rowpair.RL.world_size() != n_gpu:
            raise CliError(
                f"--n_gpu {n_gpu} does not match the world size ({rowpair.RL.world_size()}) set "
                "in this rank's environment",
                EXIT_USAGE,
            )
    t0, a.environ = time.time(), dict(os.environ)
    try:
        if n_gpu > 1 and not rowpair.is_rank_process():
            try:
                return _with_earlier_failures(a, _launch_ranks(a, argv, rowpair, n_gpu))
            except refusals as e:
                return _refused(e)
            finally:
                n_gpu = 1  # This process is no rank.
        rc = _pred_run(a, argv, variant, pins, det_level, n_gpu, refusals, rowpair if n_gpu > 1 else None, t0)
        return _with_earlier_failures(a, rc)
    except _CannotStart as e:
        from opt_core import lost

        lost.as_off(report.PREFIX, a.mode, str(e), loses_fixes=False)
        # Upstream's fused backend has `exact` mode's results, but it needs Triton, and is tested only on these GPUs.
        fused = a.mode == "exact" and stack.status().get("class_cc") in ("8.0", "9.0")
        a.backend = "fused" if fused and "triton" not in traceback.format_exc().lower() else None
        a.for_exact = bool(a.backend)
        if a.mode == "exact" and not a.backend:
            print(
                f"{report.PREFIX} WARNING: these results will differ slightly from exact mode's.",
                file=sys.stderr,
                flush=True,
            )
        elif a.mode != "exact":
            print(
                f"{report.PREFIX} WARNING: {a.mode} mode's fixes for bugs in the original code still apply, so "
                "results can differ from --mode off's.",
                file=sys.stderr,
                flush=True,
            )
        os.environ.clear()
        os.environ.update(a.environ)
        a.with_fixes = a.mode != "exact"
        more = ["--with-fixes"] * a.with_fixes + ["--backend", "fused", "--for-exact"] * a.for_exact
        _start_again(a, argv, "--mode", "off", "--n_gpu", "1", *more)
        a.mode, stack._REPORT = "off", None
        rc = _pred_run(a, argv, variant, pins, det_level, n_gpu, refusals, None, t0)
        lost.repeat()
        return _with_earlier_failures(a, rc)
    finally:
        if a.failed_inputs:
            names = ", ".join(a.failed_inputs)
            print(f"{report.PREFIX} pred FAILED: earlier in this call, {names} ran out of memory", file=sys.stderr)
        if n_gpu > 1:  # Leave the process group on every exit path of a rank process.
            rowpair.finish()


def _pred_run(a, argv, variant, pins, det_level, n_gpu, refusals, rowpair, t0) -> int:
    """Run the folds for `pred`.

    `rowpair` is the rowpair module if n_gpu > 1, else None.
    """
    from . import det as _det, outputs, stack

    if a.mode == "off":
        rep = activate("off", variant)
        if not str(rep.get("reason")).startswith("mode off") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            report.log_activation(rep)
        else:
            print(f"{report.PREFIX} Running with --mode off.", file=sys.stderr, flush=True)
        os.environ.pop(stack.ENV_MODE, None)
        st = _run_settings(a)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{report.PREFIX} settings "
                + " ".join(f"{k}={v}" for k, v in st.as_dict().items() if k not in ("source", "what")),
                file=sys.stderr,
                flush=True,
            )
        ok, pin_detail, why = stack.pins_gate(pins, force=bool(os.environ.get(stack.ENV_FORCE)))
        if not ok:
            raise CliError(why, EXIT_NOT_ACTIVE)
        cmd, env = stock_command(a, st, pins)
        why, _notes = stack.data_path_gate(env, variant=variant, pins=pins)
        if why:
            print(report.not_active_line(why), file=sys.stderr, flush=True)
            return EXIT_NOT_ACTIVE
        _seeds_gate(a, st, det_level)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{report.PREFIX} stock subprocess: {' '.join(cmd[:5])} ... (env stripped of "
                f"{','.join(stack.stock_env_absent(pins))})",
                file=sys.stderr,
                flush=True,
            )
        from opt_core.process import sigterm_on_parent_exit

        rc = subprocess.call(cmd, env=env, preexec_fn=sigterm_on_parent_exit())
        stage_dir = cmd[cmd.index("--stage-dir") + 1]
        from . import stock_fold

        summary = stock_fold.pass_summary(stock_fold.read_outcome(os.path.join(stage_dir, outputs.PROGRESS_NAME)), rc)
        if os.path.isdir(stage_dir):
            try:
                server = outputs.kit_server()
                outputs.finalise_staged(server, stage_dir, a.out_dir, outputs.ROWS_TAG)
            except Exception as e:  # noqa: BLE001
                print(
                    f"{report.PREFIX} pred FAILED while writing the output files: {type(e).__name__}: {e}",
                    file=sys.stderr,
                    flush=True,
                )
                rc = EXIT_FAIL
        if summary["pass_status"] != "complete":
            print(f"{report.PREFIX} {stock_fold.pass_line(summary)}", file=sys.stderr, flush=True)
        v = report.verdict(rc, None, stock_fold.incomplete_of(summary))
        return v["exit_code"]
    if det_level:
        _det.apply_env()  # Must run before activate(), which imports torch.
    rep = activate(a.mode, variant, line=getattr(a, "line", None))
    if not rep.get("active"):
        report.log_activation(rep)
        if rep.get("apply_failed"):
            _give_way(n_gpu, rep["reason"])
        return EXIT_NOT_ACTIVE
    import torch  # noqa: F401

    if det_level:
        _det.apply_torch()
    try:
        st = _run_settings(a)
    except CliError:
        raise
    except Exception as e:  # noqa: BLE001
        raise CliError(f"failed to load the prediction settings: {e}", EXIT_NOT_ACTIVE) from e
    _seeds_gate(a, st, det_level)
    from . import inputs, stock_fold

    _forget_earlier_call()
    inputs.MENDS = a.mode in ("fast", "big")
    if int(st.num_diffusion_samples or 1) > 1 or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        for note in (
            stack.mk_plan_note(rep.get("levers_planned"), st.num_diffusion_samples),
            stack.guards_plan_note(rep.get("levers_planned"), st.num_diffusion_samples),
        ):
            if note:
                print(f"{report.PREFIX} {note}", file=sys.stderr, flush=True)
    from esm.models.esmfold2.processor import ESMFold2InputBuilder

    rc = 0
    refused_upfront = False  # Set if a required optimization failed to apply before the first fold.
    gave_way = False
    rows_all: list = []
    outcome = None
    try:
        server = outputs.kit_server()
        gpu_name = stock_fold._gpu_name()
        model = stock_fold.load_model(
            stack.variant_repo(variant, pins),
            a.device,
            det_level=det_level,
            no_lm_dropout=inputs.MENDS and st.lm_dropout == 0,
        )
        builder = ESMFold2InputBuilder()
        try:
            stack.apply_to(model, builder, trigger="pred", samples=st.num_diffusion_samples, out_dir=a.out_dir)
        except ActivationError as e:
            _give_way(n_gpu, str(e), model)
            raise
        _LOADED[os.environ.get("HF_HOME")] = model
        if n_gpu > 1:
            rowpair.install_rank(model, n_gpu, builder)  # Install the row-sharded pair stack on this rank.
        # Fall back to mode `off` or exit if a required optimization failed to apply.
        pv = report.verdict(EXIT_OK, stack.without_spare(stack.status()))
        if pv["refused_partial"]:
            _give_way(n_gpu, report.partial_detail(pv, stack.status().get("fallback_reasons")), model)
            print(report.partial_line(pv, stack.status().get("fallback_reasons")), file=sys.stderr, flush=True)
            rc, refused_upfront = EXIT_NOT_ACTIVE, True
            return rc
        why = n_gpu_census(
            n_gpu, adapter=rowpair.report() if n_gpu > 1 else None, world=rowpair.RL.world_size() if n_gpu > 1 else 1
        )
        if why:
            print(report.not_active_line(why), file=sys.stderr, flush=True)
            return EXIT_NOT_ACTIVE
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(report.ready_line(variant, time.time() - t0), file=sys.stderr, flush=True)

        def writer(item, seed, res, depths, feats, wall):
            if n_gpu > 1 and not rowpair.is_output_rank():  # Only the output rank writes results.
                rowpair.count_write()
                return [None] * max(1, int(st.num_diffusion_samples))
            meta = outputs.spi_meta(depths, feats)
            rows = outputs.write_rows(
                server, a.out_dir, outputs.ROWS_TAG, item, variant, seed, res, meta, wall, gpu_name,
                mode=rep.get("server_mode") or a.mode,
            )
            rows_all.extend(rows)
            if n_gpu > 1:
                rowpair.count_write()
            return rows

        items = inputs.load(a.input)
        seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
        outcome = stock_fold.Outcome(items)

        def try_alone():  # Earlier inputs can leave memory behind, which only a new process gets back.
            stack.warn_of_refusals(a.mode)  # The new process won't know which kernels fell back in this one.
            _skip_to_current(rest := copy.copy(a), items, outcome)
            warning = f"{outcome.current['id']} ran out of memory after other inputs, so it is tried in a new process"
            _start_again(rest, argv, "--mode", a.mode, warning=f"{report.PREFIX} WARNING: {warning}\n")
            a.input = rest.input  # No new process started, and the old a.input may be closed.

        fold_items = functools.partial(stock_fold.fold_past_oom, try_alone=try_alone)
        fold_items = stock_fold.fold_items if n_gpu > 1 else fold_items
        try:
            fold_items(
                model,
                builder,
                items,
                st,
                variant,
                a.out_dir,
                seeds=seeds,
                det=det_level,
                writer=writer,
                device=a.device,
                log=lambda s: print(f"{report.PREFIX} {s}", file=sys.stderr, flush=True),
                outcome=outcome,
            )
        except Exception as e:
            from opt_core.oom import is_oom
            from .watch import kernel_failed

            if outcome.n_predictions:  # These results are kept, so warn of any kernels that fell back.
                stack.warn_of_refusals(a.mode)
            if outcome.current and n_gpu > 1 and (is_oom(e) or kernel_failed(e)):
                kernel = "trimul_rows" if "trimul_fused" in traceback.format_exc() else "another"
                what = "memory" if is_oom(e) else kernel
                _tell_launcher(what, f"{type(e).__name__}: {e}", _remaining(a, items, outcome))
            # Mode `off` predicts the remaining inputs, but a GPU fault after this process's first result stops the run.
            if outcome.current and n_gpu == 1 and kernel_failed(e, allow_fault=not outcome.n_predictions):
                if outcome.n_predictions or outcome.current["id"] != items[0]["id"]:
                    _skip_to_current(a, items, outcome)
                # Free GPU memory held by the failed prediction before falling back to mode `off`.
                with contextlib.suppress(Exception):
                    traceback.clear_frames(e.__traceback__)
                    report.cache_clear()
                    sys.modules["ef2_opt"].clear_graphs()

                _give_way(n_gpu, f"one of the kit's kernels failed: {type(e).__name__}: {e}", model)
            raise
        folds = outcome.n_predictions // max(1, st.num_diffusion_samples)
        if folds * max(1, st.num_diffusion_samples) != outcome.n_predictions:
            raise CliError(
                f"prediction count {outcome.n_predictions} is not a multiple of {st.num_diffusion_samples} samples"
            )
        from . import float16

        if "opt_core.lost" in sys.modules:
            sys.modules["opt_core.lost"].repeat()
        stack.warn_of_refusals(a.mode)
        try:
            gate = stack.xl_gate(
                expected_folds=None if float16.STATS["reruns"] else folds,
                replaced=(rowpair.XL_LEVERS_REPLACED if n_gpu > 1 else ()),
            )
        except ActivationError as e:
            if stack.XL_STATE["gate"]["too_often"]:
                raise
            from opt_core import lost

            lost.go_on(report.PREFIX, a.mode, {"some memory savings": str(e)})
            gate = {}
        if gate.get("checked"):
            x4 = gate.get("x4")
            x4w = (
                (
                    f" x4={x4['state']}(threshold={x4['threshold']} max_tokens={x4['max_tokens']} "
                    f"events={x4['events']}/{x4['expected']})"
                )
                if x4
                else ""
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"{report.PREFIX} xl gate: ok levers={stack.XL_STATE['levers']}{x4w} "
                    f"replaced_by_rowpair={gate.get('replaced_by_rowpair') or []} "
                    f"stats={json.dumps(gate['stats'], sort_keys=True)}",
                    file=sys.stderr,
                    flush=True,
                )
    except _CannotStart:
        gave_way = refused_upfront = True
        raise
    except refusals as e:
        rc = _refused(e)
    except Exception as e:  # noqa: BLE001
        print(f"{report.PREFIX} pred FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        rc = EXIT_FAIL
        raise
    finally:
        final = stack.settle_mk(
            stack.status(), replaced_by=(rowpair.KIT_LEVERS_REPLACED.get("mk") if n_gpu > 1 else None)
        )
        planned = set((final or {}).get("levers_planned") or [])
        if final.get("mk") and "mk" in planned and not gave_way:
            print(f"{report.PREFIX} mk after run: {final['mk']['note']}", file=sys.stderr, flush=True)
        final = stack.settle_guards(final)
        if not refused_upfront:
            for lever, gd in sorted((final.get("guards") or {}).items()):
                if lever in planned:
                    print(f"{report.PREFIX} {lever} after run: {gd['kind']}: {gd['note']}", file=sys.stderr, flush=True)
        if outcome is not None and outcome.item_failed:  # Count the inputs from before a restart.
            outcome.n_items += a.finished_inputs + len(a.failed_inputs)
            outcome.items_complete += [None] * a.finished_inputs
        summary = stock_fold.pass_summary(outcome.as_dict() if outcome is not None else None, rc)
        if summary["pass_status"] != "complete" and not gave_way:
            print(f"{report.PREFIX} {stock_fold.pass_line(summary)}", file=sys.stderr, flush=True)
        v = report.verdict(
            rc,
            stack.without_spare(final, finished=True) if rc == EXIT_OK and not gave_way else final,
            stock_fold.incomplete_of(summary),
        )
        rc = v["exit_code"]
        line = None if refused_upfront else report.partial_line(v, final.get("fallback_reasons"))
        if line:
            print(line, file=sys.stderr, flush=True)
        for g in () if gave_way else v["gated"]:
            print(f"{report.PREFIX} gated: {g}", file=sys.stderr, flush=True)
        if n_gpu > 1:
            rowpair.finish(exit_code=rc)
    return rc


def cmd_check(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog=f"{PROG} check", allow_abbrev=False)
    p.add_argument("--mode", default=DEFAULT_MODE)
    p.add_argument("--variant", default=None)
    p.add_argument("--json", action="store_true", help="also print the full activation report as JSON")
    p.add_argument(
        "--n_gpu", default=None, help="Number of GPUs, as for pred. The value is checked, but nothing is launched."
    )
    a = p.parse_args(argv)
    try:
        report.set_n_gpu(tp.precheck(a.mode, a.n_gpu))
    except tp.TpError as e:
        raise CliError(str(e), e.code) from e
    mode = check_mode(a.mode)
    variant = check_variant(a.variant)
    a.line = None
    rep = activate(mode, variant, dry_run=True, line=a.line)
    report.log_activation(rep)
    if a.json:
        print(json.dumps({k: v for k, v in rep.items() if k != "resolution"}, indent=1, default=str), flush=True)
    if mode == "off":
        return EXIT_OK
    if not rep.get("server_mode") or rep.get("would_refuse"):
        return EXIT_NOT_ACTIVE
    print(f"{report.PREFIX} Check finished.", file=sys.stderr, flush=True)
    return EXIT_OK


def _run_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--log", default=None, help="transcript file")
    p.add_argument("--quiet", action="store_true", help="echo only the transcript's warnings to stderr")
    p.add_argument("--json", action="store_true", help="print the parsed result as JSON")


def cmd_warm(argv: list[str]) -> int:
    from . import stack

    p = argparse.ArgumentParser(
        prog=f"{PROG} warm",
        allow_abbrev=False,
        description="Run one prediction on an example input to compile Triton kernels and capture CUDA graphs.",
    )
    p.add_argument("--mode", default=DEFAULT_MODE)
    p.add_argument("--variant", default=None)
    p.add_argument("--keep", action="store_true", help="keep the warm-up outputs")
    _run_common(p)
    a = p.parse_args(argv)
    mode = check_mode(a.mode)
    try:
        variant = stack._effective_variant(check_variant(a.variant))
    except ValueError as e:
        raise CliError(str(e)) from e
    if variant is None:
        raise CliError(f"--variant is required ({'|'.join(VARIANTS)}) or set {stack.ENV_VARIANT}")
    a.line = None
    if a.json:  # Enable verbose logging so the JSON result includes pred's status lines.
        os.environ["MODEL_OPT_VERBOSE"] = "1"
    res = warm.run(mode, variant, log_path=a.log, echo=not a.quiet, keep=a.keep, line=a.line)
    if res["status"] != "PASS" or res.get("reason") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(warm.summary_line(res), flush=True)
    else:
        print(f"{report.PREFIX} Warm-up finished. Log: {res.get('log')}", file=sys.stderr, flush=True)
    if a.json:
        print(json.dumps(res, indent=1, default=str), flush=True)
    if res["status"] == "PASS":
        return EXIT_OK
    return EXIT_NOT_ACTIVE if res.get("exit_code") == EXIT_NOT_ACTIVE else EXIT_FAIL


COMMANDS = {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm}


# main() unsets these so that a run loads the checked weights from HF_HOME.
OTHER_CACHES = (
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "PYTORCH_TRANSFORMERS_CACHE",
    "PYTORCH_PRETRAINED_BERT_CACHE",
)
# Keep Hugging Face offline unless the caller set these variables.
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_TOKEN_PATH": os.devnull}


KIT_SWITCH_PREFIX = "EF2_"


def declared_switches() -> set:
    """Return the `EF2_*` environment variable names this package declares."""
    from . import modes, big, rowpair, rowpair_msa, rowpair_heads, atom_swa, stack

    out = set()
    for m in (modes, big, rowpair, rowpair_msa, rowpair_heads, atom_swa, stack):
        for k, v in vars(m).items():
            if (k.startswith("ENV_") or k.endswith("_ENV")) and isinstance(v, str) and v.startswith(KIT_SWITCH_PREFIX):
                out.add(v)
    return out


def stray_switches(environ=None) -> list:
    """Return the undeclared `EF2_*` names set in `environ`, sorted."""
    env = os.environ if environ is None else environ
    declared = declared_switches()
    return sorted(k for k in env if k.startswith(KIT_SWITCH_PREFIX) and k not in declared)


def stray_switch_note(environ=None) -> str | None:
    """Return a note naming undeclared `EF2_*` variables, or None."""
    names = stray_switches(environ)
    if not names:
        return None
    return (
        f"{report.PREFIX} NOTE unrecognized environment variables are set: {', '.join(names)}. They change internal "
        "settings of the optimized modules or have no effect. Unset them to get each mode's standard behavior"
    )


def main(argv: list[str] | None = None) -> int:
    core_gate(kit_anchor(__file__))  # Require at least the pinned version of opt_core.
    from ._producers import refusal as _producers_refusal

    why = _producers_refusal()
    if why:
        print(report.not_active_line(why), file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
    argv = list(sys.argv[1:] if argv is None else argv)
    for k, v in OFFLINE_ENV.items():
        os.environ.setdefault(k, v)
    for name in OTHER_CACHES:
        os.environ.pop(name, None)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    cmd = argv[0]
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"{report.PREFIX} unknown command {cmd!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    note = stray_switch_note()
    if note:
        print(note, file=sys.stderr, flush=True)
    try:
        return fn(argv[1:])
    except CliError as e:
        print(f"{report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return e.code
