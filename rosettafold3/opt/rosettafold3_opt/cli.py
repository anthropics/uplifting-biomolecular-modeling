"""Command-line interface for the RoseTTAFold3 optimization kit.

Usage:
    python -m rosettafold3_opt {pred,check,warm,install} [options]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from . import report
from .modes import DEFAULT_MODE, ENV, MODES, check_mode

PROG = "rosettafold3-opt"
from ._core import EXIT_NOT_ACTIVE

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
USAGE = f"""Usage: {PROG} <command> [options]

Commands:
  pred     Run rf3 fold, one prediction per seed.
           --input <json|cif|dir> --out_dir <dir> [--mode fast|exact|big|off] [--n_gpu P]
           [--seeds S[,S...]] [--ckpt <file>] [--log <file>] [--allow-partial] [key=value ...]
  check    Check the environment and GPU for a mode without running a prediction.
           [--mode fast|exact|big|off] [--ckpt <file>] [--n_gpu P] [--json]
  warm     Run one example prediction to fill the caches.
           [--mode fast|exact|big] [--ckpt <file>] [--out <dir>] [--allow-partial]
  install  Install opt_core and the optimizations into the optimized Python environment.
           [--make-venv] [--no-addon] [--stock-python <python>] [--opt-python <python>] [--json]

Options:
  --mode           One of {'|'.join(MODES)}. Default: {DEFAULT_MODE}, or the value of {ENV}.
  --n_gpu P        Number of GPUs per prediction (big mode only). Default: 1.
  --seeds          Comma-separated seeds. Default: one unseeded prediction.
  --ckpt           Model checkpoint file.
  --allow-partial  Succeed even if a partly applied memory optimization could affect the results (big mode only).
  --stock-python   Python interpreter with the original RF3.
  --opt-python     Python interpreter with the optimized RF3.
  key=value        Hydra overrides passed unchanged to rf3 fold. RF3 defaults: n_recycles=10,
                   diffusion_batch_size=5, num_steps=50, early_stopping_plddt_threshold=0.5.
"""


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def mode_of(arg: Optional[str]) -> str:
    """Resolve the mode from `--mode` or ROSETTAFOLD3_OPT, rejecting a conflict."""
    env = (os.environ.get(ENV) or "").strip().lower() or None
    if arg:
        try:
            m = check_mode(arg)
        except ValueError as e:
            raise CliError(str(e)) from e
        if env and env != m:
            raise CliError(f"--mode {m} disagrees with {ENV}={env}")
        return m
    if env:
        try:
            return check_mode(env)
        except ValueError as e:
            raise CliError(str(e)) from e
    return DEFAULT_MODE


def _seeds(s: Optional[str]) -> List[Optional[int]]:
    """Parse `--seeds` into a list of seeds, or [None] for one unseeded fold."""
    if not s:
        return [None]
    try:
        # `int(s)` raises ValueError when `--seeds` lists no values.
        return [int(x) for x in s.split(",") if x.strip()] or [int(s)]
    except ValueError as e:
        raise CliError(f"--seeds must be integers: {s!r}") from e


def _ckpt(a) -> Optional[str]:
    from . import stack

    return a.ckpt or stack.checkpoint_path()


def _allow_partial_gate(mode: str, allow_partial: bool) -> None:
    """Reject `--allow-partial` outside mode `big`."""
    from . import stack as _stack

    if allow_partial and mode != _stack.BIG_MODE:
        raise CliError(
            f"--allow-partial is only supported in big mode, got --mode {mode} ("
            f"{'this mode uses no optimizations' if mode == 'off' else 'this mode already warns and continues if it loses an optimization'})"
        )


def _refuse_shared_names(inputs: str) -> None:
    """Reject different inputs with the same name, whose results would overwrite each other."""
    paths = [word.strip(" '\"") for word in inputs.strip("[]").split(",")]
    files, seen = (
        [file for path in paths for file in (sorted(Path(path).glob("*")) if os.path.isdir(path) else [Path(path)])],
        {},
    )
    for file in filter(os.path.isfile, files):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # Leave malformed inputs for rf3 to report.
            structure = file.name.removesuffix(".gz").endswith((".cif", ".bcif", ".pdb"))
            entries = (
                json.loads(file.read_bytes())
                if file.suffix == ".json"
                else [{"name": file.name, "size": file.stat().st_size}] * structure
            )
            for entry in entries if isinstance(entries, list) else [entries]:
                if seen.setdefault((structure, str(entry["name"])), entry) != entry:
                    raise CliError(
                        f"two different inputs are named {entry['name']} (the second is in {file}) and would "
                        "overwrite each other's results. Give each input a unique name."
                    )


def cmd_pred(argv: list[str]) -> int:
    from . import fold, settings as _settings

    p = argparse.ArgumentParser(prog=f"{PROG} pred", allow_abbrev=False)
    p.add_argument(
        "--input",
        required=True,
        help=(
            "Input to rf3 fold: a JSON file, a CIF or other structure file, a directory of these, or a list "
            "such as '[a.json,b.cif]'."
        ),
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mode", default=None)
    p.add_argument(
        "--seeds",
        default=None,
        help=(
            "Comma-separated seeds, one prediction per seed, written to <out_dir>/seed-<S>/. Default: one unseeded "
            "prediction in <out_dir>/."
        ),
    )
    p.add_argument("--ckpt", default=None)
    p.add_argument("--n_gpu", type=int, default=1, help="Number of GPUs per prediction (big mode only). Default: 1.")
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Big mode only: succeed even if a memory optimization was partly applied in a way that could affect the "
            "results. A run that only lost memory savings already succeeds, with a warning."
        ),
    )
    p.add_argument("--log", default=None)
    p.add_argument(
        "overrides",
        nargs="*",
        metavar="key=value",
        help="Hydra overrides passed unchanged to rf3 fold. Keys and defaults are those of RF3.",
    )
    a = p.parse_intermixed_args(argv)
    mode = mode_of(a.mode)
    _allow_partial_gate(mode, a.allow_partial)
    try:
        ov = _settings.check(a.overrides)
        if a.seeds:
            _settings.refuse_double_seed(ov)
    except ValueError as e:
        raise CliError(str(e)) from e
    if "," not in a.input and not a.input.startswith("[") and not os.path.exists(a.input):
        raise CliError(f"--input {a.input}: no such file or directory")  # Lists of paths are left for rf3 to validate.
    _refuse_shared_names(a.input)
    # Resolve symlinks, so that all results go to one folder.
    if os.path.realpath(a.out_dir) != os.path.realpath(os.path.abspath(a.out_dir)):
        # Use a relative path, since Hydra may misparse the current directory's name.
        a.out_dir = os.path.relpath(os.path.realpath(a.out_dir))
    os.makedirs(a.out_dir, exist_ok=True)
    log = a.log or os.path.join(a.out_dir, "pred.log")
    logged = os.path.getsize(log) if os.path.isfile(log) else 0
    try:
        with fold.following(log, logged) as shown:
            rec = fold.run(
                mode,
                inputs=a.input,
                out_dir=a.out_dir,
                ckpt=_ckpt(a),
                overrides=ov,
                seeds=_seeds(a.seeds),
                log_path=log,
                n_gpu=a.n_gpu,
                allow_partial=a.allow_partial,
            )
    except fold.NotActive:
        return EXIT_NOT_ACTIVE  # The reason has already been printed.
    except (ValueError, RuntimeError) as e:
        raise CliError(str(e), EXIT_FAIL) from e
    for line in fold.log_notes(rec, log, logged):
        if line not in shown:
            print(line, file=sys.stderr, flush=True)
    if rec["status"] != "PASS" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(fold.summary_line(rec), flush=True)
    else:
        print(f"{report.PREFIX} Output is in {a.out_dir}", flush=True)
    if rec["status"] == "PASS":
        return EXIT_OK
    if rec.get("n_gpu_mismatch"):
        return EXIT_NOT_ACTIVE  # The fold did not report the GPU count that `--n_gpu` requested.
    rcs = [r["rc"] for r in rec["runs"] if r["rc"] != 0]
    return rcs[0] if rcs and rcs[0] not in (0, EXIT_OK) else EXIT_FAIL


def cmd_check(argv: list[str]) -> int:
    from . import mem, stack, tree

    p = argparse.ArgumentParser(prog=f"{PROG} check", allow_abbrev=False)
    p.add_argument("--mode", default=None)
    p.add_argument("--n_gpu", type=int, default=1)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    mode = mode_of(a.mode)
    rep = stack.activate(mode, dry_run=True, n_gpu=a.n_gpu)
    ckpt = _ckpt(a)
    if ckpt and os.path.isfile(ckpt):  # Re-hash the checkpoint and compare it with the pinned checksum.
        from . import weights

        rep["checkpoint"] = weights.announce(ckpt, stack.pins(), verb="check")
    interps = {}
    try:
        lists = stack.tree_digests()
        for kind, py in (("stock", stack.stock_python()), ("opt", stack.opt_python())):
            try:
                ts = tree.state_of(py, lists)
                interps[kind] = {
                    "python": py,
                    "state": ts.state,
                    "line": ts.line(),
                    "files": ts.files,
                    "pins": stack.pin_check(py),
                    "cueq": stack.cueq_probe(py),
                }
            except Exception as e:
                interps[kind] = {"python": py, "state": "unavailable", "error": str(e)[-300:]}
    except Exception as e:
        interps["error"] = str(e)[-300:]
    rep["interpreters"] = interps
    used = interps.get("stock" if mode == "off" else "opt")
    cueq = (used or {}).get("cueq") if isinstance(used, dict) else None
    # Without cuEquivariance, upstream silently uses its plain triangle kernels.
    cueq_missing = rep.get("gpu") is not None and cueq is not None and not cueq.get("ok")
    ok = True
    if mode == "off":
        st = interps.get("stock", {})
        ok = st.get("state") == "stock" and bool((st.get("pins") or {}).get("ok"))
        line = (
            f"{report.PREFIX} DRY-RUN mode=off stock_python={st.get('python')} {st.get('line') or st.get('error')} "
            f"pins={'ok' if (st.get('pins') or {}).get('ok') else 'FAIL'} {stack.cueq_word(st.get('cueq'))} "
            f"gpu={report.gpu_label(rep.get('gpu'))}"
        )
    else:
        ok = rep.get("reason") is None
        line = report.active_line(rep)
    if not ok or mode == "off" or rep.get("withheld") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line, flush=True)
    elif not cueq_missing:
        print(f"{report.PREFIX} Check finished. GPU: {report.gpu_label(rep.get('gpu'))}", flush=True)
    if cueq_missing:
        ok = False
        print(
            f"{report.PREFIX} check FAIL: cuequivariance_torch does not import on {used.get('python')} "
            f"({cueq.get('error')}). RF3 would use its plain triangle attention and multiplicative update instead of "
            "the cuEquivariance kernels.",
            flush=True,
        )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        if mode != "off" and rep.get("mem"):
            print(mem.line(rep["mem"]["policy"], rep["mem"].get("fpf_tg_max")), flush=True)
    for kind, st in interps.items():
        if isinstance(st, dict):
            pin = st.get("pins") or {}
            if not ok or not pin.get("ok") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"{report.PREFIX} interpreter {kind}: {st.get('python')} {st.get('line') or st.get('error')} "
                    f"pins={pin.get('route')}:{'ok' if pin.get('ok') else 'FAIL'} {stack.cueq_word(st.get('cueq'))}",
                    flush=True,
                )
    if a.json:
        print(json.dumps(rep, indent=1, default=str), flush=True)
    return EXIT_OK if ok else EXIT_NOT_ACTIVE


def cmd_warm(argv: list[str]) -> int:
    from . import warm

    p = argparse.ArgumentParser(prog=f"{PROG} warm", allow_abbrev=False)
    p.add_argument("--mode", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--allow-partial", action="store_true", help="Big mode only: same as pred --allow-partial.")
    a = p.parse_args(argv)
    mode = mode_of(a.mode)
    _allow_partial_gate(mode, a.allow_partial)
    try:
        res = warm.run(mode, ckpt=_ckpt(a), out_dir=a.out, allow_partial=a.allow_partial)
    except (ValueError, RuntimeError) as e:
        raise CliError(str(e), EXIT_FAIL) from e
    if res["status"] != "PASS" or res.get("reason") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(warm.summary_line(res), flush=True)
    else:
        print(f"{report.PREFIX} Warm-up finished.", file=sys.stderr, flush=True)
    return EXIT_OK if res["status"] == "PASS" else EXIT_FAIL


def cmd_install(argv: list[str]) -> int:
    from . import install

    p = argparse.ArgumentParser(prog=f"{PROG} install", allow_abbrev=False)
    p.add_argument(
        "--make-venv",
        action="store_true",
        help="Create opt/venv from the original Python interpreter if it does not exist.",
    )
    p.add_argument(
        "--no-addon",
        action="store_true",
        help=(
            "Install everything except the optimizations, leaving the rf3 files of the optimized environment unchanged."
        ),
    )
    p.add_argument("--stock-python", default=None)
    p.add_argument("--opt-python", default=None)
    p.add_argument("--log", default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        res = install.run(
            make_venv_flag=a.make_venv,
            addon=not a.no_addon,
            stock_python=a.stock_python,
            opt_python=a.opt_python,
            log_path=a.log,
        )
    except (RuntimeError, ValueError, OSError) as e:
        raise CliError(str(e), EXIT_FAIL) from e
    if res["status"] != "PASS" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(install.summary_line(res), flush=True)
    if a.json:
        print(json.dumps(res, indent=1, default=str), flush=True)
    return EXIT_OK


COMMANDS = {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm, "install": cmd_install}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from . import _core

    try:
        _core.require_or_exit()  # Exit if any required opt_core module is missing.
    except SystemExit as e:
        return int(e.code)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    cmd = argv[0]
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"{report.PREFIX} unknown command {cmd!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    from . import stack

    undeclared = stack.undeclared_env()
    if undeclared:  # Reject unknown ROSETTAFOLD3_OPT_* and ROSETTAFOLD3_BIG_* variables instead of ignoring them.
        print(
            f"{report.PREFIX} unknown ROSETTAFOLD3_OPT_* / ROSETTAFOLD3_BIG_* variables in the environment "
            f"(supported: {', '.join(stack.ENV_NAMES)}): " + ", ".join(f"{k}={v!r}" for k, v in undeclared.items()),
            file=sys.stderr,
        )
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except CliError as e:
        print(f"{report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return e.code
