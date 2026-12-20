"""Run ChromBPNet's pred_bw with or without the kit's optimizations.

Usage:
    python -m chrombpnet_opt {pred_bw,check,warm} [--mode off|exact|fast] ...

Mode `off` runs upstream in a clean subprocess with the kit's environment variables removed.
"""

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import List, Optional

from . import __version__, det, manifest, modes, report as _report, stack, stock_pred_bw


def _kit_or_none():
    try:
        return stack.kit_home()
    except stack.ActivationError:
        return None


COMMANDS = ("pred_bw", "check", "warm")
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INACTIVE = 0, 1, 2, 3
OUTPUT_PREFIX_FLAGS = ("-op", "--output-prefix")  # Same flag as upstream's pred_bw in chrombpnet/parsers.py.


def mode_arg(value: str) -> str:
    """Parse --mode, turning an unknown mode into a usage error."""
    try:
        return modes.check_mode(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def mode_from(args) -> str:
    """Return --mode, else CHROMBPNET_OPT, else the default mode.

    A --mode that disagrees with CHROMBPNET_OPT is a usage error.
    """
    env = (os.environ.get(modes.ENV) or "").strip().lower() or None
    if args.mode and env and args.mode != env:
        raise SystemExit(
            "[chrombpnet-opt] --mode {} disagrees with {}={}. Set only one of them.".format(args.mode, modes.ENV, env)
        )
    return args.mode or env or modes.DEFAULT_MODE


def det_from(args, mode: str) -> bool:
    """Return whether this run uses deterministic numerics.

    --det is only valid with `--mode off`.
    """
    given = getattr(args, "det", None)
    m = (mode or "").strip().lower()
    if m in modes.MODES and m != "off":
        if given is not None:
            raise SystemExit(
                "[chrombpnet-opt] --det is only for --mode off. Remove --det {} to use --mode {}.".format(given, m)
            )
        return m in modes.DET_MODES
    return int(given or 0) == 1 or det.requested()


def output_prefix(passthrough: List[str]) -> Optional[str]:
    """Return the -op / --output-prefix value from the upstream arguments."""
    for i, t in enumerate(passthrough):
        if t in OUTPUT_PREFIX_FLAGS and i + 1 < len(passthrough):
            return passthrough[i + 1]
        for f in OUTPUT_PREFIX_FLAGS:
            if t.startswith(f + "="):
                return t[len(f) + 1 :]
    return None


def job_options() -> dict:
    """Return Popen options that keep fds open and terminate the child if the parent dies.

    close_fds=False lets the child read inherited pipes such as `-c <(command)`.
    """
    prctl = getattr(ctypes.CDLL(None), "prctl", None)
    # 1 is PR_SET_PDEATHSIG.
    return dict(close_fds=False, preexec_fn=prctl and (lambda: prctl(1, ctypes.c_ulong(signal.SIGTERM))))


def cmd_pred_bw(args, instead_of: Optional[str] = None) -> int:
    """Run pred_bw. `instead_of` is the mode that the user asked for, if upstream has to run in its place."""
    mode = mode_from(args)
    det_on = det_from(args, mode)
    passthrough = list(args.args)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    op = output_prefix(passthrough)
    items_path = getattr(args, "items", None)
    out_dir = manifest.output_dir(op) if op else (manifest.output_dir(items_path) if items_path else os.getcwd())
    argv_record = list(sys.argv)
    try:
        m = modes.check_mode(mode)
    except ValueError as e:
        _report.print_mode_line({"active": False, "mode": (mode or "").strip().lower(), "reason": str(e)})
        return EXIT_INACTIVE
    if m == "off":
        try:
            kit = stack.kit_home() if det_on else _kit_or_none()
            env, stripped, proof = stack.stock_env(os.environ, det_on, kit=kit, tree=stack.tree_home())
        except (stack.ActivationError, FileNotFoundError) as e:
            _report.print_mode_line({"active": False, "mode": "off", "reason": "cannot apply --det: {}".format(e)})
            return EXIT_INACTIVE
        assert proof["ok"], proof
        rep = stack.activate("off", det=det_on, route_label="cli", quiet=True, args=passthrough, items=items_path)
        rep["det"] = det_on
        reason = rep.get("reason") or "the original ChromBPNet runs instead"
        _report.print_mode_line(dict(rep, mode=instead_of, reason=reason) if instead_of else rep)
        if rep.get("reason"):
            return EXIT_INACTIVE
        proof_path = os.path.join(out_dir, stock_pred_bw.PROOF_FILENAME)
        child = (
            [sys.executable, os.path.abspath(stock_pred_bw.__file__), "--proof", proof_path]
            + (["--kit", kit] if kit else [])
            + ["--tree", stack.tree_home()]
            + (["--det"] if det_on else [])
            + ["--"]
            + passthrough
        )
        rc = subprocess.run(child, env=env, **job_options()).returncode
        try:
            with open(proof_path, "r", encoding="utf-8") as fh:
                child_proof = json.load(fh)
        except (OSError, ValueError):
            child_proof = None
        manifest.write(
            out_dir,
            rep,
            command="pred_bw",
            argv=argv_record,
            arm_argv=child,
            exit_code=rc,
            det=det.describe(env, det_on, route=None),
            env_proof={"parent": proof, "child": child_proof},
            env_stripped=stripped,
        )
        _report.print_exit(
            instead_of or "off",
            route="stock_cli",
            det=1 if det_on else 0,
            stripped=",".join(stripped) or "none",
            child_proof=(
                "ok" if child_proof and child_proof.get("ok") else "missing" if child_proof is None else "NOT CLEAN"
            ),
            rc=rc,
        )
        return rc
    # Modes `exact` and `fast` run the kit's entry script.
    rep = stack.activate(m, route_label="cli", quiet=True, args=passthrough, items=items_path)
    if not rep.get("active"):
        _report.print_mode_line(rep)
        return EXIT_INACTIVE
    env, stripped = stack.kit_env(os.environ, det_on, rep["kit"], rep["route"])
    _report.print_mode_line(rep)
    _report.print_ignored(rep)
    prefixes = stack.multi_prefixes(items_path) if items_path else ([op] if op else [])
    return run_fast(
        rep,
        env,
        stripped,
        argv_record=argv_record,
        out_dir=out_dir,
        prefixes=prefixes,
        items_path=items_path,
        det_on=det_on,
        mode=m,
    )


def run_stock_instead(reason: str, stock_args, det_on: bool) -> int:
    print(
        (
            "[chrombpnet-opt] WARNING: running the original ChromBPNet, which is slower and lacks this "
            "kit's fixes. Reason: {}"
        ).format(reason),
        file=sys.stderr,
        flush=True,
    )
    os.environ.pop(stack.ENV, None)
    if not det_on:
        os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE", "0")  # Otherwise results can be wrong on a shared GPU.
    commands = [stock_args]
    if stock_args[:1] == ["--items"]:  # Upstream takes one regions file per command.
        with open(stock_args[1], encoding="utf-8") as file:
            items = [line.rstrip("\n").split("\t") + ["", ""] for line in file if line.strip()[:1] not in ("", "#")]
        if not items or len({item[1] for item in items if all(item[:2])}) < len(items):
            print("[chrombpnet-opt] ERROR: --items needs a regions file and a different output prefix on each line.")
            return EXIT_INACTIVE
        commands = []
        for regions, *outputs in items:
            commands.append(stock_args[2:] + ["--regions=" + regions])
            for flag, path in zip(("--output-prefix=", "--output-prefix-stats="), outputs):
                if "/" in path:
                    path = os.path.expanduser(path)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                if path:
                    commands[-1].append(flag + path)
    asked = "exact" if det_on else "fast"
    codes = [cmd_pred_bw(argparse.Namespace(mode="off", det=int(det_on), args=args), asked) for args in commands]
    if len(codes) > 1 and any(codes):
        print(f"[chrombpnet-opt] ERROR: {sum(map(bool, codes))} of {len(codes)} regions files failed.", file=sys.stderr)
    return next(filter(None, codes), EXIT_OK)


def run_fast(
    rep: dict,
    env: dict,
    stripped,
    *,
    argv_record,
    out_dir: str,
    prefixes,
    items_path: Optional[str],
    det_on: bool,
    mode: str,
    run=None,
) -> int:
    """Run the kit's entry script, write the manifest and return the exit code."""
    run = run or subprocess.run
    argv = list(rep["line"])
    if not rep["gpu"].get("compute_cap"):
        print(
            (
                "{} WARNING: no GPU was found, so the model runs in TensorFlow, which is slower and can run code "
                "stored in the model file. Results can differ from a GPU's by rounding."
            ).format(_report.PREFIX),
            file=sys.stderr,
            flush=True,
        )
    elif rep["route"] == "keras_predict_fileorder" and rep["gpu"]["compute_cap"] != "8.9" and stack.has_cm_model(argv):
        # On compute capability 8.9, TensorFlow is the faster choice.
        print(
            "{} WARNING: the custom kernels don't support this GPU, so the model runs in TensorFlow, which is slower "
            "and can run code stored in the model file.".format(_report.PREFIX),
            file=sys.stderr,
            flush=True,
        )
    # Copy a piped chrom sizes file to a temp file, since it may be read more than once.
    for i, word in enumerate(argv):
        flag = re.match(r"(--chrom-[a-z]*=|-c(?!mb?(=|$))=?)?", word)[0]
        path = word[len(flag) :]
        if (
            (flag or re.fullmatch(r"-c|--chrom-[a-z]*", argv[i - 1]))
            and os.path.exists(path)
            and not os.path.isfile(path)
        ):
            sizes = tempfile.NamedTemporaryFile(buffering=0)
            sizes.write(open(path, "rb").read())
            argv[i] = flag + sizes.name
    if rep["route"] == "stock_cli":
        return run_stock_instead("--mode exact has no custom kernels for this GPU", argv[2:], det_on)
    # Write the kit's run record to a temp file, not the output directory.
    fd, record_path = tempfile.mkstemp(prefix="chrombpnet_opt_record_", suffix=".json")
    os.close(fd)
    try:
        rc = run(argv, env=dict(env, **{stack.KIT_RECORD_ENV: record_path}), **job_options()).returncode
        record = stack.read_record(record_path) or {}  # A job that died early may leave no record.
    finally:
        for p in (record_path, record_path + ".tmp"):
            if os.path.exists(p):
                os.remove(p)
    if record.get("use_stock"):
        return run_stock_instead(record["use_stock"], argv[2:], det_on)
    refused = record.get("refused")  # Set if the kit rejected the mode.
    if refused:
        rep.update(active=False, reason="cannot run in this mode: {}".format(refused), refused=str(refused))
        exit_code = EXIT_INACTIVE
        manifest.write(
            out_dir,
            rep,
            command="pred_bw",
            argv=argv_record,
            arm_argv=argv,
            exit_code=exit_code,
            det=det.describe(env, det_on, route=rep["route"]),
            env_stripped=stripped,
            extra={"job_rc": rc, "kit_record": record},
        )
        print(
            (
                "{} NOT ACTIVE mode={} reason={} (exit code {}). If you trust the model file, use --mode off "
                "to run the original ChromBPNet."
            ).format(_report.PREFIX, mode, refused, exit_code),
            flush=True,
        )
        _report.print_exit(
            mode,
            route=rep["route"],
            det=1 if det_on else 0,
            stripped=",".join(stripped) or "none",
            rc=rc,
            partial="refused",
            gated=0,
            incomplete="none",
        )
        return exit_code
    rep.update(stack.applied(rep, stack.records_by_prefix(record, prefixes)))
    partial = list(rep.get("partial") or [])
    incomplete = rep.get("incomplete")
    exit_code = rc
    if rc == 0 and incomplete:
        exit_code = EXIT_FAIL
    elif rc == 0 and partial and record.get("items"):
        print(
            "{} WARNING: the run finished, but not with the expected speed-ups: {}".format(
                _report.PREFIX, "; ".join(rep.get("partial_reasons") or [])
            ),
            file=sys.stderr,
            flush=True,
        )
    elif rc == 0 and partial:  # Without `items` in the kit's record, the outputs can't be confirmed.
        exit_code = EXIT_INACTIVE
    manifest.write(
        out_dir,
        rep,
        command="pred_bw",
        argv=argv_record,
        arm_argv=argv,
        exit_code=exit_code,
        det=det.describe(env, det_on, route=rep["route"]),
        env_stripped=stripped,
        extra={"job_rc": rc, "kit_record": record},
    )
    if partial and exit_code == EXIT_INACTIVE:
        _report.print_partial_line("; ".join(rep.get("partial_reasons") or []), exit_code=EXIT_INACTIVE)
    for g in rep.get("gated") or []:
        print("{} NOTE: {}".format(_report.PREFIX, g), file=sys.stderr, flush=True)
    _report.print_exit(
        mode,
        route=rep["route"],
        det=1 if det_on else 0,
        stripped=",".join(stripped) or "none",
        rc=rc,
        partial=",".join(partial) or "none",
        gated=len(rep.get("gated") or []),
        incomplete=incomplete or "none",
    )
    return exit_code


def cmd_check(args) -> int:
    mode = mode_from(args)
    rep = stack.activate(mode, det=det_from(args, mode), dry_run=True, route_label="cli")
    _report.print_ignored(rep)
    if args.json:
        print(json.dumps(rep, indent=1, default=str))
    if not rep.get("active"):
        return EXIT_OK if rep.get("mode") == "off" and not rep.get("reason") else EXIT_INACTIVE
    found = rep["kit_resolution"]
    if found.get("k1_wanted") and found["forward"] != "k1":
        print(
            "[chrombpnet-opt] WARNING: a command with -cm will be slower, because {}".format(found["skipped"][0]),
            file=sys.stderr,
        )
    return EXIT_OK


def cmd_warm(args) -> int:
    from . import warm

    mode = mode_from(args)
    try:
        m = modes.check_mode(mode)
    except ValueError as e:
        _report.print_mode_line({"active": False, "mode": (mode or "").strip().lower(), "reason": str(e)})
        return EXIT_INACTIVE
    if m == "off":
        print("{} warm needs --mode fast or --mode exact.".format(_report.PREFIX), file=sys.stderr)
        return EXIT_USAGE
    det_from(args, m)  # Reject --det, which requires `--mode off`.
    r = warm.run(m, regions=args.regions, n=args.n, out_dir=args.out_dir, timeout=args.timeout)
    return EXIT_OK if r["ok"] else (EXIT_INACTIVE if r.get("inactive") else EXIT_FAIL)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="chrombpnet-opt", description="Run ChromBPNet's pred_bw with speed-ups.", allow_abbrev=False
    )
    ap.add_argument("--version", action="version", version="chrombpnet_opt {}".format(__version__))
    sub = ap.add_subparsers(dest="command")
    sub.required = True

    def common(p):
        p.add_argument(
            "--mode",
            type=mode_arg,
            default=None,
            metavar="off|exact|fast",
            help=(
                "fast: predictions can differ slightly from the original's. exact: should match --mode off --det 1. "
                "off: run the original ChromBPNet. Default: {} if set, otherwise {}"
            ).format(modes.ENV, modes.DEFAULT_MODE),
        )
        p.add_argument(
            "--det",
            type=int,
            choices=(0, 1),
            default=None,
            metavar="0|1",
            help=(
                "1 turns on TensorFlow's determinism settings (TF32 off, deterministic ops, seed 0), as does {}=1. "
                "Only for --mode off. Default: 0"
            ).format(modes.ENV_DET),
        )

    p = sub.add_parser(
        "pred_bw", help="Get model prediction bigWigs. Takes the arguments of chrombpnet pred_bw", allow_abbrev=False
    )
    common(p)
    p.add_argument(
        "--items",
        default=None,
        metavar="FILE",
        help=(
            "Predict several regions files in one run (fast or exact). Replaces -r, -op and -os. Each line is: "
            "regions<TAB>output_prefix[<TAB>stats]"
        ),
    )
    p.set_defaults(fn=cmd_pred_bw)

    p = sub.add_parser("check", help="Check that a mode can run on this machine, without making predictions")
    common(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("warm", help="Predict a few regions to compile and cache the GPU kernels")
    common(p)
    p.add_argument("--regions", default=None, help="10 column bed file of regions (default: CHROMBPNET_OPT_REGIONS)")
    p.add_argument(
        "--n", type=int, default=None, help="Number of regions to predict, from the top of the file (default: 64)"
    )
    p.add_argument("--out", dest="out_dir", default=None)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.set_defaults(fn=cmd_warm)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    try:
        args, extras = ap.parse_known_args(argv)  # For pred_bw, unknown arguments are passed through unchanged.
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else EXIT_USAGE
    if args.command == "pred_bw":
        args.args = extras
    elif extras:
        ap.error("unrecognized arguments: {}".format(" ".join(extras)))
    try:
        return int(args.fn(args))
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return EXIT_USAGE
        return int(e.code or 0)
