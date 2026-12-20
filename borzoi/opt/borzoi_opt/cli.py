"""Command-line interface for the Borzoi kit: `sad` scores variants, `check` does a dry run.

    borzoi-opt sad [--mode exact|off] [--det 0|1] [--allow-partial] [--] <borzoi_sad.py arguments>
    borzoi-opt check [--mode M] [--det 0|1] [--json]

An optimization that falls back does not change the job's exit code.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

from . import kit, modes, report, stock_sad

PROG = "borzoi-opt"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
USAGE = f"""usage: {PROG} <command> [--mode exact|off] ...

  sad     [--mode M] [--det 0|1] [--allow-partial] [--] <borzoi_sad.py arguments>
          Score the variants in a VCF file.
  check   [--mode M] [--det 0|1] [--json]
          Check the setup without running the model.

  --mode           exact: faster, and should match off with --det 1. off: the original script.
                   You can also set BORZOI_OPT=<mode>. [Default: {modes.DEFAULT_MODE}]
  --det            1 makes runs reproducible: fixed CPU instruction set, one BLAS thread, no cuDNN autotuning. [Default: 0]
  --allow-partial  No longer needed, and has no effect.

  Set MODEL_OPT_VERBOSE=1 to print detailed status lines.
"""
ALLOW_PARTIAL_ENV = "BORZOI_OPT_ALLOW_PARTIAL"  # Set to 1 for the same effect as `--allow-partial`.
STOCK_ENV_KEEP = ("BORZOI_HG38",)  # Upstream's data-path variable, kept for mode `off`.
KIT_STAMP_FILE = "kit_stamp.json"  # Run record that the kit's entry point writes to KIT_STAMP_DIR.
STOCK_PROOF_FILE = "stock_env_proof.json"
DET_VALUES = {"0": False, "1": True}


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def split_own(
    argv: List[str], own_value: Tuple[str, ...] = ("--mode",), own_flag: Tuple[str, ...] = ()
) -> Tuple[dict, List[str]]:
    """Split leading CLI options from the arguments passed through to borzoi_sad.py."""
    own: dict = {}
    rest = list(argv)
    while rest:
        a = rest[0]
        if a == "--":
            rest.pop(0)
            break
        name, eq, val = a.partition("=")
        if name in own_value:
            rest.pop(0)
            if not eq:
                if not rest:
                    raise CliError(f"{name} requires a value")
                val = rest.pop(0)
            own[name.lstrip("-").replace("-", "_")] = val
        elif name in own_flag and not eq:
            rest.pop(0)
            own[name.lstrip("-").replace("-", "_")] = True
        else:
            break
    return own, rest


def resolve_mode(own_mode: Optional[str], environ=None) -> str:
    environ = os.environ if environ is None else environ
    env_mode = (environ.get(modes.ENV) or "").strip().lower() or None
    if own_mode is not None and env_mode is not None and own_mode.lower() != env_mode:
        raise CliError(f"--mode {own_mode} conflicts with {modes.ENV}={env_mode}. Set only one of them.")
    return modes.check_mode(own_mode or env_mode or modes.DEFAULT_MODE)


def det_from(own: dict) -> bool:
    v = str(own.get("det", "0")).strip()
    if v not in DET_VALUES:
        raise CliError(f"--det takes 0 or 1 (got {v!r})")
    return DET_VALUES[v]


def allow_partial_from(own: dict, environ=None) -> bool:
    """Return True if `--allow-partial` or BORZOI_OPT_ALLOW_PARTIAL=1 is set."""
    environ = os.environ if environ is None else environ
    return bool(own.get("allow_partial")) or (environ.get(ALLOW_PARTIAL_ENV) or "").strip() == "1"


def kit_command(rep: dict, stock_args: List[str], stamp_dir: str, environ=None) -> Tuple[List[str], dict]:
    env = dict(os.environ if environ is None else environ)
    env.pop(modes.ENV, None)  # Unset BORZOI_OPT so its hook does not run again in the child.
    env.update(rep["env"])
    env["KIT_STAMP_DIR"] = stamp_dir
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return [sys.executable, rep["entry"]] + list(stock_args), env


def stock_command(rep: dict, stock_args: List[str], stamp_dir: str, environ=None) -> Tuple[List[str], dict]:
    env = {
        k: v
        for k, v in (os.environ if environ is None else environ).items()
        if not (k.startswith(modes.KIT_ENV_PREFIX) and k not in STOCK_ENV_KEEP) and k != modes.ENV
    }
    kd = kit.kit_dir()
    if env.get("PYTHONPATH"):
        keep = [
            p
            for p in env["PYTHONPATH"].split(os.pathsep)
            if p and not os.path.realpath(p).startswith(os.path.realpath(kd))
        ]
        if keep:
            env["PYTHONPATH"] = os.pathsep.join(keep)
        else:
            env.pop("PYTHONPATH")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.update(rep.get("env") or {})
    st = rep["stock"]
    cmd = [
        sys.executable, *["-s"] * sys.flags.no_user_site,  # See the same packages as this process.
        stock_sad.__file__, "--proof-json", os.path.join(stamp_dir, STOCK_PROOF_FILE),
        "--stock-entry", st["entry"], "--stock-sha256", st["sha256"] or "", "--kit-dirs", kd, "--",
    ] + list(stock_args)
    return cmd, env


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def run_job(cmd: List[str], env: dict) -> int:
    """Run the job, forwarding SIGINT and SIGTERM, and return a shell-style exit code.

    Keeps waiting after a signal so the job can close sad.h5.
    """
    # Arguments such as <(zcat x.vcf.gz) need inherited descriptors.
    job = subprocess.Popen(cmd, env=env, close_fds=False)
    numbers = signal.SIGINT, signal.SIGTERM
    before = signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
    try:
        while (rc := job.poll()) is None:
            got = signal.sigtimedwait(numbers, 0.05)
            # Ctrl-C already reaches the job, so forward only process-sent signals.
            if got and got.si_code <= 0:
                job.send_signal(got.si_signo)
    finally:
        job.kill()
        signal.pthread_sigmask(signal.SIG_SETMASK, before)
    if rc == -signal.SIGINT:
        raise KeyboardInterrupt
    return rc if rc >= 0 else 128 - rc


def cmd_sad(argv: List[str]) -> int:
    own, stock_args = split_own(argv, ("--mode", "--det"), ("--allow-partial",))
    mode = resolve_mode(own.get("mode"))
    det = det_from(own)
    allow_partial = allow_partial_from(own)
    if mode != "off":
        modes.drop_kit_variables()
    rep = modes.resolve(mode, route="cli", det=det)
    if not rep["ok"] and mode != "off":
        report.log(report.runs_as_off_line(rep))
        mode, rep = "off", modes.resolve("off", route="cli", det=det)
    # Run a modified borzoi_sad.py as is to preserve its edits.
    if (
        rep["ok"]
        and rep["stock"]["entry"]
        and not rep["stock"]["pinned"]
        and not kit.same_code(rep["stock"]["entry"], rep["entry"])
    ):
        lost = (
            "the post-processing optimizations"
            if "borzoi_opt._autoload" in sys.modules
            else "any optimizations, because borzoi_opt is not installed"
        )
        report.log(
            f"{report.PREFIX} ROUTED post=original:script — {rep['stock']['entry']} differs from the pinned version, "
            f"so it runs as written, without {lost}"
        )
        if "borzoi_opt._autoload" not in sys.modules:  # Otherwise the job prints this itself.
            report.log(f"{report.PREFIX} WARNING: a speedup is off: {kit.ENTRY} has been edited")
        return run_job(
            [sys.executable, rep["stock"]["entry"], *stock_args],
            {**os.environ, **(modes.DET_RECIPE if det else {}), modes.ENV: mode},
        )
    report.log(report.activation_line(rep))
    if not rep["ok"]:
        return EXIT_NOT_ACTIVE
    stamp_dir = tempfile.mkdtemp(prefix="borzoi_opt_")
    try:
        cmd, env = (
            stock_command(rep, stock_args, stamp_dir) if mode == "off" else kit_command(rep, stock_args, stamp_dir)
        )
        rc = run_job(cmd, env)
        if rc == 0 and mode != "off" and os.path.isdir(stamp_dir) and not os.listdir(stamp_dir):
            report.log(
                f"{report.PREFIX} ERROR: the job did not write its run record, so it may not have "
                "finished. Check its output."
            )
            return EXIT_NOT_ACTIVE
        stamp = _read_json(os.path.join(stamp_dir, KIT_STAMP_FILE)) if mode != "off" else None
        proof = _read_json(os.path.join(stamp_dir, STOCK_PROOF_FILE)) if mode == "off" else None
    finally:
        shutil.rmtree(stamp_dir, ignore_errors=True)
    if rc and not report.verbose():
        report.log(f"{report.PREFIX} {kit.ENTRY} failed with exit code {rc}")
    if mode == "off":
        exit_code = rc
        # A failed environment check must not pass as a clean upstream run.
        if proof is not None and not proof.get("ok"):
            exit_code = rc or EXIT_NOT_ACTIVE
        report.log_verbose(report.exit_line(mode, rc, proof=proof))
        return exit_code
    rep.update(modes.applied(rep, stamp))
    rep["allow_partial"] = allow_partial
    partial = list(rep.get("partial") or [])
    gated_levers = list(rep.get("gated_levers") or [])
    for g in rep.get("gated") or []:
        report.log(f"{report.PREFIX} GATED {g}")
    for r_ in rep.get("routed") or []:
        report.log(report.routed_line(r_))
    if rc == 0 and (partial or gated_levers):  # A failed job has already printed its own error.
        report.log(
            report.partial_line(
                partial + gated_levers, list(rep.get("partial_reasons") or []) + list(rep.get("gated") or [])
            )
        )
    report.log_verbose(
        report.exit_line(
            mode,
            rc,
            stamp,
            partial=partial,
            allow_partial=allow_partial,
            gated=rep.get("gated"),
            routed=rep.get("routed"),
        )
    )
    return rc


def cmd_check(argv: List[str]) -> int:
    own, rest = split_own(argv, ("--mode", "--det"), ("--json",))
    if rest:
        raise CliError(f"unexpected arguments for check: {rest}")
    mode = resolve_mode(own.get("mode"))
    rep = modes.resolve(mode, route="cli", dry_run=True, det=det_from(own))
    report.log(report.activation_line(rep))
    if own.get("json"):
        print(json.dumps(rep, indent=1, default=str))
    else:
        from . import registry

        for name, lv in registry.by_mode(mode).items():
            print(f"  optimization {name}: type={lv.cls} numerics={lv.tier} ({lv.file})")
    return EXIT_OK if rep["ok"] else EXIT_NOT_ACTIVE


COMMANDS = {"sad": cmd_sad, "check": cmd_check}


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return EXIT_OK if argv else EXIT_USAGE
    cmd = argv[0]
    if cmd not in COMMANDS:
        print(f"{PROG}: unknown command {cmd!r}\n{USAGE}", file=sys.stderr)
        return EXIT_USAGE
    try:
        return COMMANDS[cmd](argv[1:])
    except CliError as e:
        report.log(f"{report.PREFIX} {'NOT ACTIVE' if e.code == EXIT_NOT_ACTIVE else 'usage'}: {e}")
        return e.code
    except modes.ActivationError as e:
        report.log(f"{report.PREFIX} NOT ACTIVE: {e}")
        return EXIT_NOT_ACTIVE
