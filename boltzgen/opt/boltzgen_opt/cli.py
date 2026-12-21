"""Command-line entry point for the BoltzGen optimization kit.

Usage:
    python -m boltzgen_opt {design,check,warm} [--mode exact|fast|big|off] ...

A mode other than `off` that cannot enable all its optimizations exits with an error. If the only
cost is speed, it prints a warning instead.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import random
import re
import sys
from typing import List, Optional

from . import command_faults, design, manifest, modes, report, stack, warm
from .codes import EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE  # noqa: E402

USAGE = """usage: boltzgen-opt <command> [options]
  design  <spec.yaml>... --output DIR [--mode exact|fast|big|off] [--seed N] [<any `boltzgen run` option: --protocol --num_designs --diffusion_batch_size --steps --cache ...>]
  check   [--mode exact|fast|big|off]
  warm    [--mode exact|fast|big|off]
"""
# Error detail for when some optimizations fell back during the run.
IN_RUN_WHERE = (
    "in the run: the outputs in {out} were produced without some of this mode's optimizations, and may be wrong"
)


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def exit_for(child_rc: int, rep: dict, where: str = None) -> int:
    """Return the exit code for a child's return code and run report."""
    if child_rc == EXIT_NOT_ACTIVE:
        return EXIT_NOT_ACTIVE
    if child_rc != 0:
        return EXIT_FAIL
    if rep.get("partial") and not stack.carries_on(
        rep.get("mode"), stack.partial_levers(rep), rep.get("fallback_reasons") or {}
    ):
        report.say(report.partial_exit_line(stack.partial_levers(rep), rep.get("fallback_reasons"), where=where))
        return EXIT_NOT_ACTIVE
    return EXIT_OK


def effective_mode(flag: Optional[str]) -> str:
    env_mode = modes.mode_from_env()
    if flag and env_mode and flag != env_mode:
        raise CliError(f"--mode {flag} disagrees with {modes.ENV}={env_mode}. Set only one of them.")
    try:
        return modes.check_mode(flag or env_mode)
    except ValueError as e:
        raise CliError(str(e)) from e


# Upstream `boltzgen run` options and their arity, as in boltzgen 0.3.2, cli/boltzgen.py
# add_configure_arguments + add_models_download_options + the configure parser's --steps.
# 1 = one value, "+" = one or more values, 0 = a flag.
UPSTREAM_OPTIONS = {
    "--protocol": 1,
    "--config": "+",
    "--num_workers": 1,
    "--config_dir": 1,
    "--use_kernels": 1,
    "--moldir": 1,
    "--reuse": 0,
    "--num_designs": 1,
    "--diffusion_batch_size": 1,
    "--design_checkpoints": "+",
    "--step_scale": 1,
    "--noise_scale": 1,
    "--skip_inverse_folding": 0,
    "--inverse_fold_num_sequences": 1,
    "--inverse_fold_checkpoint": 1,
    "--inverse_fold_avoid": 1,
    "--only_inverse_fold": 0,
    "--folding_checkpoint": 1,
    "--affinity_checkpoint": 1,
    "--budget": 1,
    "--alpha": 1,
    "--filter_biased": 1,
    "--metrics_override": "+",
    "--additional_filters": "+",
    "--size_buckets": "+",
    "--refolding_rmsd_threshold": 1,
    "--force_download": 0,
    "--models_token": 1,
    "--steps": "+",
}
KIT_HANDLED_UPSTREAM_OPTIONS = ("--output", "--cache", "--devices")
CREDENTIAL_OPTION = "--models_token"


def refuse_the_credential_option(words: List[str], upstreams: bool) -> None:
    bare = CREDENTIAL_OPTION.lstrip("-")
    for w in words:
        name = w.split("=", 1)[0]
        near = name.replace(" ", "").lstrip("-").lower().replace("-", "_")
        if name.startswith("-") and (
            "token" in near or len(near) >= len("model") and (bare.startswith(near) or near.startswith(bare))
        ):
            raise CliError(
                f"design: {CREDENTIAL_OPTION}, its abbreviations and any option containing 'token' are not supported, "
                "because design saves its command line in the output directory. Set the token in the environment "
                "variable HF_TOKEN instead"
            )
        if upstreams and len(name) >= len("--m") and CREDENTIAL_OPTION.startswith(name):
            raise CliError(
                "design: --m, --mo, --mod or --mode appears after `--` or as another option's value, where BoltzGen "
                f"may read it as {CREDENTIAL_OPTION}, which is not supported. Move --mode before `--`, give the "
                "preceding option a value, or write the BoltzGen option's full name. For a token, set HF_TOKEN"
            )


def split_design_argv(argv: List[str]):
    """Split `design` arguments into `(own, upstream)`, keeping upstream's in order.

    Everything after a bare `--` goes to upstream unchanged.
    """
    own, up, i = [], [], 0
    while i < len(argv):
        w = argv[i]
        name = w.split("=", 1)[0] if w.startswith("--") else None
        if w == "--":
            up.extend(argv[i + 1 :])
            break
        if name in UPSTREAM_OPTIONS:
            n = UPSTREAM_OPTIONS[name]
            up.append(w)
            i += 1
            if "=" in w or n == 0:
                continue
            if n == 1:
                if i >= len(argv):
                    raise CliError(f"design: BoltzGen option {name} requires a value")
                up.append(argv[i])
                i += 1
            else:
                j = i
                while j < len(argv) and not argv[j].startswith("--"):
                    up.append(argv[j])
                    j += 1
                if j == i:
                    raise CliError(f"design: BoltzGen option {name} requires one or more values")
                i = j
            continue
        if name is not None and name not in KIT_HANDLED_UPSTREAM_OPTIONS + ("--mode", "--seed", "--help"):
            raise CliError(
                f"design: unknown option {name} (design options: --output --mode --seed --cache --devices. For "
                "BoltzGen options, see `boltzgen run --help`)"
            )
        own.append(w)
        i += 1
    return own, up


def _gpu_for_report():
    return stack.gpu_probe()


def _not_active(
    mode: str, reason: str, out_dir: Optional[str], argv, gpu=None, gate=None, res=None, command: str = "design"
) -> int:
    rep = {"active": False, "mode": mode, "form": "process", "reason": reason, "gpu": gpu, "gpu_gate": gate}
    if res is not None:
        rep["switches"] = modes.describe_line(res)
    report.emit(rep)
    if out_dir:
        manifest.write(out_dir, rep, command=command, argv=argv, exit_code=EXIT_NOT_ACTIVE)
    return EXIT_NOT_ACTIVE


_LOCKS = contextlib.ExitStack()


def cmd_design(argv: List[str]) -> int:
    with _LOCKS:
        return _design(argv)


def _lock_output(out: str) -> None:
    """Lock `out` against concurrent runs.

    The folder lock does not work across machines, so a file inside is locked too.
    """
    for lock, path, flags in (
        (fcntl.flock, out, os.O_RDONLY),
        (fcntl.lockf, os.path.join(out, ".lock"), os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK),
    ):
        try:
            _LOCKS.callback(os.close, descriptor := os.open(path, flags, 0o666))
            lock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CliError(
                f"another run is writing to {out}, and the two would overwrite each other's designs. Wait for it to "
                "finish, or use a different output directory"
            ) from None
        except OSError:  # Some file systems do not support locking.
            pass


def _absolute(path) -> str:
    """Like os.path.abspath, but resolve `..` after a symlink as the OS does."""
    plain, (folder, name) = os.path.abspath(path), os.path.split(path)
    if os.path.realpath(plain) == os.path.realpath(path):
        return plain
    return os.path.normpath(os.path.join(os.path.realpath(folder), name))


def _design(argv: List[str]) -> int:
    if any(w == "-h" or (len(w) > 2 and "--help".startswith(w)) for w in argv):
        argv = ["--help"]
    p = argparse.ArgumentParser(
        prog="boltzgen-opt design",
        add_help=True,
        usage=(
            "boltzgen-opt design <spec.yaml>... --output DIR [--mode exact|fast|big|off] [--seed N] "
            "[<boltzgen run options>]"
        ),
        description=(
            "Options of `boltzgen run` (--protocol, --num_designs, --diffusion_batch_size, --steps, "
            "--design_checkpoints, --num_workers, --use_kernels, --config, ...) are passed unchanged to "
            "BoltzGen's configure step. --models_token is not supported."
        ),
    )
    p.add_argument("spec", nargs="+", help="One or more design spec YAML files.")
    p.add_argument("--output", required=True, help="Output directory for BoltzGen's results, opt_manifest.json and the kit's logs.")
    p.add_argument("--mode", default=None, choices=list(modes.MODES))
    p.add_argument("--seed", type=int, default=None, help="Base seed. Step i of the pipeline uses seed + i, and BoltzGen's conformer generator is also seeded from it. If not set, off mode runs BoltzGen unseeded, and the other modes pick a random seed.")
    p.add_argument("--cache", default=None, help=f"Directory where model weights are stored, passed to BoltzGen's --cache. Default: ${stack.ENV_CACHE}.")
    p.add_argument("--devices", type=int, default=None, help="Number of GPUs, passed to BoltzGen's --devices. Default: all visible GPUs.")
    own, upstream = split_design_argv(argv)
    a = p.parse_args(own)
    refuse_the_credential_option([*upstream, a.cache or ""], upstreams=True)
    if any(w.startswith("--ou") for w in upstream):  # Upstream also accepts abbreviations of --output.
        raise CliError("design: give --output only once, before `--`")
    a.output = _absolute(a.output)  # One run directory shared by this process, `configure` and the pipeline steps.
    a.spec = [_absolute(spec) for spec in a.spec]
    if len({os.path.splitext(os.path.basename(spec))[0] for spec in a.spec}) < len(a.spec):
        raise CliError("two specs have the same file name, so their designs would overwrite each other. Rename one")
    a.out = a.output
    mode = effective_mode(a.mode)
    res = modes.resolve(mode, stack.opt_home())
    cache = a.cache or os.environ.get(stack.ENV_CACHE)
    stack.warn_of_failed_weights(cache)
    user_args = upstream + (["--devices", str(a.devices)] if a.devices is not None else [])
    gpu = _gpu_for_report()
    gate = "n/a"
    if res.active:
        if a.seed is None:
            a.seed = random.SystemRandom().randrange(2**31)
            report.say(f"{report.PREFIX} NOTE no --seed was given, so this run uses --seed {a.seed}")
        reason, gate = stack.gates(res, gpu)
        if reason is not None:
            return _not_active(mode, reason, a.out, argv, gpu, gate, res)
    os.makedirs(a.out, exist_ok=True)
    # In mode `off`, Slurm tasks may share one run, so only task 0 locks.
    if mode != "off" or os.environ.get("SLURM_PROCID", "0") == "0":
        _lock_output(a.out)
    where = IN_RUN_WHERE.format(out=a.out)
    try:
        conf = design.configure(a.spec, a.out, user_args, cache, mode=mode)
        if res.active and conf.get("steps") and not design.gpu_steps_of(a.out):
            report.say(
                f"{report.PREFIX} NOTE this call runs only BoltzGen's CPU steps ({' '.join(conf['steps'])}), which "
                "the kit does not optimize, so it runs as --mode off"
            )
            mode = "off"
            res = modes.resolve(mode, stack.opt_home())
        exp = design.kernel_expectation(mode, a.out, conf)
        command_faults.save_results(a.out, off=not res.active)
        if res.active:
            run = design.run_kit(res, a.out, a.seed, echo=True, exp=exp)
            if (why := design.missing_kernels(run)) and not re.search(r"--use_k\w*[ =]true", " ".join(upstream)):
                report.say(
                    f"{report.PREFIX} WARNING: starting again with --use_kernels false, because the kit can't use the "
                    f"cuEquivariance kernels. Cause: {why}. This run may be slower and need more GPU memory, and its "
                    "results may differ from a normal run with the same seed."
                )
                conf = design.configure(a.spec, a.out, user_args + ["--use_kernels", "false"], cache, mode=mode)
                run = design.run_kit(res, a.out, a.seed, echo=True, exp=design.kernel_expectation(mode, a.out, conf))
        else:
            run = design.run_stock(a.out, a.seed, echo=True)
        run["gpu_gate"] = gate
        run["designs"] = design.account_designs(a.out, run)
        rep = design.process_report(res, run, gpu)
        if (
            (rep.get("active") and rep.get("dropped_env"))
            or rep.get("partial")
            or rep.get("levers_fallback")
            or not (rep.get("active") or str(rep.get("reason")).startswith("mode off"))
            or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        ):
            report.emit(rep)
        rc = exit_for(run["rc"], rep, where=where)
        if rc == EXIT_OK and (why := design.missing_results(a.out, run["designs"])):
            report.say(f"{report.PREFIX} ERROR: {why}")
            rc = EXIT_FAIL
        if rc == EXIT_OK and run["designs"].get("produced"):
            report.say(f"{report.PREFIX} {run['designs']['produced']} design(s) are in {a.out}")
        manifest.write(
            a.out,
            rep,
            command="design",
            argv=argv,
            exit_code=rc,
            designs=run["designs"],
            extra={
                "configure": conf,
                "seed": a.seed,
                "run": {
                    k: v
                    for k, v in run.items()
                    if k not in ("levers_applied", "levers_fallback", "fallback_reasons", "designs")
                },
            },
        )
        return rc
    except design.DesignError as e:
        report.say(f"{report.PREFIX} ERROR: {e}")
        manifest.write(
            a.out,
            {"active": False, "mode": mode, "form": "process", "reason": str(e), "gpu": gpu},
            command="design",
            argv=argv,
            exit_code=EXIT_FAIL,
        )
        return EXIT_FAIL


def cmd_check(argv: List[str]) -> int:
    p = argparse.ArgumentParser(prog="boltzgen-opt check", add_help=True)
    p.add_argument("--mode", default=None, choices=list(modes.MODES))
    a = p.parse_args(argv)
    mode = effective_mode(a.mode)
    try:
        rep = stack.activate(mode, dry_run=True)
    except (ValueError, stack.ActivationError) as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE) from e
    if rep.get("reason") or rep.get("dropped_env") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        report.emit(rep)
    else:
        report.say(f"{report.PREFIX} Check finished.")
    if mode == "off":
        return EXIT_OK
    return EXIT_OK if rep.get("reason") is None else EXIT_NOT_ACTIVE


def cmd_warm(argv: List[str]) -> int:
    p = argparse.ArgumentParser(prog="boltzgen-opt warm", add_help=True)
    p.add_argument("--mode", default=None, choices=list(modes.MODES))
    a = p.parse_args(argv)
    mode = effective_mode(a.mode)
    res = modes.resolve(mode, stack.opt_home())
    gpu = _gpu_for_report()
    if res.active:
        reason, gate = stack.gates(res, gpu)
        if reason is not None:
            return _not_active(mode, reason, None, argv, gpu, gate, res, command="warm")
    stack.warn_of_failed_weights(os.environ.get(stack.ENV_CACHE))
    r = warm.run(mode, gpu=gpu)
    if r.get("exit", EXIT_FAIL) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        report.say(f"{report.PREFIX} {warm.summary_line(r)}")
    else:
        report.say(f"{report.PREFIX} Warm-up finished.")
    return r.get("exit", EXIT_FAIL)


COMMANDS = {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}


def main(argv: Optional[List[str]] = None) -> int:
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
        refuse_the_credential_option(argv[1:], upstreams=False)
        return fn(argv[1:])
    except CliError as e:
        report.say(f"{report.PREFIX} ERROR: {e}")
        return e.code
    except ValueError as e:
        report.say(f"{report.PREFIX} ERROR: {e}")
        return EXIT_USAGE
