"""Command-line entry point for e1-opt: score, check and warm.

Usage:
    e1-opt score [--mode off|exact] [--variant V] --parent-path P --mutants-path M --output-path O
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from typing import List, Optional

from . import ActivationError, __version__, accel, det, kit_score, modes, registry, report, stack, stock_score

from ._names import EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE

USAGE = f"""usage: e1-opt <command> [options]      (e1_opt {__version__})

  score   [--mode off|exact] [--variant V | --model-name Profluent-Bio/E1-V] [--det 0|1]
          --parent-path P --mutants-path M --output-path O   [other E1.tools.score options]
  check   [--variant V] [--mode off|exact]
  warm    [--variant V] [--mode off|exact] [--det 0|1]

Use "score" to score mutants, "check" to check the setup, and "warm" to fill the compile cache.

Modes: {' | '.join(modes.MODES)} (default: {modes.DEFAULT_MODE})
Variants: 150m | 300m | 600m (set with --variant or E1_VARIANT)
Set MODEL_OPT_VERBOSE=1 for more detail.
Exit codes: 0 success, 1 scoring failed, 2 invalid arguments, 3 setup error (for example, missing weights or no GPU)
"""


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


class NotActive(CliError):
    """Raised when --mode names a known but unsupported mode (exit 3)."""

    def __init__(self, msg: str):
        super().__init__(msg, EXIT_NOT_ACTIVE)


class Disagreement(CliError):
    """Conflicting mode or variant settings in the arguments or environment (exit 2)."""


def _parser(cmd: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"e1-opt {cmd}", add_help=True)
    ap.add_argument("--variant", default=None, help="Model size: 150m | 300m | 600m (default: E1_VARIANT)")
    ap.add_argument(
        "--mode",
        default=None,
        help=f"{' | '.join(modes.MODES)} (default: E1_OPT if set, otherwise {modes.DEFAULT_MODE})",
    )
    if cmd in ("score", "warm"):
        ap.add_argument(
            "--det", default=None, help="Set to 1 for deterministic results (default: E1_OPT_DET if set, otherwise 0)"
        )
    if cmd == "score":
        ap.add_argument(
            "--model-name", default=None, help="Profluent-Bio/E1-150m, E1-300m or E1-600m (same as --variant)"
        )
        ap.add_argument("--parent-path", default=None, help="Path to the parent FASTA file (one sequence)")
        ap.add_argument(
            "--mutants-path", default=None, help="Path to the FASTA file of mutants, each as long as the parent"
        )
        ap.add_argument("--output-path", default=None, help="Path to the output CSV file")
    return ap


def _resolve_det(value) -> int:
    v = value if value is not None else os.environ.get(stack.ENV_DET)
    try:
        lv = det.check_level(v if v is not None else 0)
    except ValueError as e:
        raise CliError(str(e))
    os.environ[stack.ENV_DET] = str(lv)  # Other modules read the determinism level from this variable.
    return lv


def _model_name_variant(a) -> None:
    """Fold upstream's --model-name into --variant, and note a local checkpoint."""
    mn = getattr(a, "model_name", None)
    if not mn:
        return
    pins = stack.load_pins()
    by_repo = {str(w.get("repo", "")).lower(): size for size, w in pins.WEIGHTS.items()}
    key = str(mn).strip().rstrip("/").lower()
    size = by_repo.get(key) or (key if key in pins.WEIGHTS else None) or by_repo.get("profluent-bio/" + key)
    if os.path.isfile(config := os.path.join(mn, "config.json")):
        if size:
            raise CliError(
                f"--model-name {mn!r} names both an original model and a local checkpoint. Use --variant, or ./{mn}"
            )
        with open(config, encoding="utf-8") as file:
            settings = json.load(file)
        if foreign := stack.foreign_settings(settings):
            raise CliError(f"{config} has settings that aren't E1's own: {foreign!a}. Remove them to use this command")
        size = next(
            (name for name, w in pins.WEIGHTS.items() if w["hidden_size"] == settings.get("hidden_size")),
            a.variant or "600m",
        )
        a.own_weights = mn
    if size is None:
        raise CliError(
            f"--model-name {mn!r}: give one of {', '.join(sorted(w.get('repo') for w in pins.WEIGHTS.values()))} (or "
            f"--variant {'|'.join(pins.WEIGHTS)})"
        )
    v = getattr(a, "variant", None)
    if v and str(v).strip().lower() != size:
        raise Disagreement(f"--model-name {mn} conflicts with --variant {v}. Use only one of them", EXIT_USAGE)
    a.variant = size


def _mode_arg(a) -> Optional[str]:
    """Return the mode from --mode, E1_OPT or the default, raising on conflicting settings."""
    v = getattr(a, "variant", None)
    env_v = (os.environ.get(stack.ENV_VARIANT) or "").strip().lower() or None
    if v and env_v and env_v != str(v).strip().lower():
        raise Disagreement(f"variant {v} conflicts with {stack.ENV_VARIANT}={env_v}. Use only one of them", EXIT_USAGE)
    m = getattr(a, "mode", None)
    if m is None:
        return (os.environ.get(stack.ENV) or "").strip().lower() or modes.DEFAULT_MODE
    try:
        m = modes.check_mode(m)
    except ValueError as e:
        raise NotActive(str(e)) if str(m).strip().lower() in modes.NOT_SHIPPED else CliError(str(e))
    dis = stack._mode_vs_env(m)
    if dis:
        raise Disagreement(dis + ". Use only one of them", EXIT_USAGE)
    return m


def _options(words: List[str]) -> dict:
    return dict(
        word.split("=", 1) if word.startswith("--") and "=" in word else (word, after)
        for word, after in zip(words, [*words[1:], ""])
    )


def warn_of_repeated_headers(words: List[str]) -> None:
    """Warn about repeated FASTA headers.

    Skip pipes, since reading one here would consume it before E1 does.
    """
    given = _options(words)
    for path in filter(os.path.isfile, (given.get(f"--{name}-path", "") for name in ("parent", "mutants", "context"))):
        with contextlib.suppress(OSError), open(path, errors="surrogateescape") as file:
            headers = [line.strip() for line in file if line.startswith(">")]
            if lost := len(headers) - len(set(headers)):
                report.warn_twice(
                    f"E1 skips {lost} of the {len(headers)} records in {path!a}, because it keeps only the last one "
                    "with each header. Give every record a unique header."
                )


def _sequences(path: str) -> List[str]:
    """Return a FASTA file's sequences as E1 reads them.

    Return an empty list for a pipe, since reading it here would consume it before E1 does.
    """
    with open(path if os.path.isfile(path) else os.devnull) as file:
        records = "".join("\n" + line.strip() for line in file if not line.startswith(";")).split("\n>")[1:]
    return list({header: "".join(lines) for header, *lines in (record.split("\n") for record in records)}.values())


def smaller_batches(words: List[str]) -> List[str]:
    """Cap --max-batch-tokens, since E1 can give wrong scores for batches of over 168 rows with a context."""
    given = _options(words)
    with contextlib.suppress(KeyError, OSError, ValueError):
        contexts, (parent,) = _sequences(given["--context-path"]), _sequences(given["--parent-path"])
        if short := [
            context
            for context in contexts
            if 169 * len(f"{context},{parent}") <= int(given.get("--max-batch-tokens", 65536))
        ]:
            mutants = _sequences(given["--mutants-path"]) or ["?" * len(parent)]
            rows = (
                1
                if "wildtype" in given.get("--scoring-method", "").lower()
                else sum(len(set(letters)) > 1 for letters in zip(parent, *mutants))
            )
            if struck := [context for context in short if rows * short.count(context) > 168]:
                most = 169 * len(f"{min(struck, key=len)},{parent}") - 1
                report.emit(
                    f"{report.PREFIX} NOTE: Using --max-batch-tokens {most}, since E1 can give wrong scores in a "
                    "batch of over 168 rows with a context.",
                    sys.stderr,
                )
                return ["--max-batch-tokens", str(most)]
    return []


def warn_of_a_local_e1(env: dict) -> None:
    if env.get("PYTHONSAFEPATH") and os.path.isfile("E1/modeling.py"):
        finds_another = (
            "import importlib.util, os, sys; sys.exit(not os.path.samefile('E1', "
            "importlib.util.find_spec('E1').submodule_search_locations[0]))"
        )
        if subprocess.run([sys.executable, "-c", finds_another], env=env, capture_output=True).returncode:
            report.warn_twice(
                "Using the installed E1, not the copy in the working directory. If that copy is yours and you want "
                "to use it, add this directory to PYTHONPATH."
            )


def cmd_score(argv: List[str]) -> int:
    # Unknown options are passed to upstream's scoring tool unchanged.
    a, passthrough = _parser("score").parse_known_args(argv)
    t_start = time.perf_counter()
    _model_name_variant(a)
    mode = _mode_arg(a)
    lv = _resolve_det(a.det)
    missing = [
        k
        for k, x in (
            ("--parent-path", a.parent_path),
            ("--mutants-path", a.mutants_path),
            ("--output-path", a.output_path),
        )
        if not x
    ]
    if missing:
        raise CliError(
            f"score requires --parent-path, --mutants-path and --output-path (missing: {', '.join(missing)})"
        )
    is_local = "://" not in a.output_path
    scores = os.path.join(os.getcwd(), os.path.expanduser(a.output_path)) if is_local else a.output_path
    off = mode == "off"
    rc_all, variant, kernels_line, complete, lines = EXIT_OK, a.variant, None, False, []
    try:
        rep = stack.activate(mode, a.variant, route="score", extra={"own_weights": getattr(a, "own_weights", None)})
        if not rep.get("active") and rep.get("reason") != report.OFF_REASON:
            rc_all = EXIT_NOT_ACTIVE
            return rc_all
        pins = stack.load_pins()
        v = variant = rep["variant"]
        tool_args = [
            "--model-name", getattr(a, "own_weights", None) or registry.snapshot_dir(v, pins), "--parent-path", a.parent_path,
            "--mutants-path", a.mutants_path, "--output-path", scores, *passthrough,
        ]
        warn_of_repeated_headers(tool_args)
        tool_args += smaller_batches(tool_args)
        env, unset = stock_score.clean_env(os.environ)  # Start the tool from an environment with kit variables removed.
        env.update(det.env_for(pins, lv))
        env.setdefault("HF_TOKEN_PATH", os.devnull)  # Ignore stored Hugging Face logins unless HF_TOKEN_PATH is set.
        if "TRITON_CACHE_DIR" not in env:  # Compile in one process, since workers wouldn't share its cache.
            env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        # For non-editable installs, make the subprocess import this package from the source tree.
        if not os.path.isdir(os.path.join(stack.opt_home(), "forward", stack.KIT_RELDIR)):
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [os.path.dirname(stack.forward_root()), env.get("PYTHONPATH")])
            )
        warn_of_a_local_e1(env)
        if is_local:
            os.makedirs(os.path.dirname(scores), exist_ok=True)
        report.emit(report.ready_line(v, time.perf_counter() - t_start))
        if unset:
            report.emit(report.stripped_line(unset))
        py, pins_path = sys.executable, stack.pins_path()
        cmd = (
            stock_score.command(py, v, lv, pins_path, tool_args)
            if off
            else kit_score.command(py, tool_args, det=lv, variant=v, pins_path=pins_path)
        )
        rc, wall, lines = kit_score.relay(cmd, env, cwd=os.getcwd())
        kernels_line = next((s for s in lines if report.RE_KERNELS.match(s)), None)
        complete = rc == 0 and (os.path.exists(scores) or not is_local)
        report.emit(report.score_line(os.path.basename(scores), wall, stock=off))
        rc_all = EXIT_OK if complete else EXIT_FAIL
        # Message from an uncaught kit error in the tool's process, if any.
        why = kit_score.refusal(lines) if not off else None
        # Reason from the subprocess's NOT ACTIVE line, if it printed one.
        child_said = next(
            (report.RE_NOT_ACTIVE.match(x).group("reason") for x in lines if report.RE_NOT_ACTIVE.match(x)), None
        )
        if not off and why is None and child_said is None and rc == 0 and kernels_line is None:
            why = "E1 finished, but didn't report that the optimizations were applied"
        if why is not None or child_said is not None or (rc == EXIT_NOT_ACTIVE and not off):
            if child_said is None:  # Don't duplicate the child's NOT ACTIVE line, which was already relayed.
                report.emit(report.not_active_line(why or f"E1 exited with code {rc}"))
            rc_all = EXIT_NOT_ACTIVE
        return rc_all
    finally:
        lost = _fell_back([kernels_line])  # If any kernel fell back, `exact` runs the original code, so report `off`.
        (print if report.fell_back(lines) else report.emit)(
            report.exit_line(
                "off" if (lost or report.fell_back(lines)) and rc_all == EXIT_OK and complete else mode,
                variant,
                complete=complete,
                kernels_fallback=lost,
                rc=rc_all,
            )
        )


def _fell_back(kernel_lines) -> List[str]:
    """Return the accelerators not marked `engaged` on the KERNELS lines, in ACCELERATORS order."""
    seen = set()
    for s in kernel_lines:
        m = report.RE_KERNELS.match(s) if s else None
        if m:
            seen.update(n for n in accel.ACCELERATORS if not m.group(n).startswith("engaged:"))
    return [n for n in accel.ACCELERATORS if n in seen]


def cmd_check(argv: List[str]) -> int:
    a = _parser("check").parse_args(argv)
    mode = _mode_arg(a)
    rep = stack.activate(mode, a.variant, dry_run=True, route="check")
    # If activation would fail, use the same exit code as a real activation.
    return EXIT_OK if rep.get("would_refuse") is None else EXIT_NOT_ACTIVE


def cmd_warm(argv: List[str]) -> int:
    from . import warm

    a = _parser("warm").parse_args(argv)
    mode = _mode_arg(a)
    lv = _resolve_det(a.det)
    res = warm.run(mode, a.variant, det=lv)
    if res.get("exit_code") == EXIT_NOT_ACTIVE:
        return EXIT_NOT_ACTIVE
    return EXIT_OK if res.get("status") == "PASS" else EXIT_FAIL


COMMANDS = {"score": cmd_score, "check": cmd_check, "warm": cmd_warm}


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    os.environ["PYTHONSAFEPATH"] = "1"  # Keep the working directory off child processes' import path.
    cmd = argv[0]
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(report.error_line(f"unknown command {cmd!r}") + "\n" + USAGE, end="", file=sys.stderr)
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except (Disagreement, NotActive) as e:
        report.emit(report.not_active_line(str(e)))
        return e.code
    except CliError as e:
        report.emit(report.error_line(str(e)), stream=sys.stderr)
        return e.code
    except ActivationError:
        return EXIT_NOT_ACTIVE


if __name__ == "__main__":
    sys.exit(main())
