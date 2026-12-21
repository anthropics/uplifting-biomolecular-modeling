"""Command-line entry point for ProGen2 sampling and scoring.

Usage:
    python -m progen2_opt {sample,score,check} [--mode MODE] [upstream flags]

`sample` and `score` take the flags of upstream's sample.py and likelihood.py, plus --input and
--out_dir for multi-item jobs.
"""

from __future__ import annotations

import argparse
import os
import sys

from . import report
from .modes import DEFAULT_MODE, MODEL_NAMES, MODES, NOT_SHIPPED_MODES, STOCK_DEFAULT_MODEL, variant_of_model
from .outputs import SAMPLE_ARG_OF
from .score import KIT_REFUSED

PROG = "python -m progen2_opt"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3

# Upstream's flags, keyed by argparse dest. Follows sample.py main() L112-122 and likelihood.py main() L122-128.
JOB_FLAGS = {
    "sample": {
        "device": "--device",
        "rng_deterministic": "--rng-deterministic",
        "fp16": "--fp16",
        "sanity": "--sanity",
    },
    "score": {
        "device": "--device",
        "rng_seed": "--rng-seed",
        "rng_deterministic": "--rng-deterministic",
        "fp16": "--fp16",
        "sanity": "--sanity",
    },
}
ITEM_FLAGS = {"sample": dict(SAMPLE_ARG_OF), "score": {"context": "--context"}}
STOCK_ORDER = {
    "sample": (
        "device", "rng_seed", "rng_deterministic", "p", "t", "max_length", "num_samples", "fp16", "context", "sanity",
    ),
    "score": ("device", "rng_seed", "rng_deterministic", "fp16", "context", "sanity"),
}
# Score defaults follow likelihood.py L123-128.
JOB_DEFAULTS = {
    "sample": {"device": "cuda:0", "rng_deterministic": "true", "fp16": "true", "sanity": "true"},  # sample.py L113-121
    "score": {"device": "cuda:0", "rng_seed": "42", "rng_deterministic": "true", "fp16": "true", "sanity": "false"},
}
FIRST_CARD = ("cuda:0", "cuda")  # Upstream's default device.


def stock_bool(x) -> bool:
    """Parse a boolean the way upstream's scripts do."""
    return str(x).lower() == "true"


def stock_settings(cmd: str, a) -> dict:
    """Return the job-level flags with upstream's types and defaults."""
    given = {
        dest: (getattr(a, dest) if getattr(a, dest) is not None else JOB_DEFAULTS[cmd][dest]) for dest in JOB_FLAGS[cmd]
    }
    out = {
        "device": str(given["device"]),
        "fp16": stock_bool(given["fp16"]),
        "rng_deterministic": stock_bool(given["rng_deterministic"]),
        "sanity": stock_bool(given["sanity"]),
    }
    if "rng_seed" in given:
        out["rng_seed"] = int(given["rng_seed"])
    return out


def outside_defaults(settings: dict) -> list:
    """Return any non-default fp16, rng_deterministic or GPU settings."""
    out = []
    if not settings["fp16"]:
        out.append("fp16=false")
    if not settings["rng_deterministic"]:
        out.append("rng_deterministic=false")
    if settings["device"] not in FIRST_CARD and settings["device"].split(":")[0] != "cpu":
        out.append(f"device={settings['device']}")
    return out


USAGE = f"""usage: {PROG} <command> [--mode {'|'.join(MODES)}] [options]

commands:
  sample  generate sequences, with the options and defaults of sample.py
          [--model progen2-large] [--device cuda:0] [--rng-seed 42] [--rng-deterministic true] [--p 0.95] [--t 0.2]
          [--max-length 256] [--num-samples 1] [--fp16 true] [--context 1] [--sanity true]
  score   print a sequence's log-likelihood (ll_sum, ll_mean), with the options and defaults of likelihood.py
          [--model progen2-base] [--device cuda:0] [--rng-seed 42] [--rng-deterministic true] [--fp16 true]
          [--context SEQUENCE] [--sanity false]
  check   check the installation, weights and GPU without running the model
          [--model MODEL]

models:
  {' | '.join(MODEL_NAMES)}
  (progen2-bfd90 is accepted for progen2-BFD90)

modes (default: {DEFAULT_MODE}):
  exact   faster, with the same results as off
  off     the original code, which also runs if there is no GPU

many inputs at once (sample and score): --input FILE --out_dir DIR
  FILE    JSON lines or a JSON list, with one object per item. exact mode loads the model only once.
          Keys for sample: item_id, context, max_length, num_samples, t, p, rng_seed
          Keys for score: item_id, context
          Set these in the file, not on the command line. Missing keys take their defaults.
  DIR     each result is written to DIR/items/<item_id>/block.txt

exit codes:
  0  success
  1  failure (checking, loading the model, or an item)
  2  usage error
  3  cannot run (for example missing weights or modified ProGen2 files), or a scoring self-check failed
"""


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError(f"{self.prog}: {message}")


def check_mode(mode) -> str:
    """Return the validated mode, defaulting to DEFAULT_MODE."""
    mode = DEFAULT_MODE if mode is None or str(mode).strip() == "" else str(mode).strip().lower()
    if mode in NOT_SHIPPED_MODES:
        raise CliError(f"--mode {mode} is not available for ProGen2 (modes: {' | '.join(MODES)})")
    if mode not in MODES:
        raise CliError(f"unknown mode {mode!r} (choose from {', '.join(MODES)})")
    return mode


def variant_of(model, route: str) -> str:
    """Return the model variant for --model, or upstream's default model for the command."""
    try:
        return variant_of_model(model if model is not None else STOCK_DEFAULT_MODEL[route])
    except ValueError as e:
        raise CliError(f"argument {e}") from e


def activate(mode: str, variant, route, dry_run: bool = False, device=None, outside=None) -> dict:
    from . import stack

    try:
        rep = stack.activate(mode, variant, dry_run=dry_run, route=route, device=device, outside_defaults=outside)
    except Exception as e:  # noqa: BLE001
        raise CliError(
            report.refused_line(
                f"the kit could not start: {type(e).__name__}: {e}",
                mode,
                variant,
                route,
                escape="if a file is missing, download the kit again",
            ),
            EXIT_NOT_ACTIVE,
        ) from e
    rep.setdefault("mode", mode)
    return rep


def start(cmd: str, mode: str, variant: str, settings: dict, out_dir):
    """Activate `mode`, or `off` if there is no GPU to run on. Return the mode in use and its report."""
    from . import outputs, stack, stock_compat

    options = dict(device=settings["device"], outside=outside_defaults(settings))
    rep = activate(mode, variant, cmd, **options)
    if not (rep.get("refused") and rep.get("escape") == stack.CPU_ESCAPE):
        return mode, rep
    if out_dir and outputs.earlier_result(out_dir):  # The CPU's different results would displace them.
        raise CliError(f"not continuing on the CPU, because {out_dir} already has results", EXIT_NOT_ACTIVE)
    report.warn(
        "running the original code (mode off) on the CPU, which is much slower and gives other results than a GPU "
        f"({rep['refused']})"
    )
    os.environ[stock_compat.FELL_BACK] = "1"
    return "off", activate("off", variant, cmd, **options)


def _stock_parser(cmd: str) -> _Parser:
    p = _Parser(prog=f"{PROG} {cmd}", allow_abbrev=False, add_help=False)
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("--mode", default=None)
    p.add_argument("--model", default=None)
    for dest in STOCK_ORDER[cmd]:
        p.add_argument((JOB_FLAGS[cmd].get(dest) or ITEM_FLAGS[cmd].get(dest)), dest=dest, default=None)
    p.add_argument("--input", default=None)
    p.add_argument("--out_dir", default=None)
    return p


def given_argv(cmd: str, a, dests) -> list:
    """Return the flags in `dests` that the user set, in upstream's order."""
    out = []
    for dest in STOCK_ORDER[cmd]:
        if dest in dests and getattr(a, dest) is not None:
            out += [(JOB_FLAGS[cmd].get(dest) or ITEM_FLAGS[cmd][dest]), getattr(a, dest)]
    return out


def _prepare(cmd: str, argv: list):
    """Parse and validate arguments for `sample` or `score`.

    Returns (a, mode, variant, job_argv, items, settings). `items` is None without --input.
    """
    from . import outputs, stack

    a = _stock_parser(cmd).parse_args(argv)
    if a.help:
        print(USAGE, end="")
        raise CliError("", EXIT_OK)
    mode = check_mode(a.mode)
    variant = variant_of(a.model, cmd)
    given_items = given_argv(cmd, a, ITEM_FLAGS[cmd])
    items = None
    if a.input is not None:
        if given_items:
            raise CliError(
                f"{' '.join(given_items[0::2])} cannot be used with --input; set the values for "
                "each item in the input file"
            )
        if not a.out_dir:
            raise CliError("--input also needs --out_dir DIR for the results")
        if not os.path.isfile(a.input):
            raise CliError(f"--input {a.input}: no such file")
        try:
            items = outputs.load_items(a.input, cmd, stack.stock_dir())
        except ValueError as e:
            raise CliError(f"--input {a.input}: {e}") from e
    elif a.out_dir:
        raise CliError(f"{cmd} --out_dir also needs --input FILE; without --input, the result is printed to stdout")
    outputs.warn_of_dropped_characters({None: a.context or ""})
    if cmd == "score" and a.context is not None:
        outputs.warn_of_odd_scores({None: a.context})
    return a, mode, variant, given_argv(cmd, a, JOB_FLAGS[cmd]), items, stock_settings(cmd, a)


def single_item(cmd: str, a) -> dict:
    """Build one item from the command-line flags when --input isn't given."""
    from . import outputs, stack

    it = {dest: getattr(a, dest) for dest in ITEM_FLAGS[cmd] if getattr(a, dest) is not None}
    return outputs.load_items_from([it], cmd, stack.stock_dir())[0]


def run_stock(cmd: str, a, variant: str, job_argv: list, items) -> int:
    """Run upstream's script in a clean process, once per call or per item."""
    from . import outputs, stack, stock_cli, stock_compat

    mode = "off"
    pins = stack.pins()
    wd = stack.workdir(variant)
    up = stack.upstream_name(variant)
    report.register_exit_tally(mode, cmd)
    spec = stock_cli.env_absent_spec(pins)
    allowed = stock_cli.env_allowed(pins, stack.DATA_ENV)
    env = stock_cli.clean_env(dict(os.environ), spec, allowed)
    if items is None:
        r = stock_cli.run_passthrough(
            cmd, ["--model", up] + job_argv + given_argv(cmd, a, ITEM_FLAGS[cmd]), up, wd, env, spec, allowed=allowed
        )
        print(
            report.item_line(outputs.default_item_id(0), r["wall_s"])
            + ("" if r["rc"] == 0 else f" FAILED rc={r['rc']}"),
            file=sys.stderr,
            flush=True,
        )
        report.note_items(1, mode, cmd)
        return r["rc"]
    writer = outputs.Writer(a.out_dir, cmd, items)
    writer.may_replace = not os.environ.get(stock_compat.FELL_BACK)
    n_ok, rc_last, first = 0, 0, True
    for it in items:
        r = stock_cli.run_item(cmd, it, up, wd, env, spec, allowed=allowed, job_argv=job_argv)
        if first:
            first = False
            for line in (r["stderr"] or "").splitlines():
                if line.startswith(stock_cli.PREFIX):
                    print(line, file=sys.stderr, flush=True)
                elif "are newly initialized" in line:  # Relay transformers' warning about newly initialized weights.
                    report.warn(
                        "some weights are missing from the checkpoint, or misnamed, so they have untrained values "
                        "and the results may be meaningless"
                    )
            if r["load_s"] is not None:
                print(
                    report.ready_line(variant, r["load_s"]) + " (time to load parameters)", file=sys.stderr, flush=True
                )
        if r["rc"] == 0 and r["block"]:
            writer.write_item(it, r["block"])
            n_ok += 1
        else:
            writer.write_item(it, "")
            for line in (r["stderr"] or "").strip().splitlines()[-12:]:
                print(f"{report.PREFIX} item {it['item_id']} stderr: {line}", file=sys.stderr, flush=True)
        print(
            report.item_line(it["item_id"], r["wall_s"])
            + ("" if r["rc"] == 0 and r["block"] else f" FAILED rc={r['rc']}"),
            file=sys.stderr,
            flush=True,
        )
        rc_last = r["rc"]
    report.note_items(len(items), mode, cmd)
    return 0 if n_ok == len(items) else (rc_last or EXIT_FAIL)


def cmd_sample(argv: list) -> int:
    from . import generate, outputs, stack

    a, mode, variant, job_argv, items, settings = _prepare("sample", argv)
    mode, rep = start("sample", mode, variant, settings, a.out_dir)
    if rep.get("refused"):  # Even mode `off` rejects modified upstream files.
        return EXIT_NOT_ACTIVE
    if mode == "off":
        return run_stock("sample", a, variant, job_argv, items)
    if not rep.get("active"):
        return EXIT_NOT_ACTIVE
    report.register_exit_tally(mode, "sample")
    if items is None:
        units, emit = [single_item("sample", a)], (lambda it, block: (sys.stdout.write(block), sys.stdout.flush()))
    else:
        writer = outputs.Writer(a.out_dir, "sample", items)
        units, emit = items, writer.write_item
    try:
        summ = generate.run_items(units, variant, rep, emit, settings)
    except stack.ActivationError:
        return EXIT_NOT_ACTIVE
    except Exception as e:  # noqa: BLE001
        print(f"{report.PREFIX} sample FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        if type(e).__name__ == generate.OUT_OF_MEMORY:  # Exit without a traceback on the kit's OutOfMemory error.
            return EXIT_FAIL
        raise
    return summ["rc"]


def cmd_score(argv: list) -> int:
    from . import outputs, score

    a, mode, variant, job_argv, items, settings = _prepare("score", argv)
    mode, rep = start("score", mode, variant, settings, a.out_dir)
    if rep.get("refused"):
        return EXIT_NOT_ACTIVE
    if mode == "off":
        return run_stock("score", a, variant, job_argv, items)
    if not rep.get("active"):
        return EXIT_NOT_ACTIVE
    report.register_exit_tally(mode, "score")
    if items is None:
        units, emit = [single_item("score", a)], (lambda it, block: (sys.stdout.write(block), sys.stdout.flush()))
    else:
        writer = outputs.Writer(a.out_dir, "score", items)
        units, emit = items, writer.write_item
    try:
        summ = score.run_items(
            units,
            variant,
            rep,
            emit,
            seed=settings["rng_seed"],
            fp16=settings["fp16"],
            device=settings["device"],
            rng_deterministic=settings["rng_deterministic"],
            sanity=settings["sanity"],
        )
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != KIT_REFUSED:  # KitRefused is reported by main().
            print(f"{report.PREFIX} score FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise
    rc = summ["rc"]
    if summ.get("partial"):  # Keep the outputs, but exit with 3 if the kit's self-check failed.
        print(
            report.partial_line(
                summ["partial"], "the results were kept, but may differ from the original's", mode, variant, "score"
            ),
            file=sys.stderr,
            flush=True,
        )
        rc = EXIT_NOT_ACTIVE
    return rc


def cmd_check(argv: list) -> int:
    """Run check_pins.py, then activate the mode as a dry run."""
    from . import stack

    p = _Parser(prog=f"{PROG} check", allow_abbrev=False)
    p.add_argument("--mode", default=None)
    p.add_argument("--model", default=None)
    a = p.parse_args(argv)
    mode = check_mode(a.mode)
    variant = variant_of(a.model, "sample") if a.model is not None else None
    rc_pins, pins_out = 0, ""
    script = os.path.join(stack.tree_home(), "stock", "check_pins.py")
    if os.path.isfile(script):
        import subprocess

        cmd = [stack.python(), "-I", script] + stack.check_pins_argv(variant)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=stack.PROCESS_TIMEOUT_S)
        rc_pins, pins_out = r.returncode, (r.stdout + r.stderr)
        for line in pins_out.splitlines():
            print(f"{report.PREFIX} pins: {line}", file=sys.stderr, flush=True)
        report.status(f"{report.PREFIX} check_pins rc={rc_pins} ({' '.join(cmd[2:])})")
        if rc_pins:
            print(
                f"{report.PREFIX} ERROR: the check of the original files or weights failed", file=sys.stderr, flush=True
            )
    else:
        print(
            f"{report.PREFIX} pins: stock/check_pins.py is missing from {stack.tree_home()}",
            file=sys.stderr,
            flush=True,
        )
        rc_pins = EXIT_FAIL
    rep = activate(mode, variant, None, dry_run=True)
    if rc_pins != 0:
        return EXIT_FAIL
    return EXIT_OK if not rep.get("would_refuse") else EXIT_NOT_ACTIVE


COMMANDS = {"sample": cmd_sample, "score": cmd_score, "check": cmd_check}


def main(argv=None) -> int:
    from .stack import ActivationError

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    fn = COMMANDS.get(argv[0])
    if fn is None:
        print(f"{report.PREFIX} unknown command {argv[0]!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    try:
        return fn(argv[1:])
    except CliError as e:
        msg = str(e)
        if msg:
            print(
                msg if msg.startswith(report.PREFIX) else f"{report.PREFIX} ERROR: {msg}", file=sys.stderr, flush=True
            )
        return e.code
    except ActivationError:  # The reason has already been printed.
        return EXIT_NOT_ACTIVE
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != KIT_REFUSED:  # Exit with code 3 on KitRefused, and re-raise other errors.
            raise
        print(report.refused_line(f"the optimized code stopped: {e}"), file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
