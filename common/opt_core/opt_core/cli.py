"""Shared command-line skeleton for kits."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from . import report
from .modes import ModeError, ModeTable, mode_argument


class CliError(Exception):
    """Usage error raised while running a subcommand."""


@dataclass(frozen=True)
class Verb:
    name: str
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]


def add_mode_arguments(
    p: argparse.ArgumentParser,
    table: ModeTable,
    *,
    env: str,
    variant_env: Optional[str] = None,
    variants: Sequence[str] = (),
    det_levels: Sequence[int] = (),
    environ=None,
) -> None:
    """Add the shared mode arguments to a subcommand parser."""
    environ = os.environ if environ is None else environ

    def mode_type(value):
        try:
            return table.check(value)
        except ModeError as e:
            raise argparse.ArgumentTypeError(str(e))

    p.add_argument(
        "--mode",
        type=mode_type,
        default=None,
        metavar="|".join(table.modes),
        help=f"Mode to run: one of {', '.join(table.modes)}. Default: ${env} if set, otherwise {table.default}.",
    )
    if variants:
        p.add_argument(
            "--variant",
            choices=list(variants),
            default=(environ.get(variant_env) or None) if variant_env else None,
            help=f"Variant to run: one of {', '.join(variants)}."
            + (f" Default: ${variant_env}." if variant_env else ""),
        )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Continue the run after a partial activation instead of stopping. The activation is recorded, and the "
            "run returns its own exit code."
        ),
    )
    if det_levels:
        p.add_argument(
            "--det",
            type=int,
            choices=list(det_levels),
            default=0,
            help="Determinism level (0 = default numerics). Default: 0.",
        )
    p.set_defaults(_mode_table=table, _mode_env=env)


def resolve_mode(args: argparse.Namespace, environ=None) -> str:
    """Return the mode from `--mode`, the environment, or the table default."""
    environ = os.environ if environ is None else environ
    table: ModeTable = args._mode_table
    return mode_argument(getattr(args, "mode", None), environ.get(args._mode_env), table)


def build_parser(prog: str, description: str, verbs: Sequence[Verb]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=description)
    sub = p.add_subparsers(dest="verb", metavar="|".join(v.name for v in verbs))
    sub.required = True
    for v in verbs:
        sp = sub.add_parser(v.name, help=v.help, description=v.help)
        v.add_arguments(sp)
        sp.set_defaults(_run=v.run)
    return p


def main(
    argv: Optional[Sequence[str]],
    *,
    prog: str,
    description: str,
    verbs: Sequence[Verb],
    tag: str,
    usage_errors: Sequence[type] = (),
    on_usage_error: Optional[Callable[[argparse.Namespace, BaseException], int]] = None,
    stream=None,
) -> int:
    """Parse arguments and run the chosen subcommand, returning its exit code."""
    stream = stream or sys.stderr
    parser = build_parser(prog, description, verbs)
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        return int(args._run(args))
    except (CliError, *tuple(usage_errors)) as e:
        if on_usage_error is not None:
            return int(on_usage_error(args, e))
        print(f"usage: {prog} {args.verb} ...", file=stream)
        print(f"{report.prefix(tag)} {args.verb}: {e}", file=stream, flush=True)
        return report.EXIT_USAGE


def input_paths(args=None, *, json_path=None, input_dir=None, pattern: str = "*.json") -> list:
    """Return the `json_path` files plus sorted `pattern` matches under `input_dir`."""
    if args is not None:
        json_path = getattr(args, "json_path", None) if json_path is None else json_path
        input_dir = getattr(args, "input_dir", None) if input_dir is None else input_dir
    paths = list(json_path or [])
    if input_dir:
        paths += sorted(glob.glob(os.path.join(glob.escape(input_dir), pattern)))
    return paths


def item_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def read_report(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def step_reason(step) -> str:
    """Return the failure reason from a `run_step` result."""
    return step.get("error") or f"step rc={step.get('rc')}"
