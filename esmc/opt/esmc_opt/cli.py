"""Check whether the ESM C optimizations can run on this machine.

To speed up your own ESM C code, run it with ESMC_OPT=exact, or call
esmc_opt.enable("exact") before loading the model.

Exit codes: 0 the mode can run, 2 invalid arguments, 3 the mode cannot run.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Optional

from . import modes

EXIT_OK, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 2, 3


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="esmc-opt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check the dependencies and the GPU without loading a model")
    c.add_argument("--variant", required=True, help="|".join(modes.VARIANTS))
    c.add_argument(
        "--mode",
        default=None,
        help=f"{'|'.join(modes.MODES)} (default: ESMC_OPT, or {modes.DEFAULT_MODE} if that is unset)",
    )
    return ap


def _mode_of(a) -> str:
    return (a.mode or os.environ.get("ESMC_OPT") or modes.DEFAULT_MODE).strip().lower()


def cmd_check(a) -> int:
    from . import stack

    mode = _mode_of(a)
    rep = stack.activate(mode, a.variant, None, strict=False, trigger="cli:check", dry_run=True)
    if mode in modes.STOCK_MODES:
        return EXIT_OK
    return EXIT_OK if not rep.get("reason") else EXIT_NOT_ACTIVE


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return {"check": cmd_check}[a.cmd](a)
