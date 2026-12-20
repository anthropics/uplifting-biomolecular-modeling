"""Run stock_design.py unmodified or with a mode's optimizations installed.

The environment is checked before jax or colabdesign is imported.

    python -s -m colabdesign_opt.kit_launch --pins <stock/PINS.json> --mode fast -- <args>
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time

from ._core_gate import gate as _core_gate

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_design.py")
T_START = time.perf_counter()
PINS_PATH = None  # Set before the script runs, because stock_design.py reads it to find the kit directory.
from .names import KIT_ROUTE_MODES

ARMS = ("stock", "kit")


def parse_args(arm: str, argv=None):
    ap = argparse.ArgumentParser(
        prog=f"python -s -m colabdesign_opt.{arm}_launch",
        description="Start one design process. Normally called by `colabdesign-opt design`.",
    )
    ap.add_argument("--pins", required=True, help="stock/PINS.json")
    if arm == "kit":
        ap.add_argument(
            "--mode",
            required=True,
            metavar="|".join(KIT_ROUTE_MODES),
            help="mode to run; add -no-<optimization> to turn an optimization off",
        )
    ap.add_argument("script_args", nargs=argparse.REMAINDER, help="stock_design.py's own arguments (after --)")
    return ap.parse_args(argv)


def main(arm: str, argv=None) -> int:
    _core_gate(__file__, tag="colabdesign-opt")
    from . import envproof  # Import nothing else from this package or opt_core before the environment check below.

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    a = parse_args(arm, argv)
    prefix = f"[colabdesign-opt {arm}]"
    with open(a.pins, "r", encoding="utf-8") as fh:
        pins = json.load(fh)
    global PINS_PATH
    PINS_PATH = os.path.abspath(a.pins)
    proof = envproof.prove(pins, arm, os.path.dirname(os.path.dirname(PINS_PATH)))
    print(envproof.line(prefix, proof), file=sys.stderr, flush=True)
    if not proof["clean"]:
        print(
            f"{prefix} REFUSED: conflicting environment variables or modules were found. Remove the ones "
            "named on the line above.",
            file=sys.stderr,
            flush=True,
        )
        return 3
    if arm == "kit":
        from . import levers

        try:
            info = levers.install(a.mode)
        except levers.LeverError as e:
            print(f"{prefix} REFUSED: {e}", file=sys.stderr, flush=True)
            return 3
        skipped = info.get("skipped") or {}  # Skipped optimizations are not an error.
        missing = [l for l in info["levers"] if l not in info["levers_installed"] and l not in skipped]
        if missing:
            print(
                f"{prefix} REFUSED: mode {a.mode}: internal error: optimization(s) {','.join(missing)} were neither "
                "installed nor skipped "
                f"(installed={','.join(info['levers_installed']) or 'none'} skipped={','.join(skipped) or 'none'})",
                file=sys.stderr,
                flush=True,
            )
            return 3
    args = a.script_args[1:] if a.script_args[:1] == ["--"] else list(a.script_args)
    sys.argv = [SCRIPT] + args
    rc = 0
    try:
        runpy.run_path(SCRIPT, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return rc
