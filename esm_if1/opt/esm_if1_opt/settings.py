"""Arguments for the `design` command, as in upstream sample_sequences.py, plus the kit's flags."""

from __future__ import annotations

import argparse
from typing import Dict

from . import batched, modes


class SettingsError(ValueError):
    """Raised for invalid `design` settings."""


def parser(prog: str = "esm_if1-opt design") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog, description="Sample protein sequences for one or more structures with ESM-IF1."
    )
    p.add_argument(
        "--mode",
        default=None,
        metavar="MODE",
        help=(
            f"'fast' samples sequences in batches, and 'off' runs the original script (default: ${modes.ENV_MODE} if "
            f"set, otherwise {modes.DEFAULT_MODE})"
        ),
    )
    p.add_argument(
        "--det",
        nargs="?",
        type=int,
        const=1,
        default=0,
        choices=(0, 1),
        metavar="0|1",
        help=(
            f"1 sets the default seed to {batched.DEFAULT_SEED}, which makes --mode fast reproducible, and has no "
            "other effect (default: 0)"
        ),
    )
    p.add_argument(
        "--upstream-fix",
        dest="upstream_fix",
        default=None,
        metavar="ID[,ID...]",
        help=(
            "apply optional fixes for known issues in the original code; see the upstream_issues directory "
            "for the IDs (default: none)"
        ),
    )
    batched.driver_arguments(p)
    return p


def check_values(ns: argparse.Namespace) -> Dict[str, object]:
    """Validate arguments and return `{det, seed, batch}`."""
    if int(ns.batch) < 1:
        raise SettingsError(f"--batch_size must be >= 1 (got {ns.batch})")
    if int(ns.num_samples) < 1:
        raise SettingsError(f"--num-samples must be >= 1 (got {ns.num_samples})")
    if ns.multichain_backbone and ns.chain is None:
        raise SettingsError("--multichain-backbone requires --chain to select the chain to design")
    return {"det": bool(ns.det), "seed": int(ns.seed), "batch": int(ns.batch)}


def script_argv(ns: argparse.Namespace, pdbfile: str, outpath: str) -> list:
    """Build upstream sample_sequences.py's argv for one structure in `off` mode.

    The script takes no --seed or --batch_size.
    """
    argv = [pdbfile]
    if ns.chain is not None:
        argv += ["--chain", ns.chain]
    argv += [
        "--temperature",
        str(float(ns.temperature)),
        "--num-samples",
        str(int(ns.num_samples)),
        "--outpath",
        outpath,
    ]
    if ns.multichain_backbone:
        argv += ["--multichain-backbone"]
    if ns.nogpu:
        argv += ["--nogpu"]
    return argv


def driver_argv(ns: argparse.Namespace, files_arg: str, out_dir: str = None, outpath: str = None) -> list:
    """Build the argv for the child process in `fast` mode."""
    argv = ["--input", files_arg] + (["--outpath", outpath] if outpath else ["--out", out_dir])
    argv += [
        "--temperature", str(float(ns.temperature)), "--num-samples", str(int(ns.num_samples)),
        "--seed", str(int(ns.seed)), "--batch_size", str(int(ns.batch)),
    ]
    if ns.chain is not None:
        argv += ["--chain", ns.chain]
    if ns.multichain_backbone:
        argv += ["--multichain-backbone"]
    if ns.nogpu:
        argv += ["--nogpu"]
    return argv
