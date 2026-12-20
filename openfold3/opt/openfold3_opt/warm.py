"""Build the example inputs for the `warm` command."""

from __future__ import annotations

import os
import subprocess
import sys

from . import modes

PUBLIC_INPUTS = os.path.join("tests", "public_inputs.py")
DEFAULT_TILING = "1to1"


TILINGS = tuple(f"{n}to{n}" for n in range(1, 7))  # The upper bound 6 must match MAX_TILING in public_inputs.py.


def tilings_of(spec: str) -> list:
    out = [t.strip() for t in str(spec or DEFAULT_TILING).split(",") if t.strip()] or [DEFAULT_TILING]
    bad = [t for t in out if t not in TILINGS]
    if bad:
        raise ValueError(
            f"--tiling: unknown tiling {','.join(bad)} (one of {'|'.join(TILINGS)}, or a comma-separated list of them)"
        )
    if len(set(out)) != len(out):
        raise ValueError(f"--tiling: duplicate tiling in {spec!r}")
    return out


def tiling_tokens(tiling: str) -> int:
    return int(tiling[0]) * 199


def public_query(home: str, out_dir: str, tiling: str = DEFAULT_TILING) -> str:
    """Build an example query for each size in `tiling` and return the JSON file's path."""
    tiling = ",".join(tilings_of(tiling))
    script = os.path.join(home, modes.KITS["fast_inference"], PUBLIC_INPUTS)
    os.makedirs(out_dir, exist_ok=True)
    r = subprocess.run([sys.executable, script, tiling, out_dir], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"public_inputs.py failed: {r.stderr.strip()[:400]}")
    q = os.path.join(out_dir, "q.json")
    if not os.path.isfile(q):
        raise RuntimeError(f"public_inputs.py did not write {q}")
    return q
