"""Locate and count the prediction files that AlphaFold 3 writes."""

from __future__ import annotations

import fnmatch
import os
import re
from typing import List, Optional

PATTERNS = ("*_model.cif", "*_confidences.json")


def output_files(out_dir: str) -> List[str]:
    found = []
    for d, _, fs in os.walk(out_dir):
        if not re.fullmatch(r"seed-\d+_sample-\d+", os.path.basename(d)):
            continue
        for f in fs:
            if any(fnmatch.fnmatch(f.removesuffix(".zst"), p) for p in PATTERNS):
                found.append(os.path.relpath(os.path.join(d, f), out_dir))
    return sorted(found)


def prediction_files(out_dir: str) -> dict:
    """Map each per-sample model.cif in out_dir to its modification time.

    Take this snapshot before running AlphaFold 3, because out_dir may already hold an earlier
    run's models.
    """
    return {
        rel: os.stat(os.path.join(out_dir, rel)).st_mtime_ns
        for rel in output_files(out_dir)
        if rel.endswith(("_model.cif", "_model.cif.zst"))
    }


def count_predictions(out_dir: str, before: Optional[dict] = None) -> int:
    """Count per-sample model.cif files, or only those written since the `before` snapshot."""
    now = prediction_files(out_dir)
    if before is None:
        return len(now)
    return sum(1 for rel, mt in now.items() if rel not in before or mt > before[rel])


def num_seeds(argv: List[str]):
    from .settings import flag_int

    return flag_int(argv, "--num_seeds")


def expected_predictions(argv: List[str], n_seeds: int) -> int:
    """Return the expected model count: seeds times diffusion samples."""
    from .settings import default_in, flag_int

    v = flag_int(argv, "--num_diffusion_samples")
    if v is None:
        v = int(default_in(argv, "num_diffusion_samples"))
    return n_seeds * v
