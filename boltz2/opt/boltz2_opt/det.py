"""Upstream CLI options that `--det` adds for deterministic runs.

Callers must also pass a fixed `--seed` and run one YAML per process.
"""

from __future__ import annotations

from typing import List, Optional

LEVELS = (0, 1)


def stock_args(level: Optional[int], present: List[str]) -> List[str]:
    """Return the `--det` options missing from `present`."""
    if not level:
        return []
    if int(level) not in LEVELS:
        raise ValueError(f"invalid --det level {level}, expected one of {LEVELS}")
    out: List[str] = []
    if "--num_workers" not in present:
        out += ["--num_workers", "1"]
    if "--no_kernels" not in present:
        out += ["--no_kernels"]
    return out


def describe(level: Optional[int]) -> dict:
    return {
        "level": int(level or 0),
        "switches": ["--num_workers 1", "--no_kernels", "one YAML per process", "--seed <S>"] if level else [],
    }
