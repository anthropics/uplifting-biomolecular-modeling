#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Compare a model of the human vault, with 39 chains per half, with PDB entry 11JB."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vault_shell.hand import REFERENCE  # noqa: E402
from vault_shell.shell import both_halves  # noqa: E402
from vault_shell.structure import read_chains, rmsd, superposed  # noqa: E402

N = 39


def score(path):
    """Return C-alpha RMSDs to the reference for the whole shell, one half and one chain."""
    chains = {name: atoms.ca() for name, atoms in read_chains(path).items()}
    if list(chains) != [f"{half}{k + 1}" for half in "AB" for k in range(N)]:
        raise ValueError(f"{path} is not a model of {N} chains per half from build.py")
    _, i, j = np.intersect1d(chains["A1"].number, REFERENCE.number, return_indices=True)
    if not len(i) or np.mean(chains["A1"].residue[i] == REFERENCE.residue[j]) < 0.9:
        raise ValueError(f"{path} must be the human vault protein, with residues numbered as in its full sequence")
    model, entry = np.array([atoms.xyz[i] for atoms in chains.values()]), both_halves(REFERENCE.xyz[j], N)

    def fit(order):
        return rmsd(superposed(model[order], entry[: len(order)]), entry[: len(order)])

    half = np.arange(N)
    return dict(
        residues=len(i), shell=min(fit(np.r_[half, N + np.roll(half, k)]) for k in half), half=fit(half), chain=fit([0])
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shell", type=Path)
    try:
        scores = score(ap.parse_args().shell)
    except (OSError, RuntimeError, ValueError, IndexError) as e:
        ap.error(str(e))
    print(
        (
            "C-alpha RMSD over {residues} residues per chain: whole shell {shell:.1f} A, one half {half:.1f} "
            "A, one chain {chain:.1f} A"
        ).format(**scores)
    )
