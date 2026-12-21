#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Relax a shell from build.py with Amber ff14SB and OBC2 implicit solvent. Its symmetry stays exact. Requires OpenMM.

Exit code: 0 = done; 1 = the run failed; 2 = bad arguments.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from vault_shell.relax_geometry import read_grids  # noqa: E402
from vault_shell.structure import read_chains, rmsd, turn, write_shell  # noqa: E402


def symmetry(n):
    """Return the rotations mapping one chain onto the n chains of each half."""
    same_half = [turn(2 * np.pi * k / n) for k in range(n)]
    axis = turn(np.pi / (2 * n))[:, 0]
    return same_half, [image @ (2 * np.outer(axis, axis) - np.eye(3)) for image in same_half]


def read_shell(path):
    """Return the first chain and the rotations mapping it onto each chain."""
    chains = [atoms.select(atoms.name != "OXT") for atoms in read_chains(path).values()]
    if len(chains) < 10 or len(chains) % 2 or any(atoms.xyz.shape != chains[0].xyz.shape for atoms in chains):
        raise ValueError(f"{path} is not a shell. Expected two halves, each with at least five identical chains.")
    first, candidates = chains[0], np.concatenate(symmetry(len(chains) // 2))
    images = [
        candidates[np.linalg.norm(candidates @ first.xyz.mean(0) - atoms.xyz.mean(0), axis=1).argmin()]
        for atoms in chains
    ]
    if any(rmsd(first.xyz @ image.T, atoms.xyz) > 0.05 for image, atoms in zip(images, chains)):
        raise ValueError(f"{path} lacks the symmetry or the orientation of a shell from build.py")
    if "CB" not in first.name:
        raise ValueError(f"{path} has no side chains")
    return first, images


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shell", type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output file (.cif.gz; must not exist yet)")
    ap.add_argument(
        "--top8000",
        type=Path,
        default=HERE / "reference_data",
        help="directory with the Top8000 Ramachandran data (default: reference_data)",
    )
    ap.add_argument(
        "--platform", default="CUDA", choices=["CUDA", "OpenCL", "CPU"], help="OpenMM platform (default: CUDA)"
    )
    ap.add_argument("--seed", type=int, default=0, help="random seed for placing hydrogens (default: 0)")
    args = ap.parse_args(argv)
    if (
        args.out.exists()
        or not args.out.name.endswith(".cif.gz")
        or not args.out.parent.is_dir()
        or not os.access(args.out.parent, os.W_OK)
    ):
        ap.error("--out must be a new .cif.gz file in an existing, writable directory")
    try:
        (atoms, images), grids = read_shell(args.shell), read_grids(args.top8000)
    except (IndexError, OSError, RuntimeError, ValueError) as e:
        ap.error(str(e))
    try:
        import openmm
    except ImportError as e:
        ap.error(f"Could not import OpenMM ({e}). Install it with: pip install 'openmm[cuda12]==8.6.0'")
    platforms = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if args.platform not in platforms:
        ap.error(f"The OpenMM platform {args.platform} is not available (found: {', '.join(platforms)}).")

    from vault_shell.relax_openmm import relax

    try:
        xyz = relax(
            atoms, *symmetry(len(images) // 2), grids, openmm.Platform.getPlatformByName(args.platform), args.seed
        )
    except openmm.OpenMMException as e:
        print(
            "The relaxation blew up. Try another --seed." if "NaN" in str(e) else f"OpenMM failed: {e}", file=sys.stderr
        )
        return 1
    write_shell(
        args.out,
        atoms,
        np.array([xyz @ image.T for image in images]),
        "Built by vault_fold from predicted pairs of chains, then relaxed.",
    )
    print(f"Wrote {args.out}. C-alpha RMSD to the input: {rmsd(xyz[atoms.name == 'CA'], atoms.ca().xyz):.2f} A")
    return 0


if __name__ == "__main__":
    sys.exit(main())
