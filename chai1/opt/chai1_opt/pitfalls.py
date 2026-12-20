# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warnings for folds that succeed but drop part of the input, and checks before saving."""

import atexit
import functools
import logging
import sys

from . import letters
from .report import PREFIX

_SAID = {}


def warn(text: str) -> None:
    if text not in _SAID:
        sys.stderr.write(f"{PREFIX} WARNING: {_SAID.setdefault(text, text)}.\n")


def _remind() -> None:
    if _SAID:
        sys.stderr.write(
            f"{PREFIX} WARNING: check the warnings about your inputs above, such as: {next(iter(_SAID))}.\n"
        )


def _write_new(path, write, kw: dict):
    open(path, "x").close()
    try:
        return write(**kw)
    except BaseException:
        path.unlink(missing_ok=True)  # Don't leave an empty file.
        raise


def checked_plot(plot):
    """Wrap chai-lab's plot_msa so that it doesn't overwrite another run's file."""
    return lambda **kw: _write_new(kw["out_fname"], plot, kw)


def checked_save(save):
    """Wrap chai-lab's save_to_cif so that it neither writes NaN nor overwrites another run's file."""

    def run(**kw):
        if not (kw["coords"].sum(-1) + kw["bfactors"])[kw["output_batch"]["atom_exists_mask"]].isfinite().all():
            raise FloatingPointError(
                "the prediction contains NaN or infinite values, so it is not saved. Check the weights, and that "
                "each restraint has a maximum distance."
            )
        _write_new(kw["write_path"], save, kw)

    return run


def watch(chai1) -> None:
    """Warn about dropped chains and restraints.

    Fold each input right after building its features, or restraint warnings may name the wrong input.
    """
    build, name = chai1.make_all_atom_feature_context, None
    atexit.register(_remind)

    @functools.wraps(build)
    def checked(fasta_file, **settings):
        nonlocal name
        name, context = fasta_file.stem, build(fasta_file=fasta_file, **settings)
        kept = [chain.entity_data.entity_name for chain in getattr(context, "chains", ())]
        if kept and (
            lost := [record.entity_name for record in chai1.read_inputs(fasta_file) if record.entity_name not in kept]
        ):
            warn(
                f"{name} is predicted without {', '.join(lost)}, which Chai-1 cannot parse. Check the SMILES "
                "strings or residue codes"
            )
        letters.warn(context)
        return context

    def logged(kind, record):
        if record.levelno >= logging.ERROR:
            warn(
                f"{name} is predicted without any of its {kind} restraints, because one of them does not "
                "match the FASTA file. Use standard amino acid letters, residue numbers starting from 1, "
                "and chains A, B and so on"
            )
        return True

    chai1.make_all_atom_feature_context = checked
    for kind, module in ("contact", "token_dist_restraint"), ("pocket", "token_pair_pocket_restraint"):
        logging.getLogger(f"chai_lab.data.features.generators.{module}").addFilter(functools.partial(logged, kind))
