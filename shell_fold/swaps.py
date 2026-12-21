# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check for ends and loops that are swapped between copies of a chain.

A swap barely changes a shell's score, so compare the pLDDT at the hinge, where the stretch joins its chain.
"""

import copy

import numpy as np
from scipy.ndimage import label, morphological_gradient

from . import judge, sampler


def gain(other, shell, hinge):
    return (other.plddt - shell.plddt)[hinge].mean() - np.median(other.plddt - shell.plddt)


def found(other, shell):
    """Yield (gain, residues, hinge, op) for each stretch of `other` that lies where another copy's does in `shell`."""
    unit = shell.unit
    for own in np.split(np.arange(len(unit.ca)), unit.first[1:-1]):
        y, copies, w = other.x[unit.ca[own]], unit.copies(shell.x[unit.ca[own]]), shell.plddt[own] ** 4
        for _ in range(4):
            d = np.linalg.norm(sampler.moved(y, *sampler.superpose(y, copies[0], w)) - copies, axis=-1)
            w = 1 / (1 + d[0] ** 2 / 9) ** 2
        parts, count = label(d[0] > 4)
        for part in parts == np.c_[1 : count + 1]:
            fits = (part & (other.plddt[own] > 0.7) & (d[0] > 8) & (d < 5)).sum(1)
            if fits.max() >= 6 and len(hinge := own[morphological_gradient(1 * part, 7) > 0]):
                yield gain(other, shell, hinge), own[part], hinge, fits.argmax()


def doubtful(run, shell):
    """Return the swaps that a similar search result supports about as well as `shell`, and record them for a note."""
    unit, kept = shell.unit, []
    similar = [other for other in run.state.shells if run.group in "TOI" and judge.alike(other, shell) > 0.05]
    for lead, res, *rest in sorted((f for other in similar for f in found(other, shell)), key=lambda f: -f[0]):
        if lead > -0.03 and not any(np.isin(res, swap[1]).any() for swap in kept):
            kept.append((lead, res, *rest))
            e = unit.entities[k := unit.chain[res[0]]]
            run.swapped += ((*res[[0, -1]] - unit.first[k] + run.chains[e].start + 1, e + 1),)
    return kept


def rejoined(run, shell):
    """Refine each doubtful stretch both ways. Return a new shell if this and the search together favor a swap."""
    unit, x, trial, best = shell.unit, shell.x, copy.copy(run), None
    # Use a separate random stream so that a rejected swap leaves the result unchanged.
    trial.rng = np.random.Generator(run.rng.bit_generator.jumped())
    for lead, res, hinge, op in doubtful(run, shell):
        y = np.where(np.c_[np.isin(unit.residue, res)], unit.copies(x)[op], x)
        old, new = (trial.refine(run.engines[shell.engine], unit, start) for start in (x, y))
        if lead + gain(new, old, hinge) > 0 and new.score > shell.score - 0.15 and judge.alike(new, shell) > 0.05:
            x, best, new.engine = y, new, shell.engine
    return best
