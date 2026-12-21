# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Trim tags, loose termini and fused domains from proteins before folding."""

import functools
import re
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import crops, notes, search, stretches
from .engines import SIZES

DOMAIN = 40
# The two ends of common fusion tags: fluorescent proteins, MBP, GST, SUMO, thioredoxin, HaloTag and SNAP-tag.
TAGS = (
    "KGE[EA].{215,230}MDELY|ELFTG.{212,214}TAAG|GKLVIWI.{352}AQ|SPILGYW.{205}DHPP|(SDSEV.{16})?HINLKV.{64}REQ|"
    "DKIIHLT.{94}LDAN|GTGFPFD.{274}IARWL|CEMKRTT.{162}HRLG"
)


def found(engines, seed, tell=lambda gone: None, group=None, probes=24):
    """Return each protein's (start, end) range to keep."""
    chains, rng = engines[0].chains, np.random.default_rng([seed, 1])
    unit = crops.Unit(chains, range(len(chains)), np.eye(3)[None])
    L, ends = len(unit.ca), (whole := [(0, len(c.sequence)) for c in chains])
    least = max(100, max(whole)[1] / 2)  # Don't trim small proteins, whose binding sites may need the full assembly.
    tokens, surest = (
        next((n for n in SIZES if 2560 >= n >= max(search.BALL, 1.5 * L + 200)), 0),
        np.zeros((2, L, L), np.float32),
    )
    one_way = np.zeros((L, L), np.float32)
    if tokens:
        notes.show("Checking for chain ends to trim...")
    for k in range(probes if tokens else 0):
        crop = stretches.cut(unit, tokens, 1, rng)
        (view := engines[k // 4 % len(engines)].view(crop.pieces, int(rng.integers(2**31)))).recycle(3)
        near, res, piece = search.near(view, 8)[:L, : len(crop.res)], crop.res[L:], crop.piece[L:]
        np.fmax.at(surest, (np.int8(crop.piece[:L, None] != crop.piece), np.c_[:L], crop.res), near)
        np.fmax.at(one_way, np.ix_(res, res), abs(near[res, L:] - near[res, L:].T) * (piece[:, None] == piece))
        own, other = surest[0], (np.maximum(surest[1], surest[1].T) * (surest[0] < 0.1)).max(1)
        if (
            ends := [
                kept(c.sequence, own[a:b, a:b], other[a:b]) if b - a >= least else (0, len(c.sequence))
                for c, a, b in zip(chains, unit.first, unit.first[1:])
            ]
        ) == whole:
            break
    # Trim only if at least 90 residues remain and some are predicted to contact another chain.
    ends = [
        (a, b) if (a, b) == full or b - a >= 90 and sum(other[at + a : at + b] > 0.5) >= 3 else full
        for (a, b), full, at in zip(ends, whole, unit.first)
    ]
    # For cage or unknown symmetry, trim domains other than fusion tags only if the rest seems to form more than dimers.
    gone, stays = (
        domains(unit, surest[0], ends),
        np.concatenate([at + np.arange(*end) for end, at in zip(ends, unit.first)]),
    )
    tags = [
        (e, a, b) for e, a, b in gone if fused(engines[0].whole[e]["msa"], own[unit.first[e] :, unit.first[e] :], a, b)
    ]
    # Models can miss every contact of a ring's outer domain.
    native, ring = [end for end in gone if end not in tags], group and group[0] in "CD"
    if native and (
        ring or group in ("T", "O", "I", None) and sum((one_way * (own < 0.1))[np.ix_(stays, stays)].max(1) > 0.6) < 4
    ):
        gone, ends = (
            tags,
            [
                (a if (e, 0, a) in tags else 0, b if (e, b, n) in tags else n)
                for e, ((a, b), (_, n)) in enumerate(zip(ends, whole))
            ],
        )
    before, bare = outside(ends, np.diff(unit.first)), [untagged(c.sequence, *end) for c, end in zip(chains, ends)]
    # A tag can hold an assembly together, so trim it only if its protein is predicted to bind without it.
    rest = np.concatenate([at + np.arange(*end) for end, at in zip(bare, unit.first)])
    binds = (np.maximum(surest[1], surest[1].T) * (surest[0] < 0.1))[:, rest].max(1) > 0.5
    ends = [(a, b) if sum(binds[at + a : at + b]) >= 3 else end for (a, b), end, at in zip(bare, ends, unit.first)]
    for e, a, b in native if ring else ():
        if (b := min(b, ends[e][1])) - (a := max(a, ends[e][0])) >= DOMAIN:
            notes.say(
                f"Residues {a + 1} to {b} of protein {e + 1} appear to make no contacts, but were kept because "
                "they may include a domain of the ring. If they are a fusion tag, remove them from the sequence "
                "and make a new alignment."
            )
    tell([end for end in outside(ends, np.diff(unit.first)) if end in gone or end not in before])
    return ends


def untagged(sequence, a, b):
    """Return the range a:b without any common tags at the protein's ends."""
    edges = [0, *(at for tag in re.finditer(TAGS, sequence) for at in tag.span()), len(sequence)]
    # Even a short peptide beyond a tag may bind, unless it is just a His, Strep or FLAG tag and linker.
    rest = [
        (start if start - a >= DOMAIN else a, end if b - end >= DOMAIN else b)
        for start, end in zip(edges[::2], edges[1::2])
        if end - start >= (DOMAIN if re.search("HHHHH|WSHPQFEK|DYKDD", sequence[start:end]) else 12)
    ]
    return rest[0] if len(rest) == 1 and rest[0][1] - rest[0][0] >= 90 else (a, b)


def fused(rows, own, a, b):
    """Return whether residues a:b look like a fused tag in the MSA."""
    same = rows == rows[0]
    tag, rest = (
        part.sum(1) >= 20 for part in (same[:, a:b][:, folded(own[a:b, a:b])], np.delete(same, slice(a, b), 1))
    )
    return tag.sum() >= 100 and (tag & rest).sum() < 10


def folded(own):
    far = np.triu(own, 12)
    return maximum_filter1d((far + far.T).max(1), 5) > 0.7


def outside(ends, lengths, least=DOMAIN):
    return [
        (e, a, b)
        for e, ((first, beyond), L) in enumerate(zip(ends, lengths))
        for a, b in ((0, first), (beyond, L))
        if b - a >= least
    ]


def domains(unit, own, ends):
    return [
        (e, a, b)
        for e, a, b in outside(ends, np.diff(unit.first))
        if folded(own[unit.first[e] :, unit.first[e] :][a:b, a:b]).sum() >= DOMAIN
    ]


def kept(sequence, own, other):
    """Return the (start, end) range of one chain to keep."""
    L, cuts = len(own), []
    gain = np.where(folded(own), 0.003, np.where(np.isin(list(sequence), list("CFILMVWY")), -0.1, 0.04))
    core = np.convolve(other**2, np.hanning(min(L, 81)), "same").argmax()
    for way, most in (1, core), (-1, L - 1 - core):
        onward = np.maximum.accumulate(np.triu(own[::way, ::way], 6)[:, ::-1], 1)[:, ::-1]
        cost = np.triu(np.maximum(np.maximum(onward, other[::way, None]) - 0.15, 0) ** 2, 1).sum(0)
        n = int((np.cumsum(gain[::way]) - cost)[: most + 1].argmax()) - 8
        cuts.append(n if n >= 25 else 0)
    return cuts[0], L - cuts[1]


class Cut:
    """Model wrapper whose chains are subranges of the original chains."""

    def __init__(self, engine, ends):
        self.engine, self.ends = engine, ends

    def __getattr__(self, name):
        return getattr(self.engine, name)

    @functools.cached_property
    def chains(self):
        some = [
            (c, a, b, slice(*np.searchsorted(c.residue, (a, b)))) for c, (a, b) in zip(self.engine.chains, self.ends)
        ]
        return [
            SimpleNamespace(
                sequence=c.sequence[a:b],
                residue=c.residue[i] - a,
                name=c.name[i],
                element=c.element[i],
                start=int(getattr(c, "start", 0) + a),
            )
            for c, a, b, i in some
        ]

    def view(self, pieces, seed):
        return self.engine.view([(e, residues + self.ends[e][0]) for e, residues in pieces], seed)
