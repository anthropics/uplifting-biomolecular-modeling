# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# BLOSUM62 is the published substitution matrix of Henikoff and Henikoff (1992).
"""Thread a sequence onto a predicted structure to build a template."""

from pathlib import Path

import numpy as np

from third_party.openfold3.template_table import template_table

T3 = dict(
    ALA="A",
    ARG="R",
    ASN="N",
    ASP="D",
    CYS="C",
    GLN="Q",
    GLU="E",
    GLY="G",
    HIS="H",
    ILE="I",
    LEU="L",
    LYS="K",
    MET="M",
    PHE="F",
    PRO="P",
    SER="S",
    THR="T",
    TRP="W",
    TYR="Y",
    VAL="V",
)
T1 = {v: k for k, v in T3.items()}
_B62 = """   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4"""
_rows = [l.split() for l in _B62.splitlines()]
SUB = {(r[0], c): int(v) for r in _rows[1:] for c, v in zip(_rows[0], r[1:])}
OPEN, EXTEND = 11, 1  # Gap open and extend penalties, also applied to end gaps.


def align(a, b):
    """Return index pairs (i, j) of a global Gotoh alignment of `a` and `b`."""
    n, m = len(a), len(b)
    NEG = -(10**9)
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    X = [[NEG] * (m + 1) for _ in range(n + 1)]
    Y = [[NEG] * (m + 1) for _ in range(n + 1)]
    pM = [[0] * (m + 1) for _ in range(n + 1)]
    pX = [[0] * (m + 1) for _ in range(n + 1)]
    pY = [[0] * (m + 1) for _ in range(n + 1)]
    M[0][0] = 0
    for i in range(1, n + 1):
        X[i][0] = -OPEN - (i - 1) * EXTEND
        pX[i][0] = 1 if i > 1 else 0
    for j in range(1, m + 1):
        Y[0][j] = -OPEN - (j - 1) * EXTEND
        pY[0][j] = 2 if j > 1 else 0
    for i in range(1, n + 1):
        ai = a[i - 1]
        Mi, Xi, Yi, Mp, Xp, Yp = M[i], X[i], Y[i], M[i - 1], X[i - 1], Y[i - 1]
        for j in range(1, m + 1):
            s = SUB[ai, b[j - 1]]
            c0, c1, c2 = Mp[j - 1], Xp[j - 1], Yp[j - 1]
            k = 0 if (c0 >= c1 and c0 >= c2) else (1 if c1 >= c2 else 2)
            Mi[j] = (c0, c1, c2)[k] + s
            pM[i][j] = k
            c0, c1, c2 = Mp[j] - OPEN, Xp[j] - EXTEND, Yp[j] - OPEN
            k = 0 if (c0 >= c1 and c0 >= c2) else (1 if c1 >= c2 else 2)
            Xi[j] = (c0, c1, c2)[k]
            pX[i][j] = k
            c0, c1, c2 = Mi[j - 1] - OPEN, Xi[j - 1] - OPEN, Yi[j - 1] - EXTEND
            k = 0 if (c0 >= c1 and c0 >= c2) else (1 if c1 >= c2 else 2)
            Yi[j] = (c0, c1, c2)[k]
            pY[i][j] = k
    end = (M[n][m], X[n][m], Y[n][m])
    st = 0 if (end[0] >= end[1] and end[0] >= end[2]) else (1 if end[1] >= end[2] else 2)
    i, j, pairs = n, m, []
    while i > 0 or j > 0:
        if st == 0:
            pairs.append((i - 1, j - 1))
            st = pM[i][j]
            i -= 1
            j -= 1
        elif st == 1:
            st = pX[i][j]
            i -= 1
        else:
            st = pY[i][j]
            j -= 1
    return pairs[::-1]


def read_structure(path):
    """Return each chain's residues with their N, CA, C and CB coordinates from an mmCIF file."""
    lines, chains = Path(path).read_text().splitlines(), {}
    columns = [line.removeprefix("_atom_site.").strip() for line in lines if line.startswith("_atom_site.")]
    for atom in (dict(zip(columns, line.split())) for line in lines if line.startswith("ATOM")):
        if atom["label_atom_id"] in ("N", "CA", "C", "CB"):
            residue = chains.setdefault(atom["label_asym_id"], {}).setdefault(
                atom["label_seq_id"], dict(name=atom["label_comp_id"], atoms={})
            )
            residue["atoms"][atom["label_atom_id"]] = np.array(
                [float(atom[f"Cartn_{axis}"]) for axis in "xyz"], np.float32
            )
    return {label: list(residues.values()) for label, residues in chains.items()}


def sequence_of(residues):
    return "".join(T3[residue["name"]] for residue in residues)


def thread(chains, sequence):
    """Thread `sequence` onto identical chains and return (template table, sequence identity).

    Unaligned residues get type GAP and are masked.
    """
    pairs = align(sequence, theirs := sequence_of(chains[0]))
    table = template_table(chains, sequence, pairs)
    return table, sum(sequence[i] == theirs[j] for i, j in pairs) / len(sequence)
