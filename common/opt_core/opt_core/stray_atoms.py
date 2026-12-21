# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Use reference conformers to reposition atoms that drifted from their bonded neighbors."""

SLACK = 0.4  # Allowed stretch in Angstrom beyond the reference bond length.
MOST = 4
FLAT = 0.05
# Covalent radii in Angstrom, for deciding which reference bond lengths to trust. Metals are omitted
# because their reference bonds can be too short.
RADIUS = dict(
    H=0.31, B=0.84, C=0.76, N=0.71, O=0.66, F=0.57, SI=1.11, P=1.07, S=1.05, CL=1.02, SE=1.20, BR=1.20, I=1.39
)
SHORT = 0.35
LONGEST = 3.5
METAL = 0.9  # A rebuilt bond to a metal must exceed the other atom's radius by this much, in Angstrom.
P_O = 1.5  # Maximum length of a rebuilt terminal P-O or sulfonyl S-O bond, in Angstrom.
C_O = 1.25  # Maximum length of a rebuilt terminal C-O bond in a carbonyl or carboxyl, in Angstrom.
# Maximum lengths of rebuilt terminal bonds in amides and the like, nitro groups and sulfonamides, in Angstrom.
C_N, N_O, S_N = 1.33, 1.23, 1.6
DOUBLE = 1.32  # Reference C-O bonds shorter than this count as double.


def _reach(start, graph, steps):
    found = edge = set(start)
    for _ in range(steps):
        edge = {b for a in edge for b in graph.get(a, ())} - found
        if not edge:
            break
        found = found | edge
    return found


def _pieces(atoms, graph):
    pieces, seen = [], set()
    for a in atoms:
        if a not in seen:
            pieces.append(sorted(_reach([a], graph, len(atoms))))
            seen.update(pieces[-1])
    return pieces


def _turn(here, there, mirror):
    import numpy as np

    u, s, vt = np.linalg.svd(here.T @ there)
    if not s[1] > FLAT**2 * s[0]:
        return None
    if np.linalg.det(u @ vt) < 0:
        if s[2] < FLAT**2 * s[0]:
            u[:, 2] *= -1
        elif not mirror:
            return None
    return u @ vt


def _mend(xyz, ref, known, bonds, broken, rooted):
    near, firm = {}, {}
    for (a, b), is_broken in zip(bonds.tolist(), broken.tolist()):
        for graph in (near,) if is_broken else (near, firm):
            graph.setdefault(a, []).append(b)
            graph.setdefault(b, []).append(a)
    rebuilt, astray = [], 0
    for fragment in _pieces(sorted(near), near):
        pieces = _pieces(fragment, firm)
        standing = [p for p in pieces if rooted[p].any()]
        if not standing:
            *others, largest = sorted(pieces, key=len)
            if others and len(others[-1]) == len(largest):
                astray += len(fragment) - len(largest)
                continue
            standing = [largest]
        standing = {a for p in standing for a in p}
        stray = {a: [b for b in near[a] if b not in standing] for a in fragment if a not in standing}
        for group in _pieces(sorted(stray), stray):
            held_by = sorted({b for a in group for b in near[a]} & standing)
            beside = _reach(held_by, firm, 1)
            fit = sorted(beside if len(beside) >= 3 else _reach(held_by, firm, 2))
            turn = None
            if len(group) <= MOST and not rooted[held_by].any() and known[fit + group].all():
                here, there = xyz[held_by].mean(axis=0), ref[held_by].mean(axis=0)
                # Allow a reflection only where it cannot invert a stereocenter.
                turn = _turn(
                    xyz[fit] - here, ref[fit] - there, mirror=len(group) == len(held_by) == 1 and len(beside) == 4
                )
            if turn is None:
                astray += len(group)
            else:
                xyz[group] = here + (ref[group] - there) @ turn.T
                rebuilt += group
    return rebuilt, astray


def _shorten(xyz, atom, ref, bonds, element):
    import numpy as np

    around = lambda a: bonds[:, ::-1][bonds == a]
    holder, kinds = around(atom)[0], [element[k].upper() for k in (atom, *around(atom))]
    carbonyl = any(element[k].upper() == "O" and np.linalg.norm(ref[k] - ref[holder]) < DOUBLE for k in around(holder))
    beside = [element[k].upper() for k in around(holder)]
    flat = len(beside) == 3 and abs(np.linalg.det(ref[around(holder)] - ref[holder])) < 0.5
    most = {
        ("O", "P"): P_O,
        ("O", "C"): carbonyl and C_O,
        ("O", "S"): beside.count("O") > 1 and P_O,
        ("N", "S"): beside.count("O") > 1 and S_N,
        ("O", "N"): beside.count("O") > 1 and N_O,
        ("N", "C"): flat and beside.count("C") < 2 and C_N,
    }.get(tuple(kinds))
    if most:
        arm = xyz[atom] - xyz[holder]
        xyz[atom] -= arm * (1 - most / max(np.linalg.norm(arm), most))


def _too_near_metal(xyz, atom, bonds, radius) -> bool:
    import numpy as np

    held_by = bonds[:, ::-1][bonds == atom]
    held_by = held_by[np.isinf(radius[held_by] + radius[atom])]
    least = METAL + np.minimum(radius[held_by], radius[atom]).clip(max=1.2)
    return (np.linalg.norm(xyz[held_by] - xyz[atom], axis=-1) < least).any()


def repair(coord, bonds, residue, ref_pos, ref_mask, element):
    """Refit detached atom groups to their residue's reference conformer.

    `coord` is [..., num_atoms, 3]. Pass all bonds, including those between residues.
    """
    import numpy as np

    mended = np.array(coord, order="C")
    bonds = np.asarray(bonds, np.int64)[:, :2]
    residue, ref = np.asarray(residue), np.asarray(ref_pos, np.float64)
    known = np.asarray(ref_mask, bool) & np.isfinite(ref).all(axis=-1)
    within = residue[bonds[:, 0]] == residue[bonds[:, 1]]
    rooted = np.zeros(len(residue), bool)
    rooted[bonds[~within]] = True
    # Sort by residue so that `searchsorted` can find each residue's bonds.
    bonds = bonds[within][np.argsort(residue[bonds[within, 0]], kind="stable")]
    i, j = bonds.T
    owner = residue[i]
    length = np.linalg.norm(ref[i] - ref[j], axis=-1)
    most = np.where(known[i] & known[j], length + SLACK, np.inf)
    radius = np.array([RADIUS.get(e.upper(), np.inf) for e in np.asarray(element).tolist()])
    trusted = length >= radius[i] + radius[j] - SHORT
    most = np.where(trusted, most, np.maximum(most, LONGEST))
    done = {"rebuilt": 0, "astray": 0}
    for one in mended.reshape(-1, len(residue), 3):
        xyz = one.astype(np.float64)
        with np.errstate(invalid="ignore"):
            broken = ~(np.linalg.norm(xyz[i] - xyz[j], axis=-1) <= most)
        for r in np.unique(owner[broken]):
            own = slice(owner.searchsorted(r), owner.searchsorted(r, "right"))
            rebuilt, astray = _mend(xyz, ref, known, bonds[own], broken[own], rooted)
            for atom in rebuilt:
                _shorten(xyz, atom, ref, bonds[own], element)
            if near := [a for a in rebuilt if _too_near_metal(xyz, a, bonds[own], radius)]:
                # Leave their whole groups as they were, so that no bond within one is torn.
                among = {a: {*bonds[own][:, ::-1][bonds[own] == a].tolist()} & {*rebuilt} for a in rebuilt}
                left = sorted(_reach(near, among, MOST))
                xyz[left], rebuilt, astray = one[left], [a for a in rebuilt if a not in left], astray + len(left)
            one[rebuilt] = xyz[rebuilt]
            done["rebuilt"] += len(rebuilt)
            done["astray"] += astray
    return mended, done
