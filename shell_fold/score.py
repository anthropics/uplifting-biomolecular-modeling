# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Score a predicted assembly against a PDB entry (the reference) and print one line of JSON:
python -m shell_fold.score TARGET.json PREDICTION.cif.gz ENTRY.cif

Scores generally use only residues resolved in the reference. Distances are in Angstrom. For shells and rings, chains are matched by
superposing the whole assembly, without assuming symmetry. A wrong match can fail a good prediction.
A helix is extended from its central unit, using its own fitted symmetry. That fit can be wrong if the reference has few chains.

  rmsd, tm    C-alpha RMSD and TM-score of the whole assembly (rmsd_scaled: RMSD after optimal rescaling)
  size        radius of gyration relative to the reference
  dockq       mean DockQ of the reference interfaces, weighted by number of contacts (dockq_major: major interfaces only,
              normally those with at least 10 contacts)
  arranged    major interfaces with DockQ >= 0.23 connect 95% of the chains, tm >= 0.8, and at least half of the residues are
              present. A helix must also have the reference lattice (same_lattice)
  correct     arranged, with at most 5% of C-alphas clashing (for a helix, also before it is extended: clash_as_written).
              A large assembly can pass with rmsd > 20. within5 and accurate also require rmsd <= 5 and rmsd <= 3
  strict      correct, with all chains connected, rmsd <= 20 and outline <= 15. After rescaling by up to 5%, the RMSD is at most 10
              for each protein and 15 for each chain. At least 20% of each protein's contacts with other proteins are predicted.
              These must still hold if missing residues are counted as clashing or as maximally displaced
  outline     shape difference, for correct predictions: after rescaling by up to 5%, 95% of the C-alphas in each structure are
              within this distance of a C-alpha in the other
  paper_bar   the paper's criteria for large assemblies: tm >= 0.8, DockQ >= 0.23 for 70% of all interfaces, and no clashing
              chains (flagged_chains, which also considers unresolved residues)
  error       why the chains could not be matched, such as a wrong number of chains
  notes       why a correct prediction is not strict, and possible problems with the reference"""

import argparse
import functools
import gzip
import itertools
import json
import re

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from . import notes
from .third_party.openfold3.clashes import flagged_chains

THREE = dict(
    zip(
        'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
        'ARNDCQEGHILKMFPSTWYV',
    )
)
SIDE = dict(
    A='',
    R='CG CD NE CZ NH1 NH2',
    N='CG OD1 ND2',
    D='CG OD1 OD2',
    C='SG',
    Q='CG CD OE1 NE2',
    E='CG CD OE1 OE2',
    G='',
    H='CG ND1 CD2 CE1 NE2',
    I='CG1 CG2 CD1',
    L='CG CD1 CD2',
    K='CG CD CE NZ',
    M='CG SD CE',
    F='CG CD1 CD2 CE1 CE2 CZ',
    P='CG CD',
    S='OG',
    T='OG1 CG2',
    W='CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
    Y='CG CD1 CD2 CE1 CE2 CZ OH',
    V='CG1 CG2',
)
SLOT = {a + name: i for a, side in SIDE.items() for i, name in enumerate(('N CA C O CB ' + side).split())} | {'MSE': 6}
BARS = ('arranged', 'correct', 'strict', 'within5', 'accurate', 'paper_bar', 'same_lattice')
HELIX, FLIP = ('twist', 'rise', 'order', 'dyad'), np.array([1, -1, -1])


def read(path, sequences, in_order=True):
    """Parse an mmCIF file into {chain: (entity, atoms [L, 14, 3])} and its other lines.

    Absent atoms are NaN. in_order: the file's entity ids follow the order of `sequences`.
    """
    columns, atoms, rest = [], {}, []
    for line in (gzip.open if str(path).endswith('.gz') else open)(path, 'rt'):
        if line.startswith('_atom_site.'):
            columns.append(line.split()[0][11:])
        elif not (columns and line.startswith(('ATOM ', 'HETATM'))):
            rest.append(line)
        elif (a := dict(zip(columns, line.split())))['label_seq_id'].isdigit():
            chain = atoms.setdefault((a['label_asym_id'], in_order and a.get('label_entity_id')), {})
            chain.setdefault(
                (int(a['label_seq_id']), a['label_comp_id'], a['label_atom_id']),
                (a['Cartn_x'], a['Cartn_y'], a['Cartn_z']),
            )

    @functools.cache
    def layout(names, hint):
        number, letter = (np.array(v) for v in zip(*{r: THREE.get(kind, 'X') for r, kind, _ in names}.items()))
        options = []
        for e, s in enumerate(np.array(list(s)) for s in sequences):
            for shift in range(-number.max(), len(s) - number.min()):
                inside = (number + shift >= 0) & (number + shift < len(s)) & (letter != 'X')
                if inside.sum() >= 12 and (s[number[inside] + shift] == letter[inside]).all():
                    options.append((hint == str(e + 1), inside.sum(), -len(s), -e, shift))
        if options:
            *_, e, shift = max(options)
            slots = np.full((len(sequences[-e]), 15), -1)
            for k, (r, _, name) in enumerate(names):
                if 0 <= r + shift < len(slots):
                    slots[r + shift, SLOT.get(sequences[-e][r + shift] + name, 14)] = k
            return -e, slots[:, :14]

    found = {
        name: (layout(tuple(chain), hint), np.array([*chain.values(), [np.nan] * 3], np.float32))
        for (name, hint), chain in atoms.items()
    }
    return {name: (where[0], x[where[1]]) for name, (where, x) in found.items() if where}, ''.join(rest)


def table(text, category):
    """Return the rows of one mmCIF category as dicts."""
    if not (block := re.search(rf'(?ms)^_{category}\..*?(?=^#|^loop_|^_(?!{category}\.)|\Z)', text)):
        return []
    words = [m[m.lastindex] for m in re.finditer(r"""(?ms)^;(.*?)^;|'(.*?)'(?=\s)|"(.*?)"(?=\s)|(\S+)""", block[0])]
    names, values = [w.split('.')[1] for w in words if w.startswith('_')], [w for w in words if not w.startswith('_')]
    return [dict(zip(names, values[i : i + len(names)])) for i in range(0, len(values), len(names))]


def entry(path, sequences, assembly='1', helix=False):
    """Build a `Truth` for one assembly of a PDB entry, extending it if helical."""
    (chains, text), copies = read(path, sequences, False), []
    matrix = lambda r: np.float64(
        [[*(r[f'matrix[{i}][{j}]'] for j in '123'), r[f'vector[{i}]']] for i in '123'] + [[0, 0, 0, 1]]
    )
    operators = {r['id']: matrix(r) for r in table(text, 'pdbx_struct_oper_list')}
    for r in table(text, 'pdbx_struct_assembly_gen'):
        listed = re.sub(
            r'(\d+)-(\d+)', lambda m: ','.join(map(str, range(int(m[1]), int(m[2]) + 1))), r['oper_expression']
        )
        names = [
            c
            for c in re.findall(r'[^,\s]+', r['asym_id_list'])
            if r['assembly_id'] == assembly and c in chains and np.isfinite(chains[c][1][:, 1, 0]).sum() >= 30
        ]
        for product in itertools.product(*(re.findall(r'[^,()\s]+', part) for part in listed.split(')('))):
            M = functools.reduce(np.matmul, map(operators.get, product))
            copies += [(c, M[:3, :3], M[:3, 3]) for c in names]
    if chains and not table(text, 'pdbx_struct_assembly_gen'):
        copies = [(c, np.eye(3), np.zeros(3)) for c, (_, x) in chains.items() if np.isfinite(x[:, 1, 0]).sum() >= 30]
    if {chains[c][0] for c, _, _ in copies} != set(range(len(sequences))):
        raise ValueError(
            f"Assembly {assembly} of {path} is missing a target sequence. The file must be mmCIF, and each sequence "
            "must match exactly and have at least 30 resolved residues."
        )
    truth = Truth(sequences, chains, sorted(copies, key=lambda c: chains[c[0]][0]))
    if not helix:
        return truth
    for protein in range(len(sequences)):  # Some proteins may have too few chains to show the helix.
        if found := find_helix(truth.chains(), protein=protein):
            break
    else:
        assemblies = list(dict.fromkeys(r['assembly_id'] for r in table(text, 'pdbx_struct_assembly_gen')))
        if assembly in assemblies[:-1]:
            notes.say(f"No helical symmetry was found in assembly {assembly} of the reference. Trying the next one.")
            return entry(path, sequences, assemblies[assemblies.index(assembly) + 1], helix)
        raise ValueError(f'no helical symmetry was found in assembly {assembly} of {path}')
    (unit, h), ca = found, np.concatenate([x[:, 1] for _, x in found[0]])
    stated = (table(text, 'em_helical_entity') or [{}])[0]
    rise, order = (
        re.match(r'[-CD]?(\d+\.?\d*)', stated.get(f'axial_{key}', '')) for key in ('rise_per_subunit', 'symmetry')
    )
    sparser_than_stated = (
        rise and order and 0.1 < float(rise[1]) < 0.8 * h['rise'] * float(order[1]) / h['order'] / (1 + h['dyad'])
    )
    # Unless its copies are exact, a short and nearly straight strand barely determines its axis.
    straight = stated and h['order'] == 1 and abs(h['twist']) < min(3, 100 * h['error'])
    if protein or sparser_than_stated or straight:
        notes.say(
            "The reference may have too few chains to determine its helical symmetry. Check the fitted values: twist "
            f"{h['twist']:.2f}, rise {h['rise']:.2f}, order {h['order']}."
        )
    segment = lambda n: Truth(
        sequences,
        unit,
        [
            (c, *motion)
            for motion in zip(*screws(h, sorted(range(-(n // 2), n - n // 2), key=abs)))
            for c in range(len(unit))
        ],
        h,
    )
    truth = segment(int(4 * (np.nanmax(np.abs(ca[:, 2])) + 10) / h['rise']) + 3)
    step = max(
        (
            abs(truth.copies[i][2] - truth.copies[j][2])[2]
            for i, j, contacts, *_ in truth.interfaces
            if len(contacts) >= truth.major
        ),
        default=0,
    )
    return segment(
        int(
            np.ceil(
                max(max(2 * np.nanmax(np.hypot(*ca.T[:2])), 3 * step) / h['rise'], 10 / h['order'] / (1 + h['dyad']))
                - 1e-3
            )
        )
    )


def rotation(a, b):
    u, _, v = np.linalg.svd(a.T @ b)
    u[:, 2] *= np.linalg.det(u @ v)
    return u @ v


def superpose(a, b, weights=None):
    """Return a function that applies the rigid motion best fitting a onto b."""
    w = np.ones(len(a)) if weights is None else weights
    a0, b0 = w @ a / w.sum(), w @ b / w.sum()
    R = rotation((a - a0) * w[:, None], b - b0)
    return lambda x: (x - a0) @ R + b0


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def both(a, b):
    ok = np.isfinite(a[..., 0]) & np.isfinite(b[..., 0])
    return a[ok].astype(float), b[ok].astype(float)


def filled(ca):
    """Give each missing residue the coordinates of the nearest present one."""
    have = np.flatnonzero(np.isfinite(ca[:, 0]))
    return ca[have[np.searchsorted((have[1:] + have[:-1]) / 2, np.arange(len(ca)))]] if len(have) else ca


def stretched(p, t):
    """Place each missing residue of p as far from its position in t as it can reach."""
    ca, steps = filled(p[:, 1]), np.abs(np.c_[: len(p)] - np.flatnonzero(np.isfinite(p[:, 1, 0]))).min(1)
    away = ca - superpose(*both(t[:, 1], p[:, 1]))(t[:, 1])
    return np.where(
        steps[:, None, None], (ca + away * np.c_[3.8 * steps / np.linalg.norm(away, axis=1).clip(1e-6)])[:, None], p
    )


def clashing(ca, chain):
    """Return the fraction of C-alphas within 3 A of another chain's C-alpha."""
    labels = np.r_[chain, -1][cKDTree(ca).query(ca, k=6, distance_upper_bound=3.0)[1]]
    return ((labels != chain[:, None]) & (labels >= 0)).any(1).mean()


def outline(p, t):
    """Return the 95th-percentile distance to the other structure's nearest C-alpha, after fitting and scaling."""
    a, b = both(p, t)
    b, t = b - b.mean(0), t[np.isfinite(t[:, 0])] - b.mean(0)
    a = superpose(a, b)(a)
    a *= np.clip(rms(b, 0) / rms(a, 0), 1 / 1.05, 1.05)
    return max(np.percentile(cKDTree(u).query(v)[0], 95) for u, v in ((a, t), (t, a)))


def pieces(n, edges):
    edges = np.array(edges, int).reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(edges)), edges.T), (n, n)), directed=False)[1]


def screws(h, steps):
    """Return (rotations, shifts) for these steps of helix h.

    The axis is z, the dyad axis is x, and a positive twist is right-handed.
    """
    k, j, flip = np.array(list(itertools.product(steps, range(int(h['order'])), range(1 + bool(h['dyad']))))).T
    return about_z(k * h['twist'] + j * 360 / h['order']) * np.where(flip[:, None, None], FLIP, 1), np.outer(
        k * h['rise'], [0, 0, 1]
    )


def about_z(degrees):
    return Rotation.from_rotvec(np.multiply.outer(np.radians(degrees), [0, 0, 1])).as_matrix()


def wrap(angle, turn=360):
    return (angle + turn / 2) % turn - turn / 2


def slide(a, b):
    """Return the rotation about z in degrees and the z shift that best fit a onto b."""
    a, b = a.reshape(-1, 3), b.reshape(-1, 3)
    return np.degrees(np.angle(np.vdot(a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]))), (b - a)[:, 2].mean()


def extend(unit, h, steps):
    return [(e, (x @ R.T + t).astype(np.float32)) for R, t in zip(*screws(h, steps)) for e, x in unit]


def lattice(moves, radius):
    """Return the sparsest helical lattice that generates these (angle, z shift) moves, or None."""
    v, around = moves * [np.radians(radius), 1], np.array([2 * np.pi * radius, 0])
    options, best = [*v[np.argsort(np.linalg.norm(v, axis=1))], around], None
    for a, b in itertools.combinations(options, 2):
        if abs(a[0] * b[1] - a[1] * b[0]) < 0.01 * np.linalg.norm(a) * np.linalg.norm(b) + 1e-6:
            continue
        index, closure = v @ np.linalg.inv([a, b]), around @ np.linalg.inv([a, b])
        (p, q), whole = np.round(closure).astype(int), np.round(index).astype(int)
        if (
            np.abs(closure - [p, q]).max() > 0.25
            or not (p or q)
            or np.linalg.norm((index - whole) @ [a, b], axis=1).max() > 4
        ):
            continue
        order = int(np.gcd(p, q))
        steps = whole @ [-q, p] // order
        if not steps.any():
            continue
        rise = steps @ moves[:, 1] / (steps @ steps)
        steps, n = steps * int(np.sign(rise)), np.abs(np.where(steps, steps, 10**6)).argmin()
        if abs(rise) < 0.1 or np.abs(moves[:, 1]).max() < 3:
            continue
        twists = (moves[n, 0] + np.arange(abs(steps[n])) * 360 / order) / steps[n]
        twist = wrap(
            twists[(wrap(moves[:, 0] - np.outer(twists, steps), 360 / order) ** 2).sum(1).argmin()], 360 / order
        )
        if (
            best is None
            or abs(rise) / order > 1.2 * best[1] / best[2]
            or abs(rise) / order > 0.83 * best[1] / best[2]
            and order > best[2]
        ):
            best = twist, abs(rise), order, steps, np.round((moves[:, 0] - steps * twist) * order / 360)
    return best


def find_helix(chains, tolerance=2.0, protein=None):
    """Detect helical symmetry and return (middle asymmetric unit, h), or None.

    h['error'] is the RMSD of the fit.
    """
    kind, ca = np.array([e for e, _ in chains]), [x[:, 1].astype(float) for _, x in chains]
    shared = {
        e: np.flatnonzero(np.all([np.isfinite(ca[i][:, 0]) for i in np.flatnonzero(kind == e)], 0)) for e in set(kind)
    }
    if len(chains) < 2 or min(map(len, shared.values())) < 12:
        return None
    p = np.array([x[shared[e][np.linspace(0, len(shared[e]) - 1, 26).astype(int)[1:-1]]] for e, x in zip(kind, ca)])
    centre, flat = p.mean((0, 1)), lambda x: x.reshape(len(x), -1)
    p, ca = p - centre, [x[np.isfinite(x[:, 0])] - centre for x in ca]
    middle, tree, apart = p.mean(1), cKDTree(np.concatenate(ca)), 1e9 * (kind[:, None] != kind)
    inner = np.argsort(np.linalg.norm(middle, axis=1))
    first = inner[kind[inner] == (protein or min(kind))][0]
    nearest, motions = np.argsort(np.linalg.norm(middle - middle[first], axis=1)), []
    # Collect rigid motions that map the assembly onto itself.
    for c in [c for c in nearest if kind[c] == kind[first] and c != first][:40]:
        a, b = [first], [c]
        for limit in (2 * tolerance, 2 * tolerance, 1.5 * tolerance):
            move = superpose(p[a].reshape(-1, 3), p[b].reshape(-1, 3))
            d = cdist(flat(move(p)), flat(p), 'sqeuclidean') / 24 + apart
            a = np.flatnonzero(d.min(1) < limit**2)
            b = d.argmin(1)[a]
            if not len(a):
                break
        if (
            first in a
            and (a != b).all()
            and not any(
                (tree.query(move(ca[i]), distance_upper_bound=3)[0] < 3).mean() > 0.12
                for i in nearest[~np.isin(nearest, a)][:60]
            )
        ):
            motions.append((a, b, move))
    best = 0, None
    for a, b, move in sorted(motions, key=lambda m: -len(m[0]))[:16]:
        R, t = (move(np.eye(3)) - move(np.zeros(3))).T, move(np.zeros(3))
        w = Rotation.from_matrix(R).as_rotvec()
        for axis in [w] * bool(np.linalg.norm(w) > 1e-4) + [t] * bool(np.linalg.norm(w) < 0.05):
            frame = Rotation.align_vectors([0, 0, 1], axis)[0].as_matrix()
            origin = (
                np.r_[np.linalg.solve((np.eye(3) - frame @ R @ frame.T)[:2, :2], (frame @ t)[:2]), 0]
                if axis is w
                else np.zeros(3)
            )
            q, fitting = p @ frame.T - origin, []
            for (i, j, _), flip in itertools.product(motions, (0, 1)):
                x = q[i] * (FLIP if flip else 1)
                turn, shift = slide(x, q[j])
                if rms(x @ about_z(turn).T + [0, 0, shift], q[j]) < 2 * tolerance:
                    fitting.append((i, j, flip, turn, shift))
            polar = [m for m in fitting if not m[2]]
            support = sum(len(m[0]) for m in fitting)
            if (
                support > best[0]
                and polar
                and np.linalg.norm(origin) < 1500
                and (found := lattice(np.array([m[3:] for m in polar]), np.sqrt((q[..., :2] ** 2).sum(-1).mean())))
            ):
                best = support, (frame, origin, q, polar, [m for m in fitting if m[2]], found)
    if not best[0]:
        return None
    frame, origin, q, polar, flips, (twist, rise, order, steps, places) = best[1]
    i, j, k, place = (
        np.concatenate(v)
        for v in zip(
            *((m[0], m[1], np.full(len(m[0]), s), np.full(len(m[0]), n)) for m, s, n in zip(polar, steps, places))
        )
    )
    i, j, k, place = (v[:: len(i) // 400 + 1] for v in (i, j, k, place))
    tilt = lambda x, u: x @ Rotation.from_rotvec([u[0], u[1], 0]).as_matrix().T - [u[2], u[3], 0]
    misfit = lambda u: (
        tilt(q[i], u) @ about_z(k * u[4] + place * 360 / order).swapaxes(1, 2)
        + np.outer(k * u[5], [0, 0, 1])[:, None]
        - tilt(q[j], u)
    ).ravel()
    u = least_squares(
        lambda u: np.r_[misfit(u), 1e-3 * u[2:4]], [0, 0, 0, 0, twist, rise], x_scale=[0.01, 0.01, 1, 1, 0.1, 0.1]
    ).x
    h, q = (
        dict(
            twist=float(wrap(u[4], 360 / order)),
            rise=float(u[5]),
            order=order,
            dyad=bool(flips),
            error=float(np.sqrt(3 * (misfit(u) ** 2).mean())),
        ),
        tilt(q, u),
    )
    turn, shift = (
        slide(q[flips[0][0]] * FLIP, q[flips[0][1]])
        if flips
        else (2 * slide(np.array([1.0, 0, 0]), q[first].mean(0))[0], 2 * q[first, :, 2].mean())
    )
    upright = lambda x: x @ about_z(turn / 2) - [0, 0, shift / 2]
    if h['error'] > tolerance or h['rise'] < 0.1:
        return None
    q, orbit = upright(q), pieces(len(p), np.concatenate([np.c_[m[0], m[1]] for m in polar + flips]))
    reach = int(np.ptp(q[..., 2]) / h['rise']) + 2
    R, t = screws(h, range(-reach, reach + 1))
    unit, images, own, met = [], [], [], set()
    for c in [first, *nearest]:
        if orbit[c] not in met and not any(
            e == kind[c] and np.sqrt(((x - q[c]) ** 2).sum(-1).mean(1)).min() < 2.5 * tolerance
            for (e, _), x in zip(unit, images)
        ):
            images.append(q[c] @ R.swapaxes(1, 2) + t[:, None])
            g = (
                np.linalg.norm(images[-1].mean(1) - np.mean(own or [q[c]], (0, 1)), axis=1).argmin()
                if own
                else ((images[-1] - q[c]) ** 2).sum((1, 2)).argmin()
            )
            own.append(images[-1][g])
            unit.append(
                (
                    int(kind[c]),
                    (upright(tilt((chains[c][1] - centre) @ frame.T - origin, u)) @ R[g].T + t[g]).astype(np.float32),
                )
            )
        met.add(orbit[c])
    return sorted(unit, key=lambda c: c[0]), h


class Truth:
    def __init__(self, sequences, sources, copies, helix=None):
        """`copies` lists (key into `sources`, rotation, shift) for each chain.

        For a helix, `sources` is the asymmetric unit, whose chains must come first in `copies`.
        """
        self.sequences, self.sources, self.copies, self.helix, self.entity = (
            sequences,
            sources,
            copies,
            helix,
            np.array([sources[c][0] for c, _, _ in copies]),
        )
        self.x = [(sources[c][1] @ R.T + t).astype(np.float32) for c, R, t in copies]

    def chains(self):
        return list(zip(self.entity, self.x))

    @functools.cached_property
    def interfaces(self):
        """Return the interfaces between chains, as DockQ defines them."""

        @functools.cache
        def atoms(i):
            residue, slot = np.nonzero(np.isfinite(self.x[i][..., 0]))
            return cKDTree(self.x[i][residue, slot]), residue

        low, high = (np.array([f(x, (0, 1)) for x in self.x]) for f in (np.nanmin, np.nanmax))
        near = (low[:, None] < high[None] + 5).all(-1)
        (source, R, t), known, out = zip(*self.copies), {}, []
        for i, j in zip(*np.nonzero(np.triu(near & near.T, 1))):
            key = source[i], source[j], *np.round(R[i].T @ R[j], 2).flat, *np.round((t[j] - t[i]) @ R[i])
            if key not in known:
                (a, ra), (b, rb) = atoms(i), atoms(j)
                close = a.sparse_distance_matrix(b, 5.0, output_type='ndarray')
                known[key] = len(close) and (
                    np.unique(np.c_[ra[close['i']], rb[close['j']]], axis=0),
                    np.unique(ra[b.query(a.data, distance_upper_bound=10)[0] < 10]),
                    np.unique(rb[a.query(b.data, distance_upper_bound=10)[0] < 10]),
                )
            if known[key]:
                out.append((i, j, *known[key]))
        return out

    @functools.cached_property
    def major(self):
        """Return the largest n <= 10 for which interfaces with n or more contacts connect all chains, or 0."""
        return next(
            (
                n
                for n in range(10, 0, -1)
                if not pieces(len(self.x), [f[:2] for f in self.interfaces if len(f[2]) >= n]).any()
            ),
            0,
        )

    def match(self, chains, outwards=False, fill=False):
        """Pair predicted chains with the experiment's by superposing the whole assembly.

        outwards: equalize sizes and grow the fit from a small patch.
        """
        groups = []
        for e in range(len(self.sequences)):
            t, p = np.flatnonzero(self.entity == e), [k for k, c in enumerate(chains) if c[0] == e]
            a, b = np.array([chains[k][1][:, 1] for k in p], float), np.array([self.x[k][:, 1] for k in t], float)
            if fill:
                a, b = (
                    np.nan_to_num([filled(np.where(np.isnan(ca), superpose(*both(a[0], ca))(a[0]), ca)) for ca in x])[
                        :, np.isfinite(a[..., 0]).any(0)
                    ]
                    for x in (a, b)
                )
            shared = np.flatnonzero(np.isfinite(a[..., 0]).all(0) & np.isfinite(b[..., 0]).all(0))
            if len(shared) >= 8:
                groups.append(
                    (t, p, *(np.stack([x[:, s].mean(1) for s in np.array_split(shared, 8)], 1) for x in (a, b)))
                )
        if not groups:  # No protein has enough residues resolved in all of its chains.
            return self.match(chains, outwards, fill=True)
        t, p, a, b = (np.concatenate(v) for v in zip(*groups))
        radius_a, radius_b = (np.linalg.norm(x - x.mean((0, 1)), axis=-1).max(1) for x in (a, b))
        # Exclude distant predicted chains, which would skew the fit.
        kept = radius_a <= 1.5 * max(np.quantile(radius_a, 0.95, method='lower'), radius_b.max())
        a, b, kind = a - a[kept].mean((0, 1)), b - b.mean((0, 1)), self.entity[t]
        flat, apart = lambda x: x.reshape(len(x), -1), 1e9 * (kind[:, None] != kind)
        cost = lambda R: cdist(flat(b), flat(a @ R), 'sqeuclidean') / 8 + apart
        soft = lambda d2: -1 / (1 + d2 / 225)
        sample = np.linspace(0, len(b) - 1, min(len(b), 48)).astype(int)
        middle, first = a.mean(1), np.flatnonzero(kind == kind[0])
        anchors = first[np.linspace(0, len(first) - 1, 12).astype(int)]
        seeds = []
        for i in first[: min(len(self.sources), 26)]:
            other = first[np.argsort(((b[first].mean(1) - b[i].mean(0)) ** 2).sum(1))[:2][-1]]
            for j in anchors:
                seeds += [rotation(a[j], b[i]), rotation(a[j] - middle[j], b[i] - b[i].mean(0))]
                seeds += [
                    rotation(middle[[j, k]], b[[i, other]].mean(1))
                    for k in first[np.argsort(((middle[first] - middle[j]) ** 2).sum(1))[1:4]]
                ]
        if outwards:
            a, seeds = a * np.sqrt(np.median((b**2).sum(-1)) / max(np.median((a**2).sum(-1)), 1)), []
            unit = {self.copies[c][0]: i for i, c in enumerate(t)}.values()
            # Allow seeds from any protein, since the first may be misplaced.
            for i, j in ((i, j) for i in unit for j in sample[:: len(sample) // 4 + 1] if kind[i] == kind[j]):
                R, near = rotation(a[j], b[i]), np.argsort(((b - b[i]).mean(1) ** 2).sum(1))
                for patch in (near[: n : n // 48 + 1] for n in np.geomspace(4, len(b), 12, dtype=int)):
                    R = rotation(
                        a[(cdist(flat(b[patch] @ R.T), flat(a)) + apart[patch]).argmin(1)].reshape(-1, 3),
                        b[patch].reshape(-1, 3),
                    )
                seeds.append(R)
        ranked = []
        for R in seeds:
            for _ in range(3):
                d2 = cdist(flat(b[sample] @ R.T), flat(a), 'sqeuclidean') / 8 + apart[sample]
                R = rotation(a[d2.argmin(1)].reshape(-1, 3), b[sample].reshape(-1, 3))
            ranked.append((soft(d2.min(1)).mean(), R))
        best = 1, None
        for _, R in sorted(ranked, key=lambda v: v[0])[:6]:
            for _ in range(3):
                c = soft(cost(R)) + apart
                to = linear_sum_assignment(c)[1]
                R = rotation(a[to][kept[to]].reshape(-1, 3), b[kept[to]].reshape(-1, 3))
            best = min(best, (c[np.arange(len(c)), to].mean(), to), key=lambda v: v[0])
        out = [np.full_like(x, np.nan) for x in self.x]
        for i, k in zip(t, p[best[1]]):
            out[i] = np.asarray(chains[k][1], np.float32)
        # Fall back to pairing by per-chain RMSD for proteins whose chains share too few resolved residues.
        for e in np.setdiff1d(self.entity, kind):
            t, y = np.flatnonzero(self.entity == e), np.float32([x for c, x in chains if c == e])
            laid = superpose(*both(*(np.concatenate([x[:, 1] for x in v]) for v in (out, self.x))))(y[:, :, 1])
            d2 = np.array(
                [
                    [rms(u, v) ** 2 if len(u) >= 8 else 1e9 for u, v in (both(x, self.x[i][:, 1]) for x in laid)]
                    for i in t
                ]
            )
            for i, k in zip(*linear_sum_assignment(d2)):
                if d2[i, k] < 1e9:
                    out[t[i]] = y[k]
        return out

    def pair(self, unit, h):
        """Pair a predicted helix's chains with the experiment's and compare their symmetries.

        If the lattices match, pairing uses the experiment's twist and rise, so small errors don't
        change the pairing.
        """
        t, E = self.helix, len(self.sequences)
        cell_t, cell_p = (
            np.bincount(e, minlength=E) * (1 + bool(v['dyad']))
            for e, v in ((self.entity[: len(self.sources)], t), ([e for e, _ in unit], h))
        )
        main = np.flatnonzero(cell_p)[0]
        # Chains per step of the symmetry common to both.
        common = np.lcm(cell_t[main], cell_p[main]) * np.gcd(t['order'], h['order'])
        k, kp = common / (cell_t[main] * t['order']), common / (cell_p[main] * h['order'])
        faces = [f for f in self.interfaces if len(f[2]) >= self.major]
        radius = lambda x: np.sqrt(
            np.nanmean(np.concatenate([(x[f[s]][f[2][:, s], 1, :2] ** 2).sum(-1) for f in faces for s in (0, 1)]))
        )
        s, laid, stretch = dict(same_lattice=False), h, kp * h['rise'] / (k * t['rise'])
        if k % 1 == kp % 1 == 0:
            shear = wrap(kp * h['twist'] - k * t['twist'], 360 / np.lcm(t['order'], h['order']))
            height, arc = np.array([np.nanmean(x[:, 1, 2]) for x in self.x]), np.radians(radius(self.x))
            slip = max(abs(height[i] - height[j]) for i, j, *_ in faces) * np.array(
                [shear / (k * t['rise']), stretch - 1]
            )
            fine = t if cell_t[main] < cell_p[main] else h
            steps = np.arange(-int(400 / fine['rise']) - 1, int(400 / fine['rise']) + 2)
            others = np.hypot(
                arc * wrap(slip[0] - steps * fine['twist'], 360 / fine['order']), slip[1] - steps * fine['rise']
            )
            s.update(
                same_lattice=bool(np.hypot(arc * slip[0], slip[1]) < others.min() + 1e-6 and 2 / 3 < stretch < 1.5),
                twist_error=shear / k,
            )
            laid = dict(h, twist=h['twist'] - shear / kp, rise=h['rise'] / stretch) if s['same_lattice'] else h
        marks = {}
        for e in np.flatnonzero(cell_p):
            shared = np.flatnonzero(np.all([np.isfinite(x[:, 1, 0]) for c, x in [*unit, *self.sources] if c == e], 0))
            if len(shared) >= 8:
                marks[e] = lambda x, parts=np.array_split(shared, 8): [x[p, 1].mean(0) for p in parts]
        unit, wanted = [c for c in unit if c[0] in marks], np.flatnonzero(np.isin(self.entity, list(marks)))
        a, b = np.array([marks[e](x) for e, x in unit]), np.array([marks[self.entity[i]](self.x[i]) for i in wanted])
        enough = max((self.entity == e).sum() / (cell_p[e] * h['order']) for e in marks)
        reach = (
            int(np.clip((np.ptp(b[..., 2]) + 2 * np.abs(a[..., 2]).max()) / 2 / laid['rise'], enough / 2, 2 * enough))
            + 2
        )
        R, shift = screws(laid, range(-reach, reach + 1))
        kind, best = np.tile([e for e, _ in unit], len(R)), (np.inf, None)
        copies = (a @ R[:, None].swapaxes(2, 3) + shift[:, None, None]).reshape(-1, 8, 3)
        for anchor, flip in itertools.product(a[kind[: len(a)] == self.entity[wanted[0]]], (1, FLIP)):
            turn, up = slide(anchor * flip, b[0])
            d2 = (
                cdist(
                    b.reshape(-1, 24), ((copies * flip) @ about_z(turn).T + [0, 0, up]).reshape(-1, 24), 'sqeuclidean'
                )
                / 8
            )
            cost = -1 / (1 + d2 / 225) + 1e9 * (self.entity[wanted, None] != kind)
            rows, to = linear_sum_assignment(cost)
            best = min(best, (cost[rows, to].sum(), to), key=lambda v: v[0])
        y, (R, shift) = [np.full_like(x, np.nan) for x in self.x], screws(h, range(-reach, reach + 1))
        for i, g, c in zip(wanted, *np.divmod(best[1], len(unit))):
            y[i] = (unit[c][1] @ R[g].T + shift[g]).astype(np.float32)
        s.update(
            rise_error=(stretch - 1) * t['rise'], radius_error=radius(y) - radius(self.x), **{k: h[k] for k in HELIX}
        )
        return y, s | dict(
            same_lattice=bool(s['same_lattice'] and abs(s['radius_error']) <= max(5, 0.1 * radius(self.x)))
        )

    def dockq(self, y, interface):
        """Return (DockQ, contact count, fnat) for one interface.

        Residues missing from the prediction make no contacts.
        """
        i, j, contacts, near_i, near_j = interface
        a, b = y[i][contacts[:, 0]], y[j][contacts[:, 1]]
        n = len(contacts)
        if not (np.isfinite(a[:, 1, 0]) & np.isfinite(b[:, 1, 0])).any():
            return 0.0, n, 0.0
        fnat = (((a[:, :, None] - b[:, None]) ** 2).sum(-1) < 25).any((1, 2)).sum() / n
        p, t = both(*(np.concatenate([x[i][near_i, :4], x[j][near_j, :4]]) for x in (y, self.x)))
        irms = rms(superpose(p, t)(p), t)
        sides = [both(y[k][:, :4], self.x[k][:, :4]) for k in (i, j)]
        size = [len(both(y[k][:, 1], self.x[k][:, 1])[0]) for k in (i, j)]
        # Equal-size chains: each in turn is the receptor.
        lrms = np.array(
            [rms(superpose(*sides[r])(sides[1 - r][0]), sides[1 - r][1]) for r in (0, 1) if size[r] == max(size)]
        )
        return float((min(fnat, 1) + 1 / (1 + (irms / 1.5) ** 2) + (1 / (1 + (lrms / 8.5) ** 2)).mean()) / 3), n, fnat

    def overlap(self):
        """Return the highest fraction of atoms near a symmetry copy (4 A) that clash with it (2 A)."""
        operator, worst = [np.append(R, t).tobytes() for _, R, t in self.copies], 0
        for own in set(operator):
            touching = {
                (f[s], r)
                for f in self.interfaces
                if (operator[f[0]] == own) != (operator[f[1]] == own)
                for s in (0, 1)
                for r in f[2][:, s].tolist()
            }
            a, b = (
                np.reshape([self.x[k][r] for k, r in touching if (operator[k] == own) == side], (-1, 3))
                for side in (True, False)
            )
            d = cKDTree(a[np.isfinite(a[:, 0])]).query(b[np.isfinite(b[:, 0])], distance_upper_bound=4)[0]
            worst = max(worst, (d < 2).sum() / max((d < 4).sum(), 1))
        return worst

    def faults(self, s, errors, chain, fnat):
        """Yield the reasons a correct prediction is not strict.

        `errors` and `chain` are per C-alpha, for residues resolved in both structures.
        """
        squares = np.bincount(chain, (errors**2).sum(1), len(self.x)) / np.bincount(chain, minlength=len(self.x)).clip(
            1
        )
        for e in range(len(self.sequences)):
            own, between = (
                squares[self.entity == e],
                [len(f[2]) * ((self.entity[f[0]] == e) != (self.entity[f[1]] == e)) for f in self.interfaces],
            )
            if own.mean() > 10**2 or own.max() > 15**2:
                yield (
                    f"chains of protein {e + 1} have RMSDs of up to {np.sqrt(own.max()):.1f} Angstrom, even after "
                    "rescaling the assembly by up to 5%"
                )
            # With two proteins, this fraction is the same for both, so report it once.
            if fnat @ between < sum(between) / 5 and (e or len(self.sequences) > 2):
                yield (
                    f'only {fnat @ between / sum(between):.0%} of the contacts between protein {e + 1} '
                    'and the rest are predicted'
                )
        if s['largest_piece'] < len(self.x):
            yield f"acceptable interfaces connect only {s['largest_piece']} of its {len(self.x)} chains"
        if s['rmsd'] > 20:
            yield f"its RMSD is {s['rmsd']:.1f} Angstrom and it is {s['size']:.0%} the size of the reference"
        if s['outline'] > 15:
            yield f"its overall shape differs by {s['outline']:.1f} Angstrom"

    def score(self, chains):
        if flaw := 'overlap' * bool(self.overlap() > 0.2) or 'barely touch' * (self.major < 5):
            notes.say(
                f"Chains in the reference {flaw}, so a correct prediction may score poorly. Check the PDB entry "
                "and its symmetry operators."
            )
        s = dict.fromkeys(BARS, False) | (
            self.judge(chains) if self.interfaces else dict(error="No two chains in the reference touch.")
        )
        for fault in s.pop('faults', ()):
            notes.say(f'The prediction counts as correct, but {fault}.')
        if s['paper_bar'] and not s['correct']:
            notes.say(
                "The prediction meets the paper's criteria for large assemblies (paper_bar), but is not correct. Its "
                f"RMSD is {s['rmsd']:.1f} Angstrom."
            )
        return {
            k: round(float(v), 4)
            if isinstance(v, (float, np.floating))
            else v.item()
            if isinstance(v, np.generic)
            else v
            for k, v in s.items()
        }

    def judge(self, chains, h=None):
        some = unit = [c for c in chains if np.isfinite(c[1][:, 1, 0]).sum() >= 12]
        resolved = [x[np.isfinite(x[:, 1, 0] + self.x[np.argmax(self.entity == e)][:, 1, 0]), 1] for e, x in chains]
        if not unit or max(map(len, resolved)) < 8:
            return dict(error='no chain with resolved residues')
        if self.helix:
            unit, h = find_helix(unit, 2.0) or find_helix(unit, 4.0) or (unit, None)
        if h:
            h = dict(
                twist=float(wrap(h['twist'] * np.sign(h['rise']), 360 / int(h['order']))),
                rise=max(abs(float(h['rise'])), 0.05),
                order=int(h['order']),
                dyad=bool(h['dyad']),
            )
            down = int(np.round(np.nanmean(unit[0][1][:, 1, 2]) / h['rise']))
            unit = extend(unit, dict(h, order=1, dyad=False), [-down])
            reach = (
                int(
                    min(
                        (2 * max(np.nanmax(np.abs(x[..., 2])) for _, x in unit) + 10) / h['rise'],
                        400 / len(unit) / h['order'] / (1 + h['dyad']),
                    )
                )
                + 1
            )
            some = extend(unit, h, range(-reach, reach + 1))
        have, need = (
            np.bincount(e, minlength=len(self.sequences))
            for e in ([e for e, _ in (unit if h else chains)], self.entity)
        )
        wrong = (
            ('no helix' if not h else 'wrong copy numbers' * bool((have * need[0] != need * have[0]).any()))
            if self.helix
            else 'wrong number of chains' * bool((have != need).any())
        )
        if wrong:
            ca = [x[np.isfinite(x[:, 1, 0]), 1] for _, x in some]
            return dict(
                error=wrong,
                chains=len(unit),
                clash=clashing(np.concatenate(ca), np.repeat(np.arange(len(ca)), list(map(len, ca)))),
            )
        if h and all(
            np.isfinite([x[:, 1, 0] for c, x in [*unit, *self.sources] if c == e]).all(0).sum() < 8 for e, _ in unit
        ):
            return dict(error='too few residues in common with the reference')
        y, s = self.pair(unit, h) if h else (self.match(chains), dict(same_lattice=True))
        if h:  # find_helix may treat overlapping chains as one, so also check the input chains for clashes.
            s['clash_as_written'] = clashing(
                np.concatenate(resolved), np.repeat(np.arange(len(chains)), list(map(len, resolved)))
            )
        s = self.measure(y, s)
        if not h and s['largest_piece'] < len(y):  # Keep a second pairing only if its RMSD and interfaces are better.
            again = self.match(chains, outwards=True)
            a, b = both(np.concatenate([filled(x[:, 1]) for x in again]), np.concatenate([x[:, 1] for x in self.x]))
            if rms(superpose(a, b)(a), b) < s['rmsd'] - 0.01:
                y, s = max(
                    (y, s),
                    (again, self.measure(again, dict(same_lattice=True))),
                    key=lambda v: [v[1][k] for k in ('arranged', 'largest_piece', 'dockq')],
                )
        if not h and need.max() < 120 and s['tm'] >= 0.8 and s['largest_piece'] < 0.95 * len(y):
            nearest = lambda i, j, c: min(
                (k for k, e in enumerate(self.entity) if k != i and e == self.entity[j]),
                key=lambda k: np.nansum((y[k][c[:, 1], 1] - y[i][c[:, 0], 1]) ** 2),
            )
            found = [
                (f[0], k)
                for f in self.interfaces
                if len(f[2]) >= self.major and self.dockq({f[0]: y[f[0]], f[1]: y[k := nearest(*f[:3])]}, f)[0] >= 0.23
            ]
            if not pieces(len(y), found).any():
                notes.say(
                    "Acceptable interfaces connect all chains, but some interfaces do not count because of how the "
                    "chains were matched. One ring may be twisted against another."
                )
        return s

    def measure(self, y, s):
        chain = np.concatenate([np.full(len(x), i) for i, x in enumerate(y)])
        ca = p, t = [np.concatenate([x[:, 1] for x in v]).astype(float) for v in (y, self.x)]
        ok = np.isfinite(p[:, 0]) & np.isfinite(t[:, 0])
        known = np.isfinite(t[:, 0])
        s = s | dict(coverage=ok.sum() / known.sum(), clash=clashing(p[ok], chain[ok]))
        a, b = both(np.concatenate([filled(x[:, 1]) for x in y]), t)
        b -= b.mean(0)
        a = superpose(a, b)(a)
        shrink = (a * b).sum() / (a * a).sum()
        s.update(rmsd=rms(a, b), rmsd_scaled=rms(a * shrink, b), size=np.sqrt((a * a).sum() / (b * b).sum()))
        p, t, chain, n = p[ok], t[ok] - t[ok].mean(0), chain[ok], known.sum()
        p = superpose(p, t)(p)
        d0, q = 1.24 * (n - 15) ** (1 / 3) - 1.8, p
        for _ in range(12):
            term = 1 / (1 + ((q - t) ** 2).sum(1) / d0**2)
            q = superpose(p, t, term**2)(p)
        s['tm'] = term.sum() / n
        dockq, contacts, fnat = np.array([self.dockq(y, f) for f in self.interfaces]).T
        weight = contacts * [len(f[2]) >= self.major for f in self.interfaces]
        s['dockq_major'] = dockq @ weight / max(weight.sum(), 1)
        s.update(
            dockq=dockq @ contacts / max(contacts.sum(), 1),
            interfaces=int((contacts > 0).sum()),
            acceptable=int((dockq >= 0.23).sum()),
        )
        joined = pieces(
            len(y), [f[:2] for f, d in zip(self.interfaces, dockq) if d >= 0.23 and len(f[2]) >= self.major]
        )
        s['largest_piece'] = int(np.bincount(joined).max())
        # Count clashing chains by AlphaFold3's rule.
        s['flagged_chains'] = flagged_chains(y)
        s['arranged'] = bool(
            s['largest_piece'] >= 0.95 * len(joined) and s['tm'] >= 0.8 and s['coverage'] >= 0.5 and s['same_lattice']
        )
        clash = max(s['clash'], s.get('clash_as_written', 0))
        s['correct'], apart = (
            bool(s['arranged'] and clash <= 0.05),
            not s['flagged_chains'] and clash <= s['clash'] + 0.05,
        )
        if s['correct']:
            s['outline'] = outline(*ca)
            s['faults'] = list(self.faults(s, p * np.clip(shrink, 1 / 1.05, 1.05) - t, chain, fnat))
            if (
                (gone := 1 - s['coverage'])
                and not s['faults']
                and (clash + 2 * gone > 0.05 or not self.measure(list(map(stretched, y, self.x)), s)['strict'])
            ):
                s['faults'] = [
                    (
                        f'it is missing {known.sum() - ok.sum()} of the {known.sum()} resolved residues, '
                        'which is enough to hide an error'
                    )
                ]
        s['strict'] = s['correct'] and not s['faults']
        s.update(
            within5=s['correct'] and s['rmsd'] <= 5,
            accurate=s['correct'] and s['rmsd'] <= 3,
            paper_bar=bool(
                s['tm'] >= 0.8
                and s['acceptable'] >= 0.7 * s['interfaces']
                and apart
                and s['coverage'] >= 0.5
                and s['same_lattice']
            ),
        )
        return s


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('target', 'prediction', 'entry'):
        parser.add_argument(name)
    parser.add_argument('--assembly', default='1', help="assembly ID in the PDB entry (default: 1)")
    parser.add_argument('--helix', action='store_true', help="score as a helix, even if 'group' is not H")
    args = parser.parse_args()
    with open(args.target) as f:
        target = json.load(f)
    sequences = list(dict.fromkeys(e['sequence'] for e in target['entities']))
    helix = target['group'] == 'H' if 'group' in target else bool(target.get('helix') and target['helix'].get('rise'))
    try:
        truth = entry(args.entry, sequences, args.assembly, args.helix or helix)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(truth.score(list(read(args.prediction, sequences)[0].values())) | dict(notes=notes.said)))


if __name__ == '__main__':
    main()
