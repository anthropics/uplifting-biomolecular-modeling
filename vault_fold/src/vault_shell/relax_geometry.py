# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Stereochemistry checks and side-chain repairs for one chain of a shell.

Images are rotations mapping the chain onto other chains.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from third_party.cctbx.validation import RAMACHANDRAN, grid_of, ideal_cb

from .structure import dihedral, unit

BACKBONE = "N H H1 H2 H3 CA HA C O OXT".split()
# Targets and standard deviations from Engh and Huber, 2001. Suffix + or - means the next or previous residue.
BONDS = {
    "N CA": {"any": (1.459, 0.020), "GLY": (1.456, 0.015), "PRO": (1.468, 0.017)},
    "CA C": {"any": (1.525, 0.026), "GLY": (1.514, 0.016), "PRO": (1.524, 0.020)},
    "C O": {"any": (1.229, 0.019), "GLY": (1.232, 0.016), "PRO": (1.228, 0.020)},
    "C N+": {"any": (1.336, 0.023), "GLY": (1.326, 0.018), "PRO+": (1.338, 0.019)},
}
ANGLES = {
    "N CA C": {"any": (111.0, 2.7), "GLY": (113.1, 2.5), "PRO": (112.1, 2.6)},
    "CA C O": {"any": (120.1, 2.1), "GLY": (120.6, 1.8), "PRO": (120.2, 2.4)},
    "CA C N+": {"any": (117.2, 2.2), "GLY": (116.2, 2.0), "PRO+": (117.1, 2.8)},
    "O C N+": {"any": (122.7, 1.6), "GLY": (123.2, 1.7), "PRO+": (121.1, 1.9)},
    "C- N CA": {"any": (121.7, 2.5), "GLY": (122.3, 2.1), "PRO": (119.3, 1.5), "cis": (127.0, 2.4)},
}
BRANCHES = {"ILE": "CG1 CG2", "THR": "OG1 CG2"}
RINGS = {
    "PHE": ["CG CD1 CE1 CZ CE2 CD2"],
    "TYR": ["CG CD1 CE1 CZ CE2 CD2"],
    "HIS": ["CG ND1 CE1 NE2 CD2"],
    "PRO": ["N CA CB CG CD"],
    "TRP": ["CG CD1 NE1 CE2 CD2", "CD2 CE2 CZ2 CH2 CZ3 CE3"],
}


class Chain:
    def __init__(self, atoms, bonds=()):
        self.name, self.element, self.bonds = atoms.name, atoms.element, np.array(bonds, int).reshape(-1, 2)
        self.number, first, self.owner = np.unique(atoms.number, return_index=True, return_inverse=True)
        self.residue = atoms.residue[first]
        self.linked = np.diff(self.number) == 1
        self.heavy = (self.element != "H") & (self.name != "OXT")
        self.side = ~np.isin(self.name, BACKBONE)
        self.index = {key: i for i, key in enumerate(zip(self.owner.tolist(), self.name.tolist()))}

    def atoms(self, k, names):
        return [self.index[k + name.endswith("+") - name.endswith("-"), name.rstrip("+-")] for name in names.split()]

    def backbone(self, xyz, names):
        """Return backbone positions per residue, NaN across chain breaks."""
        points = {name: xyz[self.name == name] for name in ("N", "CA", "C", "O")}
        for name, step in ("N+", -1), ("C-", 1), ("CA-", 1):
            points[name] = np.roll(points[name[:-1]], step, axis=0)
            points[name][~(np.r_[False, self.linked] if step == 1 else np.r_[self.linked, False])] = np.nan
        return [points[name] for name in names.split()]

    def omega(self, xyz):
        return np.abs(dihedral(*self.backbone(xyz, "CA- C- N CA")))

    def residues_of(self, atoms):
        return np.isin(np.arange(len(self.number)), self.owner[atoms])


def widen(residues, by):
    return np.convolve(residues, np.ones(2 * by + 1))[by:-by] > 0


def read_grids(directory):
    grids = np.zeros((len(RAMACHANDRAN), 180, 180))
    for grid, name in zip(grids, RAMACHANDRAN):
        paths = sorted(directory.rglob(f"rama8000-{name}.data"))
        if not paths:
            raise ValueError(
                f"Could not find rama8000-{name}.data in {directory}. "
                "Clone https://github.com/rlabduke/reference_data (commit 5ee6875) and pass it with --top8000."
            )
        rows = np.loadtxt(paths[0])
        grid[tuple(((rows[:, :2] + 179) / 2).round().astype(int).T)] = rows[:, 2]
    return grids


def interpolate(grid, phi, psi):
    (i, f), (j, g) = divmod((phi + 179.0) / 2.0, 1), divmod((psi + 179.0) / 2.0, 1)
    (a, b), (c, d) = [[grid[(i.astype(int) + di) % 180, (j.astype(int) + dj) % 180] for di in (0, 1)] for dj in (0, 1)]
    return (a * (1 - f) + b * f) * (1 - g) + (c * (1 - f) + d * f) * g


def strained(chain, xyz, angles):
    """Flag residues whose backbone bond lengths, and optionally angles, are far from ideal."""
    proline = chain.residue == "PRO"
    kinds = {
        "any": ...,
        "GLY": chain.residue == "GLY",
        "PRO": proline,
        "PRO+": np.r_[proline[1:], False],
        "cis": proline & (chain.omega(xyz) < 90),
    }
    found = np.zeros(len(proline), bool)
    for names, targets in (BONDS | ANGLES if angles else BONDS).items():
        target, deviation = np.empty((2, len(proline)))
        for kind, values in targets.items():
            target[kinds[kind]], deviation[kinds[kind]] = values
        a, b, *c = chain.backbone(xyz, names)
        value = (
            np.degrees(np.arccos((unit(a - b) * unit(c[0] - b)).sum(1).clip(-1, 1)))
            if c
            else np.linalg.norm(a - b, axis=1)
        )
        off = np.abs(value - target) / deviation > (5 if c else 4)
        found |= off | np.roll(off, ("+" in names) - ("-" in names))
    return found


def outliers(chain, xyz, grids):
    """Return residues with twisted peptide bonds, Ramachandran outliers, or CBs 0.25 A or more from ideal."""
    omega = chain.omega(xyz)
    twisted = (omega >= 30) & (omega < 150)
    found = twisted | np.roll(twisted, -1)
    phi, psi = (dihedral(*chain.backbone(xyz, names)) for names in ("C- N CA C", "N CA C N+"))
    which = grid_of(chain, (chain.residue == "PRO") & (omega < 90))
    for k, least in enumerate(RAMACHANDRAN.values()):
        these = (which == k) & np.isfinite(phi + psi)
        found[these] |= interpolate(grids[k], phi[these], psi[these]) < least
    is_cb = chain.name == "CB"
    found[chain.owner[is_cb]] |= np.linalg.norm(ideal_cb(chain, xyz)[chain.owner[is_cb]] - xyz[is_cb], axis=1) >= 0.25
    return found


def clashes(chain, xyz, images, limit=3.0, polar_limit=2.4):
    """Return the chain's atom index for each heavy-atom clash with a symmetry mate."""
    heavy = np.flatnonzero(chain.heavy)
    polar = np.isin(chain.element[heavy], ["N", "O"])
    others = cKDTree(np.reshape([xyz[heavy] @ image.T for image in images], (-1, 3)))
    pairs = cKDTree(xyz[heavy]).sparse_distance_matrix(others, limit, output_type="ndarray")
    return heavy[pairs["i"][~(polar[pairs["i"]] & polar[pairs["j"] % len(heavy)]) | (pairs["v"] < polar_limit)]]


def summary(chain, xyz, images, grids):
    backbone = (strained(chain, xyz, angles=True) | outliers(chain, xyz, grids)).sum()
    cis = ((chain.omega(xyz) < 30) & (chain.residue != "PRO")).sum()
    return (
        f"{backbone} residues with bad backbone geometry, {cis} non-proline cis peptides, "
        f"{len(clashes(chain, xyz, images, 2.2, 2.2))} contacts under 2.2 A with other chains"
    )


def surroundings(chain, xyz, residues, images):
    tree = cKDTree(xyz[chain.heavy & residues[chain.owner]])
    distance = np.min(
        [tree.query(xyz @ image.T, distance_upper_bound=4.5)[0] for image in [np.eye(3), *images]], axis=0
    )
    return chain.residues_of(chain.heavy & (distance < 4.5))


def pierced(chain, xyz, images):
    ends = np.concatenate([xyz[chain.bonds] @ image.T for image in [np.eye(3), *images]])
    tree, found = cKDTree(ends.mean(1)), np.zeros(len(chain.number), bool)
    for k, residue in enumerate(chain.residue):
        for ring in (chain.atoms(k, names) for names in RINGS.get(residue, ())):
            centre = xyz[ring].mean(0)
            corners, following = xyz[ring] - centre, xyz[np.roll(ring, -1)] - centre
            normal = np.cross(corners, following).sum(0)
            for j in tree.query_ball_point(centre, 2.2):
                bond, (a, b) = chain.bonds[j % len(chain.bonds)], ends[j] - centre
                own = j < len(chain.bonds) and ((chain.owner[bond] == k).all() or np.isin(bond, ring).any())
                if not own and (a @ normal) * (b @ normal) < 0:
                    crossing = a + (b - a) * (a @ normal) / ((a - b) @ normal)
                    if (np.cross(following - corners, crossing - corners) @ normal > 0).all():
                        found[[k, chain.owner[bond].min()]] = True
    return found


def mirrored(points, origin, normal):
    normal = unit(normal)
    return points - 2 * np.outer((points - origin) @ normal, normal)


def repair_centres(chain, xyz, tolerance=None):
    """Fix inverted chiral centers and, given a tolerance, misplaced CBs.

    Return the new coordinates and a mask of changed residues.
    """
    xyz, ideal, mended = xyz.copy(), ideal_cb(chain, xyz), np.zeros(len(chain.number), bool)
    for k in np.flatnonzero(chain.residue != "GLY"):
        own = chain.owner == k
        side = own & chain.side
        n, ca, c, cb = xyz[chain.atoms(k, "N CA C CB")]
        normal = np.cross(n - ca, c - ca)
        inverted = ((cb - ca) @ normal) * ((ideal[k] - ca) @ normal) < 0
        mended[k] = (
            inverted if tolerance is None or chain.residue[k] == "PRO" else np.linalg.norm(ideal[k] - cb) > tolerance
        )
        if mended[k] and chain.residue[k] == "PRO":
            ring = own & (chain.side | (chain.name == "HA"))
            xyz[ring] = mirrored(xyz[ring], ca, normal)
        elif mended[k]:
            xyz[side] = Rotation.align_vectors(unit(ideal[k] - ca), unit(cb - ca))[0].apply(xyz[side] - cb) + ideal[k]
            xyz[own & (chain.name == "HA")] = ca - 1.09 * unit(unit(n - ca) + unit(c - ca) + unit(ideal[k] - ca))
        if chain.residue[k] in BRANCHES:
            cb, first, second = xyz[chain.atoms(k, "CB " + BRANCHES[chain.residue[k]])]
            if (ca - cb) @ np.cross(first - cb, second - cb) < 0:
                branches = side & (chain.name != "CB")
                xyz[branches] = mirrored(xyz[branches], cb, np.cross(cb - ca, unit(first - cb) + unit(second - cb)))
                mended[k] = True
    return xyz, mended


def rebuild_side_chains(chain, xyz, residues, images):
    """Rotate side chains about CA-CB in 20-degree steps to minimize overlap."""
    xyz, targets = xyz.copy(), np.flatnonzero(residues & ~np.isin(chain.residue, ["ALA", "GLY", "PRO"])).tolist()
    ca = xyz[chain.name == "CA"]
    near, *near_in_image = (
        chain.heavy & (cKDTree(ca[targets]).query(ca @ image.T)[0] < 14)[chain.owner] for image in [np.eye(3), *images]
    )
    others = [xyz[these] @ image.T for these, image in zip(near_in_image, images)]
    angles = np.radians(np.arange(0, 360, 20))
    for k in 2 * targets:
        moving = (chain.owner == k) & chain.heavy & chain.side & (chain.name != "CB")
        a, b = xyz[chain.atoms(k, "CA CB")]
        poses = [Rotation.from_rotvec(angle * unit(b - a)).apply(xyz[moving] - b) + b for angle in angles]
        distance = cKDTree(np.vstack([xyz[near & (chain.owner != k)], *others])).query(poses)[0]
        xyz[moving] = poses[
            np.argmin((np.maximum(0, 3.4 - distance) ** 2).sum(1) + 1e-3 * np.minimum(angles, 2 * np.pi - angles))
        ]
    for atom in np.flatnonzero(np.isin(chain.owner, targets) & chain.heavy & chain.side):
        partners = np.sort(chain.bonds[:, ::-1][chain.bonds == atom])
        away = unit(xyz[atom] - xyz[partners[chain.heavy[partners]]].mean(0))
        across = unit(np.cross(away, [0.37, 0.61, 0.70]))
        for hydrogen, angle in zip(partners[~chain.heavy[partners]], 2 * np.pi * np.arange(3) / 3):
            xyz[hydrogen] = xyz[atom] + unit(
                away + 0.9 * (np.cos(angle) * across + np.sin(angle) * np.cross(away, across))
            )
    return xyz
