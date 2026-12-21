# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Download the PDB entries in library.tsv and build the template library: python -m shell_fold.build FOLDER"""

import argparse
import gzip
import io
import pathlib
import urllib.request

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import groups, score
from .sampler import nearest_rotation


def read(path, assembly, entities):
    """Yield each entity's resolved span: sequence and N, CA, C, CB [chains, residues, 4, 3]."""
    rows = score.table(gzip.decompress(path.read_bytes()).decode(), "entity_poly")
    sequences = [
        "".join(r["pdbx_seq_one_letter_code_can"].split()) for e in entities for r in rows if r["entity_id"] == e
    ]
    chains = score.entry(path, sequences, assembly).chains()
    for e, sequence in enumerate(sequences):
        x = np.array(
            [
                np.stack([x[:, 0], x[:, 1], x[:, 2], np.where(np.isnan(x[:, 4]), x[:, 1], x[:, 4])], 1)
                for f, x in chains
                if f == e
            ],
            float,
        )
        start, end = np.flatnonzero(np.isfinite(x[:, :, 1, 0]).any(0))[[0, -1]]
        yield sequence[start : end + 1], x[:, start : end + 1]


def frame(ops):
    v = np.array(sorted(Rotation.from_matrix(ops).as_rotvec(), key=np.linalg.norm))
    twos = np.r_[v, -v][np.tile((np.linalg.norm(v, axis=1) > 3) & (np.abs(v @ groups.normal(v[1])) < 3), 2)]
    y = np.cross(v[1], twos[np.argmax(twos @ v[1])])
    return groups.normal(np.array([np.cross(y, v[1]), y, v[1]]))


def symmetry(parts):
    """Return symmetry rotations sorted by fit, per-chain CA segment centroids, and the center."""
    marks = [
        np.stack([x[:, s, 1].mean(1) for s in np.array_split(np.flatnonzero(np.isfinite(x[:, :, 1, 0]).all(0)), 6)], 1)
        for x in parts
    ]
    centre = marks[0].mean((0, 1))
    p, found = marks[0] - centre, {}
    for R in nearest_rotation(p[0].T @ p):
        for _ in range(3):
            off, to = cKDTree(p.reshape(-1, 18)).query((p @ R).reshape(-1, 18))
            R = nearest_rotation(p.reshape(-1, 3).T @ p[to].reshape(-1, 3))
        found[to[0]] = min(found.get(to[0], (np.inf,)), (off.mean(), R), key=lambda f: f[0])
    return [R for _, R in sorted(found.values(), key=lambda f: f[0])], marks, centre


def placed(x, T):
    """Return (misfit, first lattice index, chains ordered as in `groups.places`)."""
    first, ops = (T - len(x)) * (len(x) > 1), groups.rotations("I")
    y = x[:, None, None, np.flatnonzero(np.isfinite(x[:, :, 1, 0]).all(0))[::5], 1] @ (
        ops.mT[:, None] @ groups.places(*groups.lattice(T))[first : first + len(x)]
    )
    y = y.reshape(-1, *y.shape[2:])
    off = np.sqrt(((y - y[groups.normal(y[:, -1].mean(1))[:, 2].argmax(), -1]) ** 2 @ [1, 1, 0.2]).mean(-1))
    k, g = np.divmod(off.argmin(0), 60)
    return off.min(0).mean() + 99 * (len(set(k)) < len(x)), first, x[k] @ ops[g, None].mT


def write(path, data):
    """Write atomically, replacing any symlink at the path."""
    (part := pathlib.Path(f"{path}.part")).unlink(missing_ok=True)
    with part.open("xb") as f:
        f.write(data)
    part.replace(path)


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    shells = {}
    for code, assembly, group, entities in filter(
        None, map(str.split, pathlib.Path(__file__).with_name("library.tsv").read_text().splitlines())
    ):
        print(code, flush=True)
        if not (path := folder / f"{code}.cif.gz").exists():
            data = urllib.request.urlopen(f"https://files.rcsb.org/download/{path.name}", timeout=60).read()
            gzip.decompress(data)  # Fail on a corrupt download before saving it.
            write(path, data)
        (sequences, parts), ops, chains = zip(*read(path, assembly, entities.split(","))), groups.rotations(group), []
        turns, marks, centre = symmetry(parts)
        Q = frame(turns[: len(ops)]).T @ frame(ops)
        for x, p in zip(parts, marks):
            p = (p - centre) @ Q
            orbit = cKDTree(p.reshape(-1, 18)).query((p @ ops[:, None]).reshape(len(ops), -1, 18))[1]
            chains.append(
                (
                    x[np.unique(np.take_along_axis(orbit, (p.mean(1) @ [0.3, 0.5, 0.7])[orbit].argmax(0)[None], 0))]
                    - centre
                )
                @ Q
            )
        if len(parts) != len(entities.split(",")) or any(
            len(x) != len(unit) * len(ops) for x, unit in zip(parts, chains)
        ):
            raise SystemExit(
                f"{code}: assembly {assembly} does not match group {group} and entities {entities} in library.tsv"
            )
        n = len(chains[0])
        T = next(
            (
                T
                for T in (n, n + (n > 1))
                if group == "I" and groups.lattice(T) and (T > 1 or len(chains) == 1) and placed(chains[0], T)[0] < 10
            ),
            0,
        )
        first, chains = zip(
            *(fit[1:] if T and len(x) in (T, T - 1, 1) and (fit := placed(x, T))[0] < 15 else (T, x) for x in chains)
        )
        shells[code] = io.BytesIO()
        np.savez_compressed(shells[code], *map(np.float32, chains), group=group, sequences=sequences, T=T, first=first)
    for code, shell in shells.items():  # Save only after every entry succeeds.
        write(folder / f"{code}.npz", shell.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=pathlib.Path, help="output folder; entries already there as CODE.cif.gz are not downloaded again"
    )
    main(parser.parse_args().folder)
