# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Predict a symmetric protein assembly: python -m shell_fold TARGET.json --weights FOLDER --out FOLDER"""

import argparse
import contextlib
import copy
import errno
import fcntl
import gzip
import io
import itertools
import json
import os
import pathlib
import sys
import tempfile
import time
import zipfile

import numpy as np

from . import (
    choice,
    ends,
    engines,
    extras,
    faults,
    groups,
    helices,
    inputs,
    judge,
    library,
    nets,
    notes,
    rings,
    tangles,
)
from .search import Search

THREE = dict(
    zip(
        "ARNDCQEGHILKMFPSTWYV",
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    )
)
COLUMNS = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_entity_id label_seq_id auth_seq_id "
    "occupancy B_iso_or_equiv label_asym_id auth_asym_id Cartn_x Cartn_y Cartn_z pdbx_PDB_ins_code pdbx_PDB_model_num"
)


def write(path, chains, shell, X):
    """Write X [rotations, atoms, 3] as gzipped mmCIF with pLDDT as B-factor."""
    if not np.isfinite(X).all():
        raise FloatingPointError("The predicted coordinates contain NaN or infinite values.")
    unit, first = shell.unit, [c.start + 1 for c in chains]
    atoms = [
        f"{el} {name} . {THREE[c.sequence[r]]} {e + 1} {r + first[e]} {r + first[e]} 1"
        for e in unit.entities
        for c in [chains[e]]
        for r, name, el in zip(c.residue, c.name, c.element)
    ]
    names = [chr(65 + k % 26) * (1 + k // 26) for k in unit.chain[unit.residue].tolist()]
    lines = "".join(
        f"ATOM %d {atom} {100 * p:.0f} {name}# {name}# %.3f %.3f %.3f ? 1\n"
        for atom, p, name in zip(atoms, shell.plddt[unit.residue], names)
    )
    with open(path, "xb") as raw, io.TextIOWrapper(gzip.GzipFile("assembly.cif", "wb", 1, raw)) as f:
        f.write("data_shell_fold\nloop_\n" + "".join(f"_atom_site.{column}\n" for column in COLUMNS.split()))
        for g, x in enumerate(X):
            f.write(
                lines.replace("#", str(g + 1)) % tuple(np.c_[g * len(x) + np.arange(len(x)) + 1, x].ravel().tolist())
            )


@contextlib.contextmanager
def locked(folder):
    """Serialize runs that share a folder, waiting at most ten seconds, and yield whether this run got its turn.

    The wait is bounded because a killed run can leave its lock file behind. Only a live run holds a flock on it.
    """
    for _ in range(100):
        with contextlib.suppress(OSError):
            (lock := folder / "result.lock").touch(exist_ok=False)
            break
        time.sleep(0.1)
    with contextlib.ExitStack() as stack:
        try:
            stack.callback(os.close, file := os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            turn = os.path.samefile(file, lock)
        except OSError as error:  # Any other error means that flock cannot be used here.
            turn = error.errno not in (errno.EAGAIN, errno.ENOENT, errno.ESTALE)
        if turn:
            stack.callback(lock.unlink, missing_ok=True)
        yield turn


def set_aside(folder):
    """Rename an earlier result so it is not overwritten or mistaken for a failed run's output."""
    suffix = next(free for n in itertools.count(1) if not any(folder.glob("*" + (free := ".old" + str(n) * (n > 1)))))
    for older in filter(os.path.lexists, (folder / "result.json", folder / "assembly.cif.gz")):
        older.replace(f"{older}{suffix}")


def command_line():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=pathlib.Path)
    parser.add_argument(
        "--weights",
        type=pathlib.Path,
        required=True,
        help="folder with the kits' weights, in subfolders named openfold3 and esmfold2",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=engines.NAMES,
        default=engines.NAMES,
        help=(
            "models to search with (default: both); the first makes the final prediction unless "
            "the other is more confident"
        ),
    )
    parser.add_argument(
        "--rounds", type=int, default=8, help="search budget (default: 8, which allows 4 to 6 rounds per search)"
    )
    parser.add_argument(
        "--keep-ends",
        action="store_true",
        help=(
            "fold the full sequences instead of trimming common tags, and ends that do not appear to be part of the "
            "assembly (this can make the result worse)"
        ),
    )
    parser.add_argument(
        "--library",
        type=pathlib.Path,
        nargs="+",
        help=(
            "known shells to try first as templates: the .npz files from shell_fold.build (groups T, O and I only). "
            "If one is used, the result is a homology model and tends to copy its state and handedness"
        ),
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="for possible procapsids: prefer a compact lattice, and do not expand it or rebuild its N-terminal arms",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def checked(parser, args):
    """Read and validate the target and options, and set the search lattice."""
    try:
        target = inputs.read(args.target.read_text())
    except ValueError as error:
        parser.error(f"{args.target}: {error}")
    if unknown := set("".join(e["sequence"] for e in target["entities"])) - set(THREE):
        parser.error(f"sequences may contain only the 20 standard amino acids, in upper case; found {sorted(unknown)}")
    if args.rounds < 1 or args.seed < 0:
        parser.error("--rounds must be 1 or more, and --seed 0 or more")
    for option in "--engines", "--library":
        if sum(word.startswith(option[:3]) for word in sys.argv) > 1:
            notes.say(f"Only the last {option} is used. To pass several values, list them after a single flag.")
    if args.library and (target.get("group") not in ("T", "O", "I") or args.engines[0] != "openfold3"):
        parser.error("--library requires group T, O or I, with openfold3 as the first engine")
    if wrong := [str(path) for path in args.library or () if path.suffix != ".npz" or not zipfile.is_zipfile(path)]:
        parser.error(f"--library expects .npz files from shell_fold.build, but got {wrong[0]}")
    Search.lattice = None
    if target.get("lattice") is not None:
        given, copies = str(target["lattice"]).removesuffix(".0"), [e.get("copies", 0) for e in target["entities"]]
        if target.get("group") != "I" or max(copies) < 3:
            # Allow a T number that these chains can have anyway, such as 1, or 3 for a pseudo-T=3 shell.
            if given not in map(str, range(1 + max(3, sum(copies)))):
                parser.error("'lattice' requires group I and a protein with at least 3 copies")
            inputs.ignore(target, "lattice", "it requires group I and a protein with at least 3 copies")
        elif given in (lattices := {str(T): T for T in [*nets.lattices(copies[0]), 0]}):
            Search.lattice = lattices[given]
        elif any(given == str(T) for n in copies for T in nets.lattices(n)):
            inputs.ignore(target, "lattice", "it does not fit the first protein. List the main protein first")
        else:
            parser.error(
                f"'lattice' does not fit the first protein's copy number. Allowed values: {', '.join(lattices)} (no "
                "lattice). The main protein must be listed first, and handedness is set with 'hand'"
            )
    if missing := [name for name in args.engines if not any(args.weights.glob(f"{name}/*"))]:
        parser.error(f"{args.weights} has no weights for {' or '.join(missing)}. See Install in shell_fold/README.md.")
    return target


def note_cuts(search, lengths, kept, gone):
    if isinstance(search, library.Search):
        gone = ends.outside(kept := [(c.start, c.start + len(c.sequence)) for c in search.chains], lengths)
    for e, a, b in ends.outside(kept, lengths, 1):
        text = f"Residues {a + 1} to {b} of protein {e + 1} were trimmed"
        if (e, a, b) in gone:
            notes.say(f"{text}, but they may include a domain that is part of the assembly.")
        elif search.unit.T and a == 0 and b >= 25:
            notes.say(f"{text}, but they may be part of an ordered N-terminal arm.")
        else:
            notes.show(f"{text}.")


def note_doubts(search, shell, T):
    """Warn about possible problems with a prediction, and lower its score if it could mislead."""
    if T > 25:
        notes.say(f"A T = {T} lattice may be built incorrectly near the five-fold axes. Check the chains there.")
    if (
        later := T
        and shell.score < 0.6
        and [
            str(e + 1)
            for e, n in sorted(search.extras.items())
            if n == search.whole.entities.count(search.unit.entities[0])
        ]
    ):
        notes.say(
            f"The lattice search did not include protein {' or '.join(later)}, which was added afterwards. If the "
            "shell needs it to hold together, the result may be wrong."
        )
    for stretch in search.swapped:
        notes.say(
            "Residues %d to %d of protein %d may be swapped between neighboring chains, since the search found more "
            "than one way to connect them. Compare with other seeds." % stretch
        )
    if search.dropped:
        notes.say(
            "Residues %d to %d of protein %d could not be placed on the shell and were trimmed. They may be a "
            "propeptide or part of an ordered N-terminal arm." % search.dropped
        )
    if search.mature and not search.strained:
        notes.say("Assuming a mature shell. If you expect a procapsid, run again with --compact and compare.")
    if nets.scarce(search, shell) and shell.score > 0.5:
        notes.say(
            f"The score was lowered from {shell.score:.3f} to 0.5 because a minor protein has fewer copies than the "
            "main one. The minor protein's sites were chosen heuristically among similar ones, and may be wrong even "
            "if the models are confident."
        )
        shell.score = 0.5
    wide = isinstance(shell.unit, helices.Helix) and (shell.x[:, :2] ** 2).sum(1).mean() > 50**2
    if wide and not shell.unit.given and (score := shell.score) > 0.5:
        shell.score = 0.5 + (score - 0.5) / 10  # Unlike a cap, this still ranks seeds.
        notes.say(
            f"The score was lowered from {score:.3f} to {shell.score:.3f} because the guessed symmetry of a tube this "
            "wide is often wrong, even if the model is confident."
        )
    if not shell.from_noise:
        notes.say(
            "The model could not reproduce the search result from noise and had to start from its coordinates, so "
            "the prediction is probably wrong. Try another --seed."
        )
    if search.strained:
        notes.say(
            "Confidence in this lattice is low, and the search also found a more compact one. If you expect a "
            "procapsid, run again with --compact and compare."
        )
    if search.group in ("T", "O", "I") and shell.score >= 0.6 and shell.link < shell.plddt.mean() / 2:
        notes.say(
            "The model is much less confident in this shell's weakest interface than in its chains, so the assembly "
            "may be wrong despite its score. When the symmetry is known, most such predictions are still correct. "
            "Compare with other seeds."
        )
    if search.attempt(nets.other_side, search, shell, 0.04):
        notes.say(
            "The shell may be inside out: the search could not tell which side faces outward. Compare with other seeds."
        )


def untangled(search, shell, X):
    if not np.any(found := search.attempt(judge.tangled, search.chains, shell.unit, X)):
        return X
    Y = search.attempt(tangles.refolded, search, shell, X)
    unit, res = shell.unit, np.flatnonzero(found.any(0))
    entity, place = np.take(unit.entities, unit.chain[res]), res - unit.first[unit.chain[res]]
    for e in np.unique(entity):
        some = search.chains[e].start + 1 + np.unique(place[entity == e])
        parts = np.split(some, np.flatnonzero(np.diff(some) > 12) + 1)
        where = f"Residues {', '.join(f'{part[0]} to {part[-1]}' for part in parts)} of protein {e + 1}"
        notes.say(
            (
                f"{where} have overlapping atoms or distorted bonds in some or all copies, so their "
                "coordinates are unreliable."
            )
            if Y is None
            else (
                f"{where} clashed or were distorted, so some low-confidence residues were refolded after scoring. "
                "Their coordinates are unreliable, and some or all copies may still clash."
            )
        )
    return X if Y is None else Y


def main():
    parser = command_line()
    args, began, faults.count, notes.said = parser.parse_args(), time.time(), 0, []
    if args.out.is_dir():
        with locked(args.out) as turn:
            if turn:
                set_aside(args.out)
    target = checked(parser, args)
    group, copies, lengths = (
        target.get("group"),
        [e.get("copies") for e in target["entities"]],
        [len(e["sequence"]) for e in target["entities"]],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    tempfile.TemporaryFile(dir=args.out).close()  # Fail early if --out is not writable.
    models = [engines.Later(name, args.weights / name) for name in args.engines]
    entities = [(e["sequence"], inputs.alignment(args.target.parent / e["msa"])) for e in target["entities"]]
    notes.show("Loading models...")
    for model in models:
        model.load(entities)
        model.first = models[0]
    if max(lengths) > (most := models[0].most_tokens - 256):
        parser.error(f"a chain may have at most {most} residues")

    uncut, gone = [(0, n) for n in lengths], []
    kept = uncut if args.keep_ends else ends.found(models, args.seed, gone.extend, group)
    whole, models = ([ends.Cut(model, some) for model in models] for some in (uncut, kept))

    def searching(group, copies):
        search = {"H": helices.Search, "C": rings.Search, "D": rings.Search}.get(group[0], Search)(
            models, group, copies, args.seed
        )
        search.unit.given = target.get("helix")
        search.hand = {"laevo": 1, "dextro": -1}[target.get("hand", "laevo")]
        search.keep_ends = args.keep_ends
        return search

    def predicted(search):
        return search, *search.run(args.rounds)

    Search.compact = args.compact
    search = searching(group, copies) if group else choice.Scout(models, args.seed)
    if group == "I":
        for text in nets.doubts(search, copies):
            notes.say(
                text
                + " With --library, a template's arrangement may be used instead, unless it conflicts with 'lattice'."
                * bool(args.library)
            )
    if args.library:  # Give each search attempt its own copy, since its chains may be trimmed.
        notes.show("Trying templates...")
        search, shell, X = library.predict(
            lambda: predicted(copy.copy(search)), args.library, not args.keep_ends, search.hand, whole,
            group, copies, args.seed,
        )
    elif group:
        search, shell, X = predicted(search)
    else:
        notes.show("Choosing a symmetry...")
        scout = search
        search, shell, X = scout.predict(scout.choose(), searching, predicted)

    note_cuts(search, lengths, kept, gone)
    extras.warn(search)
    inputs.unmet(target, search)
    T = 0 if isinstance(search, library.Search) else search.unit.T
    note_doubts(search, shell, T)
    write(part := args.out / f"{os.urandom(8).hex()}.part", search.chains, shell, untangled(search, shell, X))
    result = {
        "score": shell.score,
        "weakest_interface": shell.link,
        "plddt": shell.plddt.mean(),
        "seconds": time.time() - began,
    }
    course = {"from_noise": shell.from_noise, "rounds": search.state.rounds, "failed_steps": faults.count} | getattr(
        search, "source", {}
    )
    course["residues"] = [[c.start + 1, c.start + len(c.sequence)] for c in search.chains]
    if isinstance(shell.unit, helices.Helix):
        course["helix"] = shell.unit.symmetry()
    if T:
        # A flipped chiral lattice has the opposite hand.
        flipped = groups.handed(T) and X[0, 0] @ groups.places(1, 0)[0, :, 2] < 0
        course["lattice"] = dict(zip("Thk", (T, *groups.lattice(T)[:: -search.hand if flipped else search.hand])))
    if not group:
        course["symmetries"] = [{"group": group, "copies": copies} for group, copies in scout.chosen[:3]]
    with locked(args.out) as turn:
        prefix = "" if turn else f"{part.stem}-"
        if turn:
            set_aside(args.out)  # Another run may have finished meanwhile.
        else:
            notes.say(f"Another run is still writing to --out, so this run's file names begin with {part.stem}.")
        # Rename only once complete, so an interrupted run leaves no partial assembly.cif.gz.
        assembly = part.replace(args.out / f"{prefix}assembly.cif.gz")
        with open(args.out / f"{prefix}result.json", "x") as f:  # Exclusive create does not follow a symlink.
            f.write(
                json.dumps({k: round(float(v), 3) for k, v in result.items()} | course | {"notes": notes.said}) + "\n"
            )
    notes.show(f"Wrote {assembly} (score {shell.score:.3f})")
    return 3 if faults.count else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        if faults.spoils(error):  # Normal interpreter shutdown can hang after such errors.
            faults.caught(error)
        raise
