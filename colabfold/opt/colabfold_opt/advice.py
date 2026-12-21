# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Find inputs that ColabFold treats as done without a result, and warn of likely mistakes."""

import contextlib
import itertools
import os
import re
import zipfile
from pathlib import Path

from . import manifest, report, settings


def _names(names) -> str:
    names = list(dict.fromkeys(map(str, names)))
    return ", ".join(names[:3]) + f" and {len(names) - 3} more" * (len(names) > 3)


def _differ(ours, theirs) -> bool:
    """Return whether two jobs' chains differ.

    An A3M query joins the distinct chains into one string and may contain gaps, so positions with
    gaps are not compared.
    """
    a, b = ((":".join(x) if len(ours) > 1 < len(theirs) else "".join(dict.fromkeys(x))).upper() for x in (ours, theirs))
    return len(a) != len(b) or any(x != y and {x, y} <= set("ACDEFGHIKLMNPQRSTVWY:") for x, y in zip(a, b))


def _lacks_a_structure(archive: Path) -> bool:
    with contextlib.suppress(OSError, zipfile.BadZipFile), zipfile.ZipFile(archive) as held:
        return not any(name.endswith(".pdb") for name in held.namelist())
    return archive.is_file()


def replacing_others(jobs, unaligned, results: str, zipped: bool, clashing=()) -> str:
    """Return the names of jobs that would overwrite another job's results."""
    owners, place = {}, lambda name: manifest._archive(results, name) if zipped else name
    other = (
        lambda ours, theirs: ours[0] != theirs[0]
        or ours[0] in clashing
        or _differ(ours[1], theirs[1])
        or ours[0] in unaligned
        and len(ours[1]) != len(theirs[1])
    )
    return _names(
        job[0]
        for job in jobs
        if other(job, owners.setdefault(place(job[0]), job)) or zipped and manifest._archive_taken(results, job[0])
    )


def without_result(jobs, unaligned, results: Path, options, clashing=()) -> set:
    first, predicts, why = dict(reversed(jobs)), settings.models_per_seed(options) != 0, {}
    for name, chains in jobs:
        if name in clashing or _differ(chains, first[name]) or name in unaligned and len(chains) != len(first[name]):
            why[name, chains] = "another sequence has the same name. Give each sequence a unique name"
        elif settings.AF3_JSON in options:
            if not os.path.exists(results / f"{name}.json"):
                why[name, chains] = "no JSON file was written. See log.txt"
        elif not (predicts or manifest.completion(results, name) or os.path.exists(results / f"{name}.pickle")):
            why[name, chains] = "no alignment was made. See log.txt"
        elif (
            predicts
            and not (results / f"{name}.done.txt").exists()
            and _lacks_a_structure(manifest._archive(results, name))
        ):
            why[name, chains] = (
                "its .result.zip contains no structure. Move that file out of the results folder and run again"
            )
    for reason in dict.fromkeys(why.values()):
        report.emit(
            f"{report.PREFIX} ERROR: no result for {_names(job[0] for job in why if why[job] == reason)}: {reason}"
        )
    return set(why)


def _is_of_another_sequence(a3m: Path, chains) -> bool:
    with contextlib.suppress(OSError, UnicodeError), a3m.open() as file:
        next((line for line in file if line.startswith(">")), None)
        return _differ(["".join(map(str.strip, itertools.takewhile(lambda line: line[0] != ">", file)))], chains)
    return False


def _before(jobs, given: Path, results: Path, options):
    has, value = (lambda flag: settings.flag_present(options, flag)), (lambda flag: settings.flag_value(options, flag))
    first = dict(reversed(jobs))
    if names := _names(name for name, chains in jobs if _differ(chains, first[name])):
        yield f"WARNING: different sequences share a name ({names}), and only one of each will get a result"
    if has(settings.OVERWRITE) and (names := _names(name for name, _ in jobs if manifest.completion(results, name))):
        yield (
            f"NOTE old ranked files for {names} may be left next to the new ones. To avoid this, "
            "use a new results folder"
        )
    if (has("--templates") or has("--pair-mode") or has("--msa-mode") or given.suffix == ".a3m" or given.is_dir()) and (
        names := _names(f.name for name, _ in jobs if (f := results / f"{name}.pickle").exists())
    ):
        yield (
            f"NOTE reusing the alignments and templates saved in {names}. If you have changed them or their options, "
            "use a new results folder"
        )
    if (folder := value("--custom-template-path")) and (
        names := _names(
            cif
            for pdb in Path(folder).glob("*.pdb")
            if (cif := pdb.with_suffix(".cif")).exists() and cif.stat().st_mtime + 60 < pdb.stat().st_mtime
        )
    ):
        yield (
            f"WARNING: {names} is used in place of the newer .pdb file beside it. To use the .pdb, move "
            "the .cif out of that folder"
        )
    if has("--initial-guess") and (
        names := _names(name for name, chains in jobs if len(list(itertools.groupby(chains))) > len(set(chains)))
    ):
        yield (
            f"WARNING: in {names}, identical chains will be moved next to each other. The initial guess must have "
            "its chains in that order"
        )
    if names := _names(
        pdb
        for pdb in (given, *given.glob("*.pdb"))
        if pdb.suffix == ".pdb" and pdb.is_file() and re.search(rb"(?m)^ATOM.{22}[A-Za-z]", pdb.read_bytes())
    ):
        yield f"WARNING: residues with insertion codes in {names} may be left out. Renumber them, or use a FASTA file"


def _results(jobs, results: Path, options):
    # Random sorting with `--jobname-prefix` makes each input's job name unpredictable.
    shuffled = settings.flag_value(options, "--sort-queries-by") == "random" and settings.flag_present(
        options, "--jobname-prefix"
    )
    if not shuffled and (
        names := _names(name for name, chains in jobs if _is_of_another_sequence(results / f"{name}.a3m", chains))
    ):
        yield (
            f"WARNING: the alignment saved for {names} does not match the input sequence, so the result "
            "may be for a different sequence. Use a new results folder, and make sure that any A3M file "
            "starts with the input sequence"
        )


@contextlib.contextmanager
def warning(jobs, given: str, results: str, options):
    told = set()

    def tell(lines):
        # Ignore errors from a bad path or option, which ColabFold reports itself.
        with contextlib.suppress(OSError, ValueError):
            for line in itertools.filterfalse(told.__contains__, lines):
                told.add(line)
                report.emit(f"{report.PREFIX} {line}")

    tell(_before(jobs, Path(given), Path(results), options))
    tell(_results(jobs, Path(results), options))
    yield
    tell(_results(jobs, Path(results), options))
