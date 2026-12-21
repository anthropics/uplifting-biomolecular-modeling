# Restates code from Genie 3's runner.py.
# Modified by Anthropic PBC (last changed 2026-12-16): rewrites the code that saves
# scaffold_info.tsv and rewards.csv as two functions.
"""Helpers for the files in a run's output directory."""

from __future__ import annotations

import contextlib
import csv
import fcntl
import itertools
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

UNCONDITIONAL = "unconditional"  # Unconditional designs go in <out>/pdbs/, as in postprocess.py:69-82.


def pdb_dir(out_dir: str, problem: str) -> str:
    """Return a problem's PDB directory.

    Target and motif problems use upstream's layout, as in postprocess.py:108,150.
    """
    return os.path.join(out_dir, "pdbs") if problem == UNCONDITIONAL else os.path.join(out_dir, problem, "pdbs")


def problem_dirs(out_dir: str, problems: Optional[List[str]] = None) -> List[str]:
    if problems:
        return [p for p in problems if os.path.isdir(pdb_dir(out_dir, p))]
    if not os.path.isdir(out_dir):
        return []
    found = sorted(d for d in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, d, "pdbs")))
    if os.path.isdir(os.path.join(out_dir, "pdbs")):
        found.append(UNCONDITIONAL)
    return found


def beam_rewards(out_dir: str, problems: Optional[List[str]], since: float) -> List[str]:
    """Return beam search rewards from tables written since `since`."""
    return [
        row["reward"]
        for problem in problem_dirs(out_dir, problems)
        for table in Path(out_dir, problem, "jobs").glob("*/rewards.csv")
        if table.stat().st_mtime >= since
        for row in csv.DictReader(table.read_text().splitlines())
    ]


def write_rewards(out_dir: str, problems: Optional[List[str]]) -> None:
    """Rebuild rewards.csv files, as upstream's runner.py does in on_test_end."""
    for problem in problem_dirs(out_dir, problems):
        summaries = sorted(Path(out_dir, problem, "jobs").glob("*/summary.json"))
        if rows := [row for file in summaries for row in json.loads(file.read_text())]:
            with open(Path(out_dir, problem, "rewards.csv"), "w", newline="") as table:
                writer = csv.DictWriter(table, ["index", "sample", "rank", "reward", "i_pae", "iptm", "ptm", "plddt"])
                writer.writeheader()
                writer.writerows(sorted(rows, key=lambda row: row["index"]))


def _read(path: Path) -> str:
    """Return a file's text, or "" if it is missing."""
    try:
        return path.read_text()
    except (FileNotFoundError, NotADirectoryError):
        return ""


def replace(source, target) -> None:
    """Rename a text file, or copy it where that fails."""
    try:
        os.replace(source, target)
    except OSError:
        with open(source) as old, open(target, "w") as new:
            new.write(old.read())
        os.remove(source)


def write_scaffold_info(out_dir: str, layouts: Dict[str, str]) -> None:
    """Add motif design rows to `<problem>/scaffold_info.tsv`.

    Upstream's runner.py does this in on_test_end.
    """
    header = "problem\tname\tconfig\n"
    for problem, names in itertools.groupby(layouts, lambda name: name.rsplit("_", 1)[0]):
        folder = Path(out_dir, problem)
        table, new = folder / "scaffold_info.tsv", folder / f".{os.urandom(8).hex()}"
        with contextlib.ExitStack() as held:
            try:  # Serialize concurrent writers where locks are supported.
                fcntl.flock(held.enter_context(open(folder / ".lock", "a")), fcntl.LOCK_EX)
            except OSError:
                pass
            earlier = _read(table).partition(header)[2].splitlines()
            rows = {row.split("\t")[1]: row for row in earlier if row.count("\t") == 2}
            for name in names:
                rows[name] = f"{problem}\t{name}\t{layouts[name]}"
            new.write_text(header + "".join(rows[name] + "\n" for name in sorted(rows)))
            replace(new, table)


def keep_copies(out_dir: str, written: Dict[str, List[str]], prefix: str = "fast_designs_") -> Path:
    """Copy designs into a new folder and return it. `prefix` can be an absolute path."""
    folder = Path(out_dir, prefix + os.urandom(4).hex())
    folder.mkdir()
    for problem, designs in written.items():
        for name in designs:
            file = Path(pdb_dir(out_dir, problem), name + ".pdb")
            if file.is_file():
                shutil.copyfile(file, folder / file.name, follow_symlinks=False)
    return folder


def list_outputs(
    out_dir: str,
    problems: Optional[List[str]] = None,
    since: Optional[float] = None,
    names: Optional[Dict[str, List[str]]] = None,
) -> dict:
    out: Dict[str, object] = {"n_pdb": 0, "problems": {}}
    for p in problem_dirs(out_dir, problems):
        d = pdb_dir(out_dir, p)
        want = set(names[p]) if names and p in names else None
        found = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(".pdb"):
                continue
            if want is not None and f[:-4] not in want:
                continue
            if since is not None and os.path.getmtime(os.path.join(d, f)) + 1.0 < since:
                continue
            found.append(f[:-4])
        out["problems"][p] = found
        out["n_pdb"] += len(found)
    return out
