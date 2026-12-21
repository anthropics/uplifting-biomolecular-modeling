"""List and count the output files that a ProteinMPNN design run writes."""

from __future__ import annotations

import contextlib
import filecmp
import glob
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List

from . import manifest, report

FOLDERS = ("seqs", "scores", "probs", "score_only", "conditional_probs_only", "unconditional_probs_only")


def save_parsed(new: str, path: str) -> None:
    """Move a parsed list to `path`, first renaming a different file there unless the last run wrote it."""
    summary = os.path.join(os.path.dirname(path), manifest.FILENAME)
    ours = False
    with contextlib.suppress(OSError, ValueError, LookupError, TypeError):
        ours = filecmp.cmp(new, path, shallow=False)
        last = manifest.read(summary)["inputs"]
        if last["parser"] and last["parsed"] and last["n_items"] is not None:
            ours = ours or os.path.getctime(path) <= os.path.getmtime(summary)
    if not ours:
        with contextlib.suppress(FileNotFoundError):
            os.rename(path, backup := f"{path}.{os.urandom(4).hex()}.bak")
            report.log_note(f"renamed the existing {path} to {backup}")
    os.replace(new, path)


@contextlib.contextmanager
def back_up_emptied(out_dir: str, names: set, emptied: list):
    """Add to `emptied` each of `names` for which an empty FASTA file is written, and back up its earlier results.

    Another run may be writing such a file, so this acts only if all are empty or the caller sets `state["failed"]`.
    """

    def results(folder, read):
        found = {}
        with contextlib.suppress(OSError):
            for entry in os.listdir(Path(out_dir, folder)) if names else ():
                if entry.rpartition(".")[0] in names and os.path.isfile(f := Path(out_dir, folder, entry)):
                    with contextlib.suppress(OSError):  # The file may have just been moved.
                        found[f] = read(f)
        return found

    contents = lambda f: (f.read_bytes(), f.stat().st_mtime_ns)
    earlier = results("seqs", contents) | results("scores", contents)
    state = {"failed": False}
    try:
        yield state
    finally:
        now = results("seqs", os.stat)
        written = [f for f in now if f not in earlier or earlier[f][1] != now[f].st_mtime_ns]
        blank = [f for f in written if f.suffix == ".fa" and not now[f].st_size]
        empty = set(blank) if state["failed"] or blank == written else set()
        emptied.extend({f.stem for f in empty} - set(emptied))
        if lost := {f.stem for f in empty if f in earlier and earlier[f][0].startswith(b">")}:
            fd, backup = tempfile.mkstemp(prefix="earlier_results_", suffix=".zip", dir=os.path.realpath(out_dir))
            with open(fd, "wb") as fh, zipfile.ZipFile(fh, "w") as archive:
                for f, (data, _) in earlier.items():
                    if f.stem in lost and (f in empty or b"score.npy" in data[:64]):  # Copy only results.
                        archive.writestr(f"{f.parent.name}/{f.name}", data)
            report.log_note(f"this run emptied the earlier results of {len(lost)} backbone(s). A copy is in {backup}")


def listing(out_dir: str, variant: str) -> List[str]:
    """Return relative paths of files in the known output subdirectories of `out_dir`."""
    out: List[str] = []
    for d in FOLDERS:
        for p in sorted(glob.glob(os.path.join(glob.escape(out_dir), d, "*"))):
            if os.path.isfile(p):
                out.append(os.path.relpath(p, out_dir))
    return out


def counts(listing_: List[str]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for rel in listing_:
        c[rel.split(os.sep)[0]] = c.get(rel.split(os.sep)[0], 0) + 1
    return c
