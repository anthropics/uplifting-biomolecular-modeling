"""Output paths for sampled sequences and checks on their FASTA files."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

from .batched import DEFAULT_OUTPATH

SEQS_DIR = "seqs"
LONG = 500  # Warn about sequences longer than this many residues.


def seqs_dir(out_dir: str) -> str:
    return os.path.join(os.path.abspath(out_dir), SEQS_DIR)


def fasta_path(out_dir: str, stem: str) -> str:
    return os.path.join(seqs_dir(out_dir), stem + ".fasta")


def fasta_records(path: str) -> List[str]:
    seqs: List[str] = []
    cur = None
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.rstrip("\n")
            if ln.startswith(">"):
                if cur is not None:
                    seqs.append(cur)
                cur = ""
            elif cur is not None:
                cur += ln.strip()
    if cur is not None:
        seqs.append(cur)
    return seqs


class OutputError(ValueError):
    """Raised when --out and --outpath are both given, or a required --out is missing."""


def plan(out, outpath, files: List[str], stems: List[str]) -> Tuple[str, Dict[str, str]]:
    """Return (out_dir, {stem: fasta_path}) for `--out` or `--outpath`."""
    if out and outpath:
        raise OutputError(
            "--out and --outpath cannot be used together. Use --outpath FILE for a single structure, or --out DIR to "
            f"write one FASTA file per structure to DIR/{SEQS_DIR}."
        )
    if out:
        return os.path.abspath(out), {s: fasta_path(out, s) for s in stems}
    if len(files) != 1:
        raise OutputError(
            f"found {len(files)} input structures, so --out DIR is required (--outpath only "
            "works for a single structure)"
        )
    path = os.path.abspath(outpath or DEFAULT_OUTPATH)
    return os.path.dirname(path), {stems[0]: path}


def census_paths(paths: Dict[str, str], num_samples: int, since: float = 0) -> Dict[str, object]:
    """Count records in each FASTA file and list missing or incomplete files."""
    failed: Dict[str, str] = {}
    n_records = n_long = 0
    complete = []
    for s, p in paths.items():
        if not os.path.exists(p) or os.path.getmtime(p) < since:
            failed[s] = "missing"
            continue
        # A pipe can't be read back.
        seqs = fasta_records(p) if os.path.isfile(p) and p != "/dev/stdout" else [] if since else [""] * num_samples
        n = len(seqs)
        n_records += n
        n_long += n > 0 and len(re.sub("<.*?>", "?", seqs[0])) > LONG  # Each <...> token counts as one residue.
        if n != num_samples:
            failed[s] = f"{n}/{num_samples} records"
        else:
            complete.append(s)
    n_items = len(paths)
    return {
        "n_items": n_items,
        "n_items_long": n_long,
        "n_items_complete": len(complete),
        "items_complete": len(complete) == n_items,
        "item_failed": failed,
        "n_records": n_records,
        "incomplete": (None if len(complete) == n_items else f"{n_items - len(complete)}/{n_items}"),
    }


def census(out_dir: str, stems: List[str], num_samples: int) -> Dict[str, object]:
    return census_paths({s: fasta_path(out_dir, s) for s in stems}, num_samples)
