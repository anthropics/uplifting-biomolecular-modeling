"""Output file names of the AF2 initial-guess driver, and a reader for its results."""

from __future__ import annotations

import os

from opt_core.gates import sha256_file

SCORE_FILE, PDB_DIR, CHECKPOINT = "out.sc", "pdbs", "check.point"


def read_items(out_dir: str, score_file: str | None = None, pdb_dir: str | None = None):
    """Join each score row in out.sc with its output PDB."""
    sc = score_file or os.path.join(out_dir, SCORE_FILE)
    if not os.path.isfile(sc):
        return None
    header, items = None, []
    with open(sc, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts or parts[0] != "SCORE:":
                continue
            if parts[-1] == "description":
                header = parts[1:-1]
                continue
            if header is None:
                continue
            # Tags may contain spaces, so take the rest of the line.
            tag, vals = line.rstrip("\n").split(None, len(header) + 1)[-1], parts[1:-1]
            scores = dict(zip(header, vals))
            pdb = os.path.join(pdb_dir or os.path.join(out_dir, PDB_DIR), tag + ".pdb")
            sha = sha256_file(pdb) if os.path.isfile(pdb) else None
            items.append(
                {
                    "tag": tag,
                    "scores": {k: v for k, v in scores.items() if k != "time"},
                    "time_s": scores.get("time"),
                    "pdb": os.path.relpath(pdb, out_dir),
                    "pdb_sha256": sha,
                    "ok": sha is not None,
                }
            )
    return items
