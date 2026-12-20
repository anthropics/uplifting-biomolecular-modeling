"""Helpers to locate and summarize scores.csv files."""

from __future__ import annotations

import hashlib
import os
from typing import Dict

SCORES_NAME = "scores.csv"


def item_out_dir(out_dir: str, item: str) -> str:
    return os.path.join(os.path.abspath(out_dir), item)


def scores_path(out_dir: str, item: str) -> str:
    return os.path.join(item_out_dir(out_dir, item), SCORES_NAME)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listing(path: str) -> Dict:
    """Summarize a scores file: hash, size, header, and count of non-empty data rows."""
    if not os.path.isfile(path):
        return {"present": False, "path": path, "sha256": None, "bytes": None, "header": None, "n_rows": 0}
    header, n = None, 0
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for i, line in enumerate(fh):
            if i == 0:
                header = line.rstrip("\r\n")
                continue
            if line.strip():
                n += 1
    return {
        "present": True,
        "path": path,
        "sha256": sha256_file(path),
        "bytes": os.path.getsize(path),
        "header": header,
        "n_rows": n,
    }
