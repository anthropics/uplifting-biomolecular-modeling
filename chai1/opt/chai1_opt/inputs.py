"""Load prediction items from a JSON items file or a single FASTA file.

Relative paths resolve against the items file's directory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class Item:
    id: str
    fasta: str
    seeds: Optional[List[int]] = None
    key: Optional[str] = None

    @property
    def uid(self) -> str:
        """Return the driver's input spec, percent-escaping commas, which separate specs."""
        return "fasta:" + self.fasta.replace("%", "%25").replace(",", "%2C")


@dataclass
class Items:
    items: List[Item]
    msa_dir: Optional[str] = None
    source: Optional[str] = None


def absolute(path: str) -> str:
    """Like abspath, but if the path exists, follow the symlink in "link/.." as chai-lab does."""
    plain, (folder, name) = os.path.abspath(path), os.path.split(path)
    if ".." in str(path) and os.path.lexists(path) and os.path.realpath(path) != os.path.realpath(plain):
        return os.path.normpath(os.path.join(os.path.realpath(folder), name))
    return plain


def _abs(base: str, p: str) -> str:
    return p if os.path.isabs(p) else absolute(os.path.join(base, p))


def load(path: str) -> Items:
    path = absolute(path)
    base = os.path.dirname(path)
    if path.lower().endswith((".fasta", ".fa")) or (text := Path(path).read_bytes()).lstrip().startswith(b">"):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"FASTA not found: {path}")
        return Items([Item(id=os.path.splitext(os.path.basename(path))[0], fasta=path)], source=path)
    doc = json.loads(text)
    msa_dir = None
    if isinstance(doc, dict):
        msa_dir = doc.get("msa_dir")
        raw = doc.get("items", doc.get("entries"))
        if raw is None:
            raise ValueError(f"{path}: no 'items' (or 'entries') list")
    elif isinstance(doc, list):
        raw = doc
    else:
        raise ValueError(f"{path}: expected a JSON object or list")
    items = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict) or "fasta" not in r:
            raise ValueError(f"{path}: item {i} has no 'fasta'")
        fasta = _abs(base, r["fasta"])
        if not os.path.isfile(fasta):
            raise FileNotFoundError(f"{path}: item {i}: FASTA not found: {fasta}")
        ident = r.get("id") or r.get("name") or os.path.splitext(os.path.basename(fasta))[0]
        seeds = r.get("seeds")
        items.append(Item(id=str(ident), fasta=fasta, seeds=([int(s) for s in seeds] if seeds else None)))
    if not items:
        raise ValueError(f"{path}: no items")
    from .settings import FOLD_KEYS

    given = {
        key for r in [*raw, doc] if isinstance(r, dict) for key, x in r.items() if x not in (None, "", [], msa_dir)
    }
    if own := sorted(given & {*FOLD_KEYS, "msa_dir", "msa_directory", "seed"}):
        raise ValueError(
            f"pred does not support {', '.join(own)} in {path}. Use the command-line flags instead "
            "(--template-hits-path for templates), with a separate run for each set of settings. "
            "Nothing was sent or folded."
        )
    ignored = {key for r in raw for key in r} - {"fasta", "seeds", "id", "name", "source", "n_protein_tokens"}
    if ignored := ignored | (
        {*doc} - {"items", "entries", "msa_dir", "description"} if isinstance(doc, dict) else set()
    ):
        from .pitfalls import warn

        warn(
            f"pred ignores {', '.join(sorted(ignored))} in {path}. It reads only the file's msa_dir and each item's "
            "fasta and seeds. Give other settings as flags"
        )
    return Items(items, msa_dir=(_abs(base, msa_dir) if msa_dir else None), source=path)


def resolve_keys(its: Items, chai_proto) -> Items:
    """Set each item's output key with the kit's `fasta_spec`, rejecting duplicate keys."""
    seen = {}
    for it in its.items:
        it.key = chai_proto.fasta_spec(it.fasta)["key"]
        if it.key in seen:
            raise ValueError(
                f"items {seen[it.key]!r} and {it.id!r} have the same FASTA stem {it.key!r}, so they would write to "
                "the same output directory"
            )
        seen[it.key] = it.id
    return its


def uids_arg(items: List[Item]) -> str:
    return ",".join(it.uid for it in items)


def batches(items: List[Item]) -> List[List[Item]]:
    """Split items into batches that fit Linux's 128 KiB limit per command-line argument."""
    made, used = [], 0
    for it in items:
        size = len(os.fsencode(it.uid)) + 1
        if not made or used + size > 120_000:
            made, used = made + [[]], 0
        made[-1].append(it)
        used += size
    return made


def to_plan(
    its: Items, items: List[Item], seeds_by_item: dict, st: dict, det_level: int, msa_dir: Optional[str]
) -> dict:
    """Return the inputs and settings for the subprocess that runs upstream in mode `off`."""
    return {
        "schema": "chai1_opt.plan/2",
        "fold": dict(st["fold"]),
        "non_default": dict(st.get("non_default") or {}),
        "device": st.get("device"),
        "det": int(det_level),
        "msa_dir": msa_dir,
        "items": [
            {
                "id": it.id,
                "key": it.key,
                "fasta": it.fasta,
                "seeds": (list(seeds_by_item[it.key]) if seeds_by_item[it.key] else None),
            }
            for it in items
        ],
    }
