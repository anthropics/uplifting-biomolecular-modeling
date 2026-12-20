"""Compare two output directories by per-file content hashes."""

from __future__ import annotations

import hashlib
import os
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from .gates import sha256_file
from .manifest import FILENAME as MANIFEST_FILENAME


def hash_outputs(
    out_dir: str, *, exclude_names: Iterable[str] = (MANIFEST_FILENAME,), exclude_dirs: Iterable[str] = ()
) -> Dict[str, str]:
    names, dirs = set(exclude_names), [d.rstrip("/").replace("/", os.sep) for d in exclude_dirs]
    out: Dict[str, str] = {}
    for d, dns, fns in os.walk(out_dir):
        rel_d = os.path.relpath(d, out_dir)
        if any(rel_d == x or rel_d.startswith(x + os.sep) for x in dirs):
            dns[:] = []
            continue
        for f in sorted(fns):
            if f in names:
                continue
            p = os.path.join(d, f)
            out[os.path.relpath(p, out_dir).replace(os.sep, "/")] = sha256_file(p)
    return out


def content_sha256(path: str, drop_line_prefixes: Optional[Mapping[str, Iterable[str]]] = None) -> str:
    """Return a file's sha256, ignoring lines that match `drop_line_prefixes` for its suffix."""
    with open(path, "rb") as fh:
        data = fh.read()
    for suffix, prefixes in (drop_line_prefixes or {}).items():
        if path.endswith(suffix):
            pre = tuple(p.encode() if isinstance(p, str) else p for p in prefixes)
            data = b"\n".join(ln for ln in data.split(b"\n") if not ln.startswith(pre))
    return hashlib.sha256(data).hexdigest()


def compare(a: Mapping[str, str], b: Mapping[str, str]) -> Tuple[int, int, List[str], List[str]]:
    """Return matching count, total count, differing paths and paths in only one map."""
    keys = sorted(set(a) | set(b))
    same = [k for k in keys if k in a and k in b and a[k] == b[k]]
    diff = [k for k in keys if k in a and k in b and a[k] != b[k]]
    only = [k for k in keys if (k in a) != (k in b)]
    return len(same), len(keys), diff, only


def items_content(
    out_dir: str, rels: Iterable[str], *, drop_line_prefixes: Optional[Mapping[str, Iterable[str]]] = None
) -> Dict[str, Dict[str, str]]:
    """Group content hashes of `rels` by item, the first path component."""
    out: Dict[str, Dict[str, str]] = {}
    for rel in rels:
        parts = rel.split("/")
        out.setdefault(parts[0], {})["/".join(parts[1:])] = content_sha256(
            os.path.join(out_dir, rel), drop_line_prefixes
        )
    return out


def compare_items(
    a: Mapping[str, Mapping[str, str]], b: Mapping[str, Mapping[str, str]]
) -> Dict[str, Tuple[int, int, List[str]]]:
    res: Dict[str, Tuple[int, int, List[str]]] = {}
    for name in sorted(set(a) | set(b)):
        same, total, diff, only = compare(a.get(name, {}), b.get(name, {}))
        res[name] = (same, total, diff + only)
    return res
