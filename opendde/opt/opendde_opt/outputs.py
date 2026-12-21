"""Index a run's output files and check them for missing or non-finite results."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re

from .templates import MMCIF_REL, OVERLAY_NAME

TEXT_SUFFIXES = (".json", ".cif", ".pdb", ".csv", ".jsonl", ".txt")
PACKAGE_FILES = ("opt_manifest.json",)  # Top-level files left out of the index.
MERGED = "opt_input."  # Prefix of merged query inputs.


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _index_file(path: str, key: str, name: str | None) -> dict:
    try:
        with open(path, "rb") as fh:
            b = fh.read()
    except OSError:  # Index unreadable files, such as broken symlinks, as empty.
        b = b""
    row = {"path": path, "key": key, "bytes": len(b), "sha256": sha256_bytes(b)}
    if name and path.endswith(TEXT_SUFFIXES):
        row["sha256_name_normalised"] = sha256_bytes(b.replace(name.encode(), b"NAME"))
    return row


def results(folder: str, out_dir: str) -> list:
    """Return the folder's result files, excluding the user's own files.

    If no .cif has the usual name, as with a modified OpenDDE, return all files.
    """
    from .userfiles import ENDING

    files = [os.path.join(dp, f) for dp, _dn, fn in os.walk(folder) for f in sorted(fn)]
    usual = [
        path
        for path in files
        if re.match(r"([^/]+)/seed_[^/]+/predictions/\1" + ENDING, os.path.relpath(path, out_dir), re.I)
    ]
    return usual if any(path.endswith(".cif") for path in usual) else files


def index_cli(out_dir: str) -> dict:
    """Index the result files under a CLI output directory with their SHA-256 hashes."""
    rows = []
    out_dir = os.path.abspath(out_dir)
    for item in sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []:
        ip = os.path.join(out_dir, item)
        if not os.path.isdir(ip):
            if item not in PACKAGE_FILES and not item.startswith(MERGED):
                rows.append(_index_file(ip, item, None))
            continue
        for seed_dir in sorted(os.listdir(ip)):
            sp = os.path.join(ip, seed_dir)
            # Skip the symlinks and `search_database` directory that `templates.model_root` creates,
            # since they are not outputs.
            if item.startswith(OVERLAY_NAME) and (os.path.islink(sp) or seed_dir == os.path.dirname(MMCIF_REL)):
                continue
            if not os.path.isdir(sp):
                rows.append(_index_file(sp, f"{item}/{seed_dir}".replace(item, "ITEM", 1), item))
                continue
            for p in results(sp, out_dir):
                rows.append(_index_file(p, "ITEM/" + os.path.relpath(p, ip).replace(item, "NAME"), item))
    return {
        "route": "cli",
        "out_dir": out_dir,
        "n_files": len(rows),
        "files": rows,
        "name_normalisation": "input name replaced by NAME in text outputs when computing sha256_name_normalised",
    }


def expected_structures(stock_args: list, jobs: list) -> dict:
    """Count the structure files a `pred` run should write for each item."""
    from .settings import _last

    seeds_arg = _last(stock_args, "seeds")
    n_sample = int(_last(stock_args, "sample") or 5)
    out = {}
    for j in jobs or []:
        name = j.get("name")
        n_seeds = (
            len({s.strip() for s in str(seeds_arg).split(",") if s.strip()})
            if seeds_arg
            else max(1, len(set(j.get("modelSeeds") or [])))
        )
        out[name] = n_seeds * n_sample
    return {"per_item": out, "total": sum(out.values()), "n_sample": n_sample}


NONFINITE = "nonfinite_output"
SUMMARY_NUMBERS = ("plddt", "ptm", "iptm", "ranking_score")
# Match only lowercase `nan`, because CCD codes and atom names are upper case.
_CIF_NAN = re.compile(rb"(?<![A-Za-z0-9_.])[-+]?nan(?![A-Za-z0-9_])")


def _nonfinite(v) -> bool:
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def _walk_numbers(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk_numbers(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk_numbers(v)
    else:
        yield o


def nonfinite_cli(idx: dict) -> list:
    """Return the `<item>/seed_<S>` directories with non-finite confidences or NaN coordinates."""
    root = idx.get("out_dir") or ""
    hits = set()
    for row in idx.get("files") or []:
        path = row.get("path") or ""
        rel = os.path.relpath(path, root) if root else path
        if rel.startswith(".rowpair/") or "/.rowpair/" in rel:
            continue
        m = re.match(r"([^/]+)/(seed_[^/]+)/predictions/[^/]*$", rel)
        if not m:
            continue
        unit = f"{m.group(1)}/{m.group(2)}"
        if unit in hits:
            continue
        if re.search(r"_summary_confidence_sample_\d+\.json$", rel):
            try:
                with open(path) as file:
                    d = json.load(file)
            except (OSError, ValueError):
                hits.add(unit)  # Treat an unreadable summary as non-finite rather than skipping it.
                continue
            if any(_nonfinite(v) for v in _walk_numbers(d)) or any(
                k in d and not isinstance(d[k], (int, float)) for k in SUMMARY_NUMBERS
            ):
                hits.add(unit)
        elif re.search(r"_sample_\d+\.cif$", rel):
            with open(path, "rb") as fh:
                if any(
                    _CIF_NAN.search(line)
                    for line in fh
                    if b"nan" in line and not line.startswith((b"data_", b"_entry."))
                ):
                    hits.add(unit)
    return sorted(hits)


def found_structures(idx: dict) -> dict:
    """Count structure files per item, skipping `--n_gpu` rank subdirectories."""
    per = {}
    root = idx.get("out_dir") or ""
    for row in idx.get("files") or []:
        p = os.path.relpath(row.get("path") or "", root) if root else (row.get("path") or "")
        if p.startswith(".rowpair/") or "/.rowpair/" in p:
            continue
        m = re.match(r"([^/]+)/seed_[^/]+/predictions/.*_sample_\d+\.cif$", p)
        if m:
            per[m.group(1)] = per.get(m.group(1), 0) + 1
    return {"per_item": per, "total": sum(per.values())}
