"""Check that a Protenix `pred` run wrote every expected output file.

Upstream writes one CIF and one summary confidence JSON per entry, seed and sample.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import pathlib
import re
from typing import List, Optional, Tuple

from .same_names import run_order

CIF = "{name}_sample_{k}.cif"
SUMMARY = "{name}_summary_confidence_sample_{k}.json"
SEED_DIR = "seed_{seed}"
PRED_SUBDIR = "predictions"


def _is_input(path: pathlib.Path) -> bool:
    """Return whether this JSON file looks like an input, even a broken one. Empty and unreadable files count."""
    if path.parent.name == PRED_SUBDIR or not path.is_file():
        return False
    with contextlib.suppress(OSError), open(path, "rb") as fh:
        text = fh.read(1 << 16).replace(b"\0", b"")
        return bool(re.search(rb'"(proteinChain|[dr]naSequence)"|\A\s*(\[.*"(ligand|ion)"\s*:\s*\{|\Z)', text, re.S))
    return True


def files_in(folder: str) -> List[str]:
    """Return a folder's JSON files, and those in its subfolders that look like inputs and aren't hidden.

    They come in the order in which they run, shallowest first.
    """
    top = pathlib.Path(folder)
    return [
        str(path)
        for path in sorted(top.rglob("*.json"), key=run_order)
        if path.parent == top or ("/." not in f"/{path.relative_to(top)}" and _is_input(path))
    ]


def entries(input_path: Optional[str]) -> Tuple[List[str], List[str]]:
    """Return entry names from an input JSON file or directory, and any problems."""
    names: List[str] = []
    problems: List[str] = []
    if not input_path:
        return names, ["no --input in the Protenix arguments"]
    if os.path.isdir(input_path):
        files = sorted(files_in(input_path))
        if not files:
            problems.append(f"{input_path}: no .json files found in this directory")
    elif os.path.isfile(input_path):
        files = [input_path]
    else:
        return names, [f"{input_path}: input not found"]
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            problems.append(f"{f}: not readable as JSON ({e!r})")
            continue
        if not (isinstance(data, list) and data):
            problems.append(f"{f}: not a list of entries")
            continue
        for i, e in enumerate(data):
            name = e.get("name") if isinstance(e, dict) else None
            if not name:
                problems.append(f"{f}: entry {i} without a name")
            elif "sequences" not in e:
                problems.append(f'{f}: entry {i} without "sequences"')
            else:
                names.append(str(name))
    return names, problems


def seeds_of(params: dict) -> Tuple[List[str], List[str]]:
    raw = str(params.get("seeds") if params.get("seeds") is not None else "101")
    # Strip leading zeros to match upstream's directory names.
    seeds = [str(int(s)) if s.strip().isdecimal() else s.strip() for s in raw.split(",") if s.strip()]
    return seeds, ([] if seeds else [f"--seeds {raw!r}: no seed"])


def _seeds_in_json(input_path: str) -> dict:
    """Map entry names to `modelSeeds` from their file's first entry."""
    seeds = {}
    # Go backward, so that a repeated name gets its first file's seeds.
    for f in reversed(files_in(input_path)) if os.path.isdir(input_path) else [input_path]:
        with contextlib.suppress(LookupError, TypeError, ValueError, OverflowError), open(f, encoding="utf-8") as fh:
            data = json.load(fh)
            seeds.update(
                dict.fromkeys((str(e["name"]) for e in data), [str(int(s)) for s in data[0].get("modelSeeds") or ()])
            )
    return seeds


def expected(params: dict) -> dict:
    """List the output files expected for each entry, seed and sample."""
    names, problems = entries(params.get("input"))
    seeds, sp = seeds_of(params)
    problems += sp
    samples = params.get("sample")
    try:
        samples = int(samples) if samples is not None else 5
    except (TypeError, ValueError):
        problems.append(f"--sample {samples!r}: not an integer")
        samples = 0
    files: List[str] = []
    own = _seeds_in_json(params["input"]) if params.get("use_seeds_in_json") and not problems else {}
    for n in names:
        for s in own.get(n) or seeds:
            for k in range(samples):
                d = os.path.join(n, SEED_DIR.format(seed=s), PRED_SUBDIR)
                files.append(os.path.join(d, CIF.format(name=n, k=k)))
                files.append(os.path.join(d, SUMMARY.format(name=n, k=k)))
    return {"entries": names, "seeds": seeds, "samples": samples, "files": files, "problems": problems}


def _stamps(out_dir: str, files: List[str]) -> dict:
    """Map each of these files that exists to its modification time and size."""
    stamps = {}
    for rel in files:
        with contextlib.suppress(OSError, ValueError):
            found = os.stat(os.path.join(out_dir, rel))
            stamps[rel] = found.st_mtime_ns, found.st_size
    return stamps


def before_run(params: Optional[dict]) -> dict:
    """Return the modification time and size of each expected output that an earlier run left."""
    return _stamps((params or {}).get("out_dir") or "", expected(params or {})["files"])


def _nonfinite(summary: str) -> bool:
    try:
        with open(summary, encoding="utf-8") as fh:
            return any(isinstance(x, float) and not math.isfinite(x) for x in json.load(fh).values())
    except (OSError, ValueError):
        return False


def census(out_dir: Optional[str], params: Optional[dict], before: Optional[dict] = None) -> dict:
    """Compare the files found under `out_dir` with those expected.

    Given the result of `before_run`, a file that the run didn't rewrite counts as missing.
    """
    exp = expected(params or {})
    out = {
        "status": "unknown",
        "expected": len(exp["files"]),
        "found": 0,
        "missing": [],
        "entries": exp["entries"],
        "seeds": exp["seeds"],
        "samples": exp["samples"],
        "problems": list(exp["problems"]),
    }
    if not out_dir:
        out["problems"].append("no --out_dir in the Protenix arguments")
    if out["problems"]:
        return out
    if not os.path.isdir(out_dir):
        out["missing"] = list(exp["files"])
        out["status"] = "incomplete"
        out["problems"].append(f"{out_dir}: output directory not found")
        return out
    stamps = _stamps(out_dir, exp["files"])
    new = {rel for rel, stamp in stamps.items() if stamp != (before or {}).get(rel)}
    missing = [rel for rel in exp["files"] if rel not in new]
    nonfinite = [rel for rel in sorted(new) if rel.endswith(".json") and _nonfinite(os.path.join(out_dir, rel))]
    out.update(
        found=len(exp["files"]) - len(missing),
        missing=missing,
        old=sum(rel in stamps for rel in missing),
        nonfinite=nonfinite,
        status="incomplete" if missing else "nonfinite" if nonfinite else "complete",
    )
    return out


def line(cen: dict, prefix: str) -> str:
    """Format the output check as a one-line OUTPUTS summary."""
    if cen["status"] == "unknown":
        return f"{prefix} OUTPUTS unknown (cannot check whether the outputs are complete): " + "; ".join(
            cen["problems"]
        )
    head = (
        f"{prefix} OUTPUTS {cen['status']} {cen['found']}/{cen['expected']} (entries={len(cen['entries'])} "
        f"seeds={len(cen['seeds'])} samples={cen['samples']})"
    )
    if cen["status"] == "incomplete":
        head += f" missing={cen['missing'][:10]}" + (
            f" (+{len(cen['missing']) - 10} more)" if len(cen["missing"]) > 10 else ""
        )
    if cen.get("old"):
        head += f" ({cen['old']} of these exist, but are from an earlier run)"
    if bad := cen.get("nonfinite"):
        head += f" NaN or infinite scores in {bad[:10]}" + (f" (+{len(bad) - 10} more)" if len(bad) > 10 else "")
    if cen.get("failures"):
        head += (
            " failed="
            + ",".join(f"{f['item']}:{f['reason_class']}" for f in cen["failures"][:10])
            + (f" (+{len(cen['failures']) - 10} more)" if len(cen["failures"]) > 10 else "")
        )
    return head
