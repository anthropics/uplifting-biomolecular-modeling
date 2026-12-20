"""Warm up a mode by running one design for each bundled example case.

Usage:
    warm --mode exact [KEY=VALUE ...] --out_dir D
"""

from __future__ import annotations

import json
import os
import sys
from typing import List, Optional

from . import design as _design, report as _report, stack, upstream_args
from .modes import TARGET_KEYS, resolve
from .report import EXIT_USAGE
from .registry import KIT_BASE

PUBLIC_CASES = (KIT_BASE, "tests/cases_public.json")
INPUT_DIRS = ((KIT_BASE, "inputs_public"),)  # Directories holding the bundled input structures.
CASE_KEYS = ("name", "pdb", "contigs", "num_designs")


def _input_dirs() -> List[str]:
    return [os.path.join(stack.kit_dir(k), *rel.split("/")) for k, rel in INPUT_DIRS]


def resolve_pdb(pdb: str, cases_dir: str, input_dirs: Optional[List[str]] = None) -> str:
    """Return an existing path for an input PDB, falling back to the bundled inputs."""
    dirs = _input_dirs() if input_dirs is None else input_dirs
    if os.path.isabs(pdb):
        if os.path.isfile(pdb):
            return pdb
        for d in dirs:
            cand = os.path.join(d, os.path.basename(pdb))
            if os.path.isfile(cand):
                return cand
        raise _design.DesignError(f"input PDB not found: {pdb} (also looked in {', '.join(dirs)})")
    cand = os.path.join(cases_dir, pdb)
    if os.path.isfile(cand):
        return os.path.abspath(cand)
    for d in dirs:
        c2 = os.path.join(d, os.path.basename(pdb))
        if os.path.isfile(c2):
            return c2
    raise _design.DesignError(f"input PDB not found: {pdb} (looked in {', '.join([cases_dir, *dirs])})")


def load_cases(path: str, num_designs: Optional[int] = None, input_dirs: Optional[List[str]] = None) -> List[dict]:
    """Load and validate a JSON cases file into case dicts for `design.run`."""
    raw = json.load(open(path, encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise _design.DesignError(f"cases file {path}: expected a non-empty JSON list of cases")
    cases_dir = os.path.dirname(os.path.abspath(path))
    out, names = [], set()
    for i, c in enumerate(raw):
        if not isinstance(c, dict) or any(k not in c for k in CASE_KEYS):
            raise _design.DesignError(
                f"case #{i}: expected the keys {CASE_KEYS} (got "
                f"{sorted(c) if isinstance(c, dict) else type(c).__name__})"
            )
        name = str(c["name"])
        if not _design.NAME_RE.match(name) or name in names:
            raise _design.DesignError(
                f"case #{i}: name {name!r} must be unique and match {_design.NAME_RE.pattern} (it "
                "becomes the output directory)"
            )
        names.add(name)
        d = dict(c)
        d["pdb"] = resolve_pdb(str(c["pdb"]), cases_dir, input_dirs)
        d["hotspots"] = str(c["hotspots"]) if c.get("hotspots") not in (None, "") else _design.NULL
        d["num_designs"] = int(num_designs if num_designs is not None else c["num_designs"])
        if "startnum" in c:
            d["startnum"] = int(c["startnum"])
        if d["num_designs"] < 1:
            raise _design.DesignError(f"case {name}: num_designs must be >= 1")
        if c.get("extra"):
            raise _design.DesignError(
                f"case {name}: 'extra' is not supported. Pass {c['extra']!r} on the command line instead"
            )
        d.pop("extra", None)
        out.append(d)
    return out


def public_cases(overrides=None, num_designs: Optional[int] = 1) -> List[dict]:
    """Return the bundled example cases for `design.run`."""
    typed_target = [
        k
        for k in upstream_args.parse([str(o) for o in (overrides or [])]).typed()
        if k in TARGET_KEYS and k != "inference.model_directory_path"
    ]
    if typed_target:
        raise _design.UsageError(
            f"warm uses its own example targets, so it does not accept {', '.join(typed_target)}. Use the design "
            "command for your own target."
        )
    kit, rel = PUBLIC_CASES
    return load_cases(os.path.join(stack.kit_dir(kit), *rel.split("/")), num_designs)


def run(mode: Optional[str], out_dir: str, overrides=None, timeout: Optional[float] = None) -> dict:
    out_dir = os.path.abspath(out_dir)
    try:
        cases = public_cases(overrides, num_designs=1)
    except _design.UsageError as e:
        sys.stderr.write(f"rfdiffusion1-opt warm: {e}\n")
        return {"activation": None, "first_designs": None, "status": "usage", "rc": EXIT_USAGE, "reason": str(e)}
    except _design.DesignError as e:
        _report.emit(_report.not_active_line(str(e)))
        return {"activation": None, "first_designs": None, "status": "refused", "reason": str(e)}
    _, refused, overrides = _design.request(mode, overrides)
    if refused:
        return {"activation": None, "first_designs": None, **refused[1], "rc": refused[0]}
    os.makedirs(out_dir, exist_ok=True)
    rep = stack.activate(mode, overrides, dry_run=True)
    res_out = {"activation": rep, "first_designs": None, "status": "refused"}
    if rep.get("reason") or rep.get("would_refuse"):
        res_out["reason"] = "; ".join(rep.get("would_refuse") or [rep.get("reason")])
        return res_out
    res = resolve(rep["mode"], rep.get("overrides"))
    rc, man = _design.run(
        res.mode,
        list(res.settings.stock_overrides),
        cases=cases,
        out_dir=os.path.join(out_dir, "first_designs"),
        tag="warm",
        timeout=timeout,
    )
    res_out["first_designs"] = {
        "rc": rc,
        "status": man.get("status"),
        "out_dir": os.path.join(out_dir, "first_designs"),
        "n_pdb": (man.get("outputs") or {}).get("n_pdb"),
    }
    res_out["status"] = man.get("status") or ("ok" if rc == 0 else "failed")
    res_out["rc"] = rc
    res_out["partial"] = man.get("partial") or []
    _report.emit(
        f"{_report.PREFIX} WARM {res_out['status']} mode={res.mode} "
        f"first_designs={res_out['first_designs']['n_pdb']} out={out_dir}"
    )
    return res_out
