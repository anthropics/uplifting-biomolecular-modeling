"""Check that the process environment is clean before torch, transformers or esm is imported."""

from __future__ import annotations

import os
import sys
from typing import Dict, Iterable, List, Optional

from .modes import KIT_MODULE_PREFIXES, KIT_PATH_MARKER, SDK_STANDIN, STUBS_MARKER

UPSTREAM_ROOTS = ("transformers", "esm", "torch")


def forbidden(environ: Dict[str, str], prefixes: Iterable[str], allowed: Optional[Dict[str, str]] = None) -> List[str]:
    """Return variables matching `prefixes`, except allowed names set to their exact allowed value.

    Entries ending in '_' are prefixes, and the others are exact names.
    """
    allowed = allowed or {}
    hits = []
    for k, v in environ.items():
        if any((k.startswith(p) if p.endswith("_") else k == p) for p in prefixes):
            if k in allowed:
                if v != allowed[k]:
                    hits.append(f"{k}={v}!={allowed[k]}")
                continue
            hits.append(k)
    return sorted(set(hits))


def loaded(modules, roots: Iterable[str], prefixes: bool = False) -> List[str]:
    out = []
    for m in modules:
        top = m.split(".")[0]
        if prefixes:
            if any(top.startswith(r) for r in roots):
                out.append(m)
        elif top in roots:
            out.append(m)
    return sorted(out)


def kit_dirs(path: Iterable[str]) -> List[str]:
    return sorted(p for p in path if p and os.path.isfile(os.path.join(p, KIT_PATH_MARKER)))


def stub_dirs(path: Iterable[str]) -> List[str]:
    return sorted(p for p in path if p and os.path.isfile(os.path.join(p, STUBS_MARKER)))


def prove(
    prefixes: Iterable[str],
    allowed: Optional[Dict[str, str]] = None,
    arm: str = "off",
    environ=None,
    modules=None,
    path=None,
) -> dict:
    """Check env vars, loaded modules and sys.path, and return a report dict."""
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    hits = forbidden(environ, prefixes, allowed if arm != "off" else None)
    kit_mods = loaded(modules, KIT_MODULE_PREFIXES, prefixes=True)
    up = loaded(modules, UPSTREAM_ROOTS)
    kd = kit_dirs(path)
    sd = stub_dirs(path)
    problems = []
    if hits:
        problems.append(f"forbidden env {hits}")
    if kit_mods:
        problems.append(f'kit modules were imported too early: {kit_mods}')
    if up:
        problems.append(f"the original's modules were imported too early: {up}")
    if arm == "off" and kd:
        problems.append(f'the kit directory must not be on sys.path in mode off: {kd}')
    if arm != "off" and len(kd) != 1:
        problems.append(f'the kit directory must be on sys.path exactly once, found {kd}')
    if sd:
        problems.append(f'a directory of modal stubs must not be on sys.path: {sd}')
    modal_file = getattr(modules.get("modal"), "__file__", None) if modules.get("modal") is not None else None
    if modules.get("modal") is None:
        problems.append("the kit's stub for modal is not loaded")
    elif os.path.abspath(str(modal_file)) != os.path.abspath(SDK_STANDIN):
        problems.append(f"modal was imported from {modal_file!r} instead of the kit's stub, {SDK_STANDIN}")
    rec = {
        "arm": arm,
        "prefixes_must_be_absent": sorted(prefixes),
        "allowed": dict(allowed or {}) if arm != "off" else {},
        "forbidden_present": hits,
        "kit_modules_loaded": kit_mods,
        "upstream_loaded": up,
        "kit_dirs_on_path": kd,
        "stub_dirs_on_path": sd,
        "modal": modal_file,
        "isolated": bool(sys.flags.isolated),
        "no_user_site": bool(sys.flags.no_user_site),
        "clean": not problems,
        "problems": problems,
    }
    return rec


def line(rec: dict) -> str:
    """Format the ENV-CLEAN status line for a record from `prove`."""
    arm = "stock" if rec["arm"] == "off" else rec["arm"]
    return (
        "ENV-CLEAN "
        + ("ok" if rec["clean"] else "FAIL: " + "; ".join(rec["problems"]))
        + f" arm={arm} absent={','.join(rec['prefixes_must_be_absent'])}"
    )
