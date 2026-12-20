"""Apply upstream bug fixes chosen by `--upstream-fix <ID>[,<ID>...]` or by mode.

Fixes live in upstream_issues/<ID>_<slug>.py. The flag replaces the mode's defaults in `DEFAULT_ON`.
"""

from __future__ import annotations

import glob
import importlib.util
import os
import sys
from typing import Dict, List, Optional, Tuple

from .report import PREFIX

DIR = "upstream_issues"
FLAG = "--upstream-fix"
NONE = "none"
KIT_SWITCH = "EF2_FAST_KIT"  # Must match `modes.KIT_SWITCH`.
# Default fixes for each mode (`agk3` is `fast`).
DEFAULT_ON = {"agk3": ("EF2INV-0003",), "big": ("EF2INV-0003",)}
MODULE_PREFIX = "ef2inv_opt_upstream_issues"
NOT_APPLIED = "UPSTREAM-FIX NOT APPLIED"


class UnknownUpstreamFix(ValueError):
    """Raised when `--upstream-fix` names an unknown ID."""


class UpstreamFixRefused(ValueError):
    """Raised when a requested fix's precondition does not hold for this run."""


def available(home: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(home), DIR, "*_*.py"))):
        fid = os.path.basename(path).split("_", 1)[0]
        if fid in out:
            raise ValueError(f'two upstream issue files have the ID {fid!r}: {out[fid]} and {path}')
        out[fid] = path
    return out


def parse(value: Optional[str]) -> List[str]:
    ids: List[str] = []
    for item in (value or "").split(","):
        item = item.strip()
        if item and item not in ids:
            ids.append(item)
    return ids


def requested(value: Optional[str], environ: Optional[Dict[str, str]] = None) -> List[str]:
    environ = os.environ if environ is None else environ
    ids = parse(value or "")
    named = [i for i in ids if i.lower() != NONE]
    if len(named) < len(ids):
        if named:
            raise UnknownUpstreamFix(
                f"{FLAG}: '{NONE}' means no fix and cannot be combined with an ID ({', '.join(named)}). "
                f"Remove '{NONE}' or the ID"
            )
        return []
    return ids or list(DEFAULT_ON.get(environ.get(KIT_SWITCH), ()))


def resolve(ids: List[str], home: str, run: Optional[dict] = None) -> List[Tuple[str, str]]:
    """Return (ID, path) pairs, checking each fix's optional `refuse(run)` when `run` is given."""
    if not ids:
        return []
    avail = available(home)
    for fid in ids:
        if fid not in avail:
            raise UnknownUpstreamFix(
                f"unknown upstream fix {fid!r} ({FLAG}). Choose from: "
                f"{', '.join(sorted(avail)) or 'none'} (described in {DIR}/)"
            )
    if run is not None:
        for fid in ids:
            refuse = getattr(load(fid, avail[fid]), "refuse", None)
            words = refuse(run) if callable(refuse) else None
            if words:
                raise UpstreamFixRefused(f"{FLAG} {fid} {words}")
    return [(fid, avail[fid]) for fid in ids]


def module_name(fid: str) -> str:
    return f"{MODULE_PREFIX}.{fid}"


def load(fid: str, path: str):
    name = module_name(fid)
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    if getattr(mod, "ID", None) != fid or not callable(getattr(mod, "apply", None)):
        sys.modules.pop(name, None)
        raise ImportError(f"{path} must define ID == {fid!r} (found {getattr(mod, 'ID', None)!r}) and apply()")
    return mod


def loaded() -> List[str]:
    """Return the IDs of fix files loaded in this process."""
    return sorted(n[len(MODULE_PREFIX) + 1 :] for n in sys.modules if n.startswith(MODULE_PREFIX + "."))


def _log(msg: str) -> None:
    print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)


def apply(ids: List[str], home: str, log=None) -> List[dict]:
    """Load and apply the requested fixes in order, returning their records."""
    log = log or _log
    records: List[dict] = []
    for fid in DEFAULT_ON.get(os.environ.get(KIT_SWITCH), ()):
        if fid not in ids:
            log(
                f"UPSTREAM-FIX {fid} left out: this mode applies it by default, but it is not listed in {FLAG}, so "
                "the results will differ from a default run. For normal use, leave the flag out"
            )
    for fid, path in resolve(ids, home):
        mod = load(fid, path)
        rec = dict(mod.apply(log=log) or {})
        rec["id"] = fid
        rec["file"] = f"{DIR}/{os.path.basename(path)}"
        log(f"UPSTREAM-FIX {fid} applied file={rec['file']} targets={','.join(rec.get('targets') or []) or '-'}")
        records.append(rec)
    return records


def ids_of(records: Optional[List[dict]]) -> List[str]:
    return [r["id"] for r in (records or [])]
