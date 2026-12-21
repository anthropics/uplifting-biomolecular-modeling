"""Write `opt_manifest.json` with the run's mode, environment, weights and results."""

from __future__ import annotations

import json
import os
import stat
import time

from . import __version__, _core, det, digest_memo
from .modes import Resolution
from .stack import WEIGHT_FILES, pins, registry_order

SCHEMA = "genie3_opt.manifest/1"
NAME = "opt_manifest.json"


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def memo_dir() -> str:
    """Return the cache directory for weight checksums."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "genie3_opt")


def _digest(path: str, refresh: bool):
    """Return (sha256, cached_utc or None), hashing directly if the cache is unusable."""
    try:
        # Use /proc/self/fd so the cache key and hash refer to the same file.
        with open(path, "rb") as file:
            return digest_memo.digest(f"/proc/self/fd/{file.fileno()}", memo_dir(), refresh=refresh)
    except OSError:
        return digest_memo.sha256_file(path), None


def _may_lead_elsewhere(path: str) -> bool:
    """Return True if symlink resolution fails or reaches /proc."""
    here, ahead = os.sep if os.path.isabs(path) else os.getcwd(), path.split(os.sep)
    try:
        while ahead and here != "/proc":
            # normpath handles '..' correctly because `here` contains no symlinks.
            step = os.path.normpath(os.path.join(here, ahead.pop(0)))
            if stat.S_ISLNK(os.lstat(step).st_mode):
                ahead[:0] = (target := os.readlink(step)).split(os.sep)
                step = os.sep if os.path.isabs(target) else here
            here = step
    except OSError:
        return True
    return here == "/proc"


ELSEWHERE_NOTE = (
    "NOT PINNED: its path goes through /proc or can't be resolved, so a different file may be loaded. Use a direct path"
)
NOT_PINNED_NOTE = "NOT PINNED: differs from the Genie 3 v1 file, which is expected only if you chose other weights"


def weights_record(weights_dir: str | None, paths=None, refresh: bool = False) -> dict:
    """Hash the weight files and compare them with the pinned checksums."""
    W = pins().get("weights") or {}
    out = {
        "dir": weights_dir,
        "paths": list(paths) if paths else None,
        "files": {},
        "missing": [],
        "pinned": True,
        "lines": [],
        "memo": os.path.join(memo_dir(), digest_memo.MEMO_NAME),
    }
    for i, rel in enumerate(WEIGHT_FILES):
        p = paths[i] if paths else weights_dir and os.path.join(weights_dir, *rel.split("/"))
        name = os.path.basename(rel)
        want = (W.get(name) or {}).get("sha256")
        if p and os.path.isfile(p):
            got, cached = _digest(p, refresh)
            doubt = NOT_PINNED_NOTE if got != want else _may_lead_elsewhere(p) and ELSEWHERE_NOTE
            ok = not doubt
            out["files"][rel] = {
                "path": p,
                "size_bytes": os.path.getsize(p),
                "sha256": got,
                "pin_sha256": want,
                "pinned": ok,
                "cached_utc": cached,
            }
            out["lines"].append(f"weights={name} sha256={got[:12]} " + digest_memo.word(doubt or "(pinned)", cached))
            out["pinned"] = out["pinned"] and ok
        elif paths and p is None:
            out["files"][rel], out["pinned"] = {"sha256": None, "pinned": False}, False
            out["lines"].append(
                f"weights: the {('checkpoint', 'config')[i]} was not verified, because your edited "
                "config/loader.py chooses it"
            )
        else:
            out["files"][rel] = {"missing": True, "path": p}
            out["missing"].append(p or rel)
            out["pinned"] = False
    return out


def core_block() -> dict:
    """Return version information for the imported opt_core."""
    _core.ensure_importable()
    from opt_core.manifest import core_block as _cb

    return _cb()


def pins_summary(activation: dict) -> dict:
    """Summarize the checkout and stack pin checks for the manifest."""
    pd = activation.get("pins", {}) or {}
    co = (pd.get("detail") or {}).get("checkout") or {}
    return {
        "bad": pd.get("bad"),
        "checkout": {k: co.get(k) for k in ("root", "pinned", "files_checked", "git_head") if k in co}
        | {"modified": len(co.get("git_modified") or []), "differing": len(co.get("files_differ") or [])},
        "stack": (pd.get("detail") or {}).get("stack"),
    }


def start(
    activation: dict,
    res: Resolution,
    request: dict,
    out_dir: str,
    tag: str,
    *,
    seed,
    det_level: int = det.DEFAULT_LEVEL,
) -> dict:
    act = {k: v for k, v in activation.items() if k not in ("pins", "weights_files", "weights_lines")}
    act["pins"] = pins_summary(activation)
    return {
        "schema": SCHEMA,
        "package_version": __version__,
        "core": core_block(),
        "started_utc": _utc(),
        "out_dir": out_dir,
        "tag": tag,
        "mode": res.mode,
        "tier": res.tier,
        "attach": res.attach,
        "line": res.line,
        "levers_planned": list(res.levers),
        "flags": list(res.flags),
        "activation": act,
        "request": request,
        "recipe": det.describe(seed, det_level),
        "weights": weights_record(activation.get("weights"), paths=activation.get("weights_paths")),
        "status": "running",
    }


def finish(man: dict, out_dir: str) -> str:
    man["finished_utc"] = _utc()
    if "driver_pass" in man:
        ev = man["driver_pass"].get("evidence") or {}
        man["levers_evidenced"] = registry_order(ev.get("applied", []))
        man["levers_missing"] = sorted(ev.get("missing", []))
        man["forbidden_lines"] = len(ev.get("forbidden", []))
    path = os.path.join(out_dir, NAME)
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
    return path
