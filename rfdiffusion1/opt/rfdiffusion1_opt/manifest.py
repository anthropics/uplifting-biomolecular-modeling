"""Write `opt_manifest.json`, the run record saved next to the design outputs."""

from __future__ import annotations

import json
import os
import time
from typing import List

from . import __version__
from .modes import DRIVER_FIXED, DRIVER_FIXED_DOC, Resolution

SCHEMA = "rfdiffusion1_opt.manifest/2"
NAME = "opt_manifest.json"


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def core_block() -> dict:
    """Return opt_core's version and package directory."""
    from opt_core.manifest import core_block as _core_block

    return _core_block()


def checkpoint_record(weights_dir: str | None, cases: List[dict]) -> dict:
    """Record the weights directory and whether each checkpoint file is present."""
    names = sorted({c["ckpt"] for c in cases if c.get("ckpt")})
    files = {n: {"present": bool(weights_dir) and os.path.isfile(os.path.join(weights_dir, n))} for n in names}
    for c in cases:
        if c.get("ckpt_path"):
            files[c["ckpt_path"]] = {"present": os.path.isfile(c["ckpt_path"]), "override_path": True}
    return {"dir": weights_dir, "files": files}


def start(activation: dict, res: Resolution, cases: List[dict], out_dir: str, tag: str, *, det: bool = False) -> dict:
    return {
        "schema": SCHEMA,
        "package_version": __version__,
        "started_utc": _utc(),
        "out_dir": out_dir,
        "tag": tag,
        "mode": res.mode,
        "overrides": list(res.settings.stock_overrides),
        "tier": res.tier,
        "attach": res.attach,
        "line": res.line,
        "levers_planned": list(res.levers),
        "env_row": dict(res.env),
        "flags": list(res.flags),
        "override_driver_flags": list(res.settings.driver_flags),
        "served": bool(res.served),
        "compose_overrides": list(res.settings.compose_overrides) if res.attach == "driver" else [],
        "driver_fixed": {"keys": list(DRIVER_FIXED), "source": DRIVER_FIXED_DOC} if res.attach == "driver" else None,
        "det": int(bool(det)),
        "activation": dict(activation),
        "cases": cases,
        "weights": checkpoint_record(activation.get("weights"), cases),
        "core": core_block(),
        "status": "running",
    }


def finish(man: dict, out_dir: str) -> str:
    man["finished_utc"] = _utc()
    if "driver_passes" in man:
        applied, missing, forb = set(), set(), 0
        for p in man["driver_passes"]:
            ev = p.get("evidence") or {}
            applied.update(ev.get("applied", []))
            missing.update(ev.get("missing", []))
            forb += len(ev.get("forbidden", []))
        man["levers_evidenced"] = sorted(applied)
        from . import stack as _stack

        man["activation"]["proven"] = bool(_stack.status().get("proven"))
        man["activation"]["proven_by"] = _stack.status().get("proven_by")
        man["levers_missing"] = sorted(missing)
        man["forbidden_lines"] = forb
    return write(man, out_dir)


def write(man: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, NAME)
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
    return path
