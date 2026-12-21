"""Write the run manifest `opt_manifest.json` for the `design` command."""

from __future__ import annotations

import contextlib
import json
import os
from typing import List, Mapping, Optional

from opt_core import manifest as _core

from . import __version__, stack

SCHEMA = "esm_if1_opt.manifest/4"
FILENAME = _core.FILENAME
TIMING = "timing.jsonl"


def read_records(path: str) -> List[dict]:
    """Read `timing.jsonl` records, keeping unparseable lines as MALFORMED entries."""
    out: List[dict] = []
    with contextlib.suppress(OSError), open(path, encoding="utf-8") as fh:
        for n, ln in enumerate(fh, 1):
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                out.append({"kind": "MALFORMED", "line": n})
    return out


def read_proof(path: str) -> Optional[dict]:
    # Tolerate a missing file or one being rewritten concurrently.
    with contextlib.suppress(FileNotFoundError, ValueError), open(path, encoding="utf-8") as fh:
        return json.load(fh)
    return None


def proof_ok(path: str) -> bool:
    p = read_proof(path)
    return bool(p and p.get("ok"))


def device_of(records: List[dict]) -> str:
    """Return the device from the STARTUP record, or `none` if absent."""
    return str(next((r.get("device") for r in records if r.get("kind") == "STARTUP" and r.get("device")), "none"))


def stack_block(records: List[dict]) -> dict:
    kern = next((r for r in records if r.get("kind") == "KERNELS"), {})
    return _core.stack_block(
        gpu=stack.gpu(), torch_version=kern.get("torch"), cuda=kern.get("cuda"), stack_key=stack.stack_key()
    )


def write_run(
    out_dir: str,
    *,
    mode: str,
    route: str,
    report_: Mapping,
    command: List[str],
    kit: Mapping,
    census: Mapping,
    exit_: Mapping,
    wall_s: float,
    records: Optional[List[dict]] = None,
) -> str:
    """Assemble and write `<out_dir>/opt_manifest.json` and return its path."""
    recs = read_records(os.path.join(out_dir, TIMING)) if records is None else list(records)
    kit_block = dict(kit)
    kit_block.setdefault("lines", recs)
    doc = _core.build(
        package="esm_if1_opt",
        package_version=__version__,
        schema=SCHEMA,
        mode=mode,
        report=report_,
        route=route,
        command=list(command),
        stack=stack_block(recs),
        pass_=dict(census, wall_s=round(float(wall_s), 3)),
        exit_=dict(exit_),
        kit=kit_block,
    )
    return _core.write(os.path.join(out_dir, FILENAME), doc)


def line(path: str) -> str:
    from . import TAG

    return _core.line(TAG, path)
