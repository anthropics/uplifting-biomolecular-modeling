"""Warm a mode's Triton kernel cache by folding bundled inputs built from 1BRS.

The input sizes cover most of the token-count specializations in the kernels.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from typing import Optional

from . import fold as _fold
from . import inputs as _inputs
from . import report as _report
from . import stack as _stack


class WarmError(RuntimeError):
    pass


WARM_INPUT = "1brs_tiles.json"  # Four inputs of 199 to 796 tokens built from 1BRS.
WARM_OVERRIDES: tuple = ()
WARM_SEED = 0


def warm_items() -> list:
    return _inputs.load(os.path.join(_stack.kit_home(), "public_inputs", WARM_INPUT))


def public_input(out_dir: str) -> str:
    return _inputs.write(warm_items(), os.path.join(out_dir, "input", WARM_INPUT))


def run(
    mode: str,
    *,
    ckpt: Optional[str] = None,
    out_dir: Optional[str] = None,
    log_path: Optional[str] = None,
    allow_partial: bool = False,
) -> dict:
    if (mode or "").strip().lower() == "off":
        raise WarmError("warm does not support --mode off. Use pred --mode off to run the original code")
    if _stack.gpu_info() is None:
        raise WarmError("no CUDA GPU found (nvidia-smi), so there are no kernels to compile")
    od = out_dir or tempfile.mkdtemp(prefix="rosettafold3_warm_")
    t0 = time.time()
    inp = public_input(od)
    log = log_path or os.path.join(od, "warm.log")
    logged = os.path.getsize(log) if os.path.isfile(log) else 0
    with _fold.following(log, logged) as shown:
        rec = _fold.run(
            mode,
            inputs=inp,
            out_dir=od,
            ckpt=ckpt,
            overrides=WARM_OVERRIDES,
            seeds=[WARM_SEED],
            log_path=log,
            allow_partial=allow_partial,
        )
    for line in _fold.log_notes(rec, log, logged):
        if line not in shown and "msa_path" not in line:  # Warming up needs no MSAs.
            print(line, file=sys.stderr, flush=True)
    res = {
        "status": rec["status"],
        "mode": mode,
        "items": [it["name"] for it in _inputs.load(inp)],
        "wall_s": round(time.time() - t0, 1),
        "out_dir": od,
        "runs": rec["runs"],
        "tree_state": rec["tree_state"],
    }
    if rec["status"] == "PASS" and out_dir is None:
        shutil.rmtree(od, ignore_errors=True)
        res["out_dir"] = None
    return res


def summary_line(res: dict) -> str:
    return (
        f"{_report.PREFIX} warm {res['status']} mode={res['mode']} items={len(res['items'])}:{WARM_INPUT} "
        f"wall_s={res['wall_s']} tree={res['tree_state']}"
    )
