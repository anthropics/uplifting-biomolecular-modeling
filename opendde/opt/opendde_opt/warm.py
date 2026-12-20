"""Warm the JIT caches by running one tiny prediction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from opt_core.weights_folder import _absolute

from . import manifest, modes, nostdin
from . import report as _report


# Example input as in the upstream README "Running Your First Prediction", verbatim.
WARM_QUERY = [
    {"name": "tiny", "modelSeeds": [101], "sequences": [{"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}}]}
]
# Use bf16, this kit's default dtype, so bf16 predictions reuse the warmed caches.
WARM_FLAGS = [
    "--cycle", "10", "--step", "200", "--sample", "1", "--dtype", "bf16", "--model_name", "opendde_v1",
    "--use_msa", "false", "--use_template", "false", "--use_rna_msa", "false", "--need_atom_confidence", "true",
]


def run(mode_or_line: str, out_dir: str | None = None, *, keep: bool = False) -> dict:
    out_dir = _absolute(out_dir or tempfile.mkdtemp(prefix="opendde_warm_"))
    os.makedirs(out_dir, exist_ok=True)
    q = os.path.join(out_dir, "warm_query.json")
    with open(q, "w") as fh:
        json.dump(WARM_QUERY, fh, indent=1)
    pred_dir = os.path.join(out_dir, "pred")
    if os.path.lexists(pred_dir):  # Don't reuse an existing directory, since pred_dir may be deleted below.
        pred_dir = tempfile.mkdtemp(prefix="pred_", dir=out_dir)
    cmd = [sys.executable, "-m", "opendde_opt", "pred", "--mode", mode_or_line, "-i", q, "-o", pred_dir, *WARM_FLAGS]
    t0 = time.time()
    log_path = os.path.join(out_dir, "warm.log")
    with open(log_path, "w") as logf:
        rc = subprocess.call(cmd, stdin=nostdin.CHILD_STDIN, stdout=logf, stderr=subprocess.STDOUT)
    wall = round(time.time() - t0, 1)
    mp = os.path.join(pred_dir, "opt_manifest.json")
    man = json.load(open(os.open(mp, os.O_RDONLY | os.O_NOFOLLOW))) if os.path.isfile(mp) else None
    if man:
        manifest.write(out_dir, man)  # A copy would keep the setuid bit of a file that someone swapped in.
    n_files = (man or {}).get("outputs", {}).get("n_files") if man else None
    if not keep and os.path.isdir(pred_dir):
        shutil.rmtree(pred_dir, ignore_errors=True)
    status = "PASS" if (rc == 0 and man and (n_files or 0) > 0) else "FAIL"
    return {
        "status": status,
        "rc": rc,
        "wall_s": wall,
        "log": log_path,
        "out": out_dir,
        "selection": mode_or_line,
        "n_files": n_files,
        "levers": (man or {}).get("activation", {}).get("levers_applied") if man else None,
        "cmd": cmd,
    }


def summary_line(r: dict) -> str:
    return (
        f"{_report.PREFIX} WARM {r['status']} {r['selection']} rc={r['rc']} wall_s={r['wall_s']} "
        f"files={r.get('n_files')} levers={r.get('levers')} log={r['log']}"
    )
