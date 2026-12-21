"""Warm the Triton and GPU driver caches with a small `pred_bw` run.

The run covers the first `n` regions of a regions file. `n` defaults to 64, upstream's default batch
size, as in parsers.py:223.
"""

import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

from . import report as _report, stack

DATA_ENV = {
    "model": "CHROMBPNET_OPT_MODEL",
    "genome": "CHROMBPNET_OPT_GENOME",
    "regions": "CHROMBPNET_OPT_REGIONS",
    "chrom_sizes": "CHROMBPNET_OPT_CHROM_SIZES",
    "bigwig": "CHROMBPNET_OPT_BIGWIG",
}

STOCK_BATCH_DEFAULT = 64  # Upstream -bs default, from chrombpnet/parsers.py:223.
OUTPUTS = ("_chrombpnet.bw", "_chrombpnet_preds.bed")


def run(
    mode: str = "fast",
    regions: Optional[str] = None,
    n: Optional[int] = None,
    out_dir: Optional[str] = None,
    timeout: float = 1800.0,
    stream=None,
) -> dict:
    stream = stream or sys.stderr
    t0 = time.perf_counter()
    try:
        stack.kit_home()
    except stack.ActivationError as e:
        _report.print_mode_line({"active": False, "mode": mode, "reason": str(e)})
        return {"ok": False, "inactive": True, "reason": str(e)}
    data = {k: os.environ.get(v) for k, v in DATA_ENV.items()}
    regions = regions or data.get("regions")
    missing = [DATA_ENV[k] for k in ("model", "genome", "chrom_sizes") if not data.get(k)] + (
        [] if regions else [DATA_ENV["regions"]]
    )
    if missing:
        print(
            "{} Warm-up failed. Set these environment variables first: {}".format(_report.PREFIX, ",".join(missing)),
            file=stream,
            flush=True,
        )
        return {"ok": False, "reason": "unset: " + ",".join(missing)}
    n = int(n or STOCK_BATCH_DEFAULT)
    out_dir = os.path.realpath(out_dir or tempfile.mkdtemp(prefix="chrombpnet_opt_warm_"))
    os.makedirs(out_dir, exist_ok=True)
    bed = os.path.join(out_dir, "warm_regions.bed")
    opener = __import__("gzip").open if regions.endswith(".gz") else open
    with opener(regions, "rt") as fh, open(bed, "w") as out:
        for i, line in enumerate(fh):
            if i >= n:
                break
            out.write(line)
    prefix = os.path.join(out_dir, "warm")
    argv = (
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path[:] = filter(None, sys.path); import runpy; "
                "runpy.run_module('chrombpnet_opt', None, '__main__', True)"
            ),
            "pred_bw",
            "--mode",
            mode,
        ]
        + [
            "-cm", data["model"], "-r", bed, "-g", data["genome"], "-c", data["chrom_sizes"], "-op", prefix,
            "-os", prefix + "_stats",
        ]
        + (["-bw", data["bigwig"]] if data.get("bigwig") else [])
    )
    env = dict(os.environ)
    env.pop(stack.ENV, None)
    try:
        rc = subprocess.run(argv, env=env, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        rc = None
    ok = rc == 0 and all(os.path.isfile(prefix + s) and os.path.getsize(prefix + s) > 0 for s in OUTPUTS)
    inactive = rc == 3  # Exit code 3 means the kit was inactive.
    line = "{} Warm-up {} (mode {}, {} regions, exit code {}, {:.0f} s). Output folder: {}".format(
        _report.PREFIX,
        "finished" if ok else "failed",
        mode,
        n,
        rc if rc is not None else "none: timed out",
        time.perf_counter() - t0,
        out_dir,
    )
    print(line, file=stream, flush=True)
    return {"ok": ok, "inactive": inactive, "rc": rc, "out_dir": out_dir, "line": line, "argv": argv}
