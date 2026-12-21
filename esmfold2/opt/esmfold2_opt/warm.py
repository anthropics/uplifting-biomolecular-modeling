"""Warm the Triton kernel cache by running one single-seed prediction in a subprocess."""

from __future__ import annotations

import glob
import os
import shutil
import sys
import tempfile
import time
from typing import Callable, List, Optional, Tuple

from .report import EXIT_NOT_ACTIVE, PREFIX

EXAMPLE_ITEMS_RELPATH = os.path.join("tests", "example_inputs.json")
ACTIVATION_RX = f"{PREFIX} ACTIVE "
APPLIED_RX = f"{PREFIX} APPLIED "
NOT_ACTIVE_RX = f"{PREFIX} NOT ACTIVE"


def run_logged(cmd: List[str], on_line: Callable[[str], None], **popen_kw) -> int:
    from opt_core.process import run_logged as _run

    return _run(cmd, timeout_s=None, on_line=on_line, **popen_kw).rc


def example_items() -> str:
    from . import stack

    p = os.path.join(stack.kit_home(), EXAMPLE_ITEMS_RELPATH)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"example input file not found: {p}")
    return p


def _cache_count() -> Optional[int]:
    d = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".triton", "cache")
    if not os.path.isdir(d):
        return 0
    return sum(1 for _ in glob.glob(os.path.join(d, "**", "*"), recursive=True))


def run(
    mode: str,
    variant: str,
    log_path: Optional[str] = None,
    echo: bool = True,
    keep: bool = False,
    line: Optional[str] = None,
) -> dict:
    """Run one warm-up prediction and return a dict describing its result."""
    import json

    items = example_items()
    with open(items, "r", encoding="utf-8") as fh:
        first = json.load(fh)[0]
    tmp = tempfile.mkdtemp(prefix="esmfold2_opt_warm_")
    items_one = os.path.join(tmp, "warm_item.json")
    with open(items_one, "w", encoding="utf-8") as fh:
        json.dump([first], fh)
    out_dir = os.path.join(tmp, "out")
    log_path = log_path or os.path.abspath(f"esmfold2_opt_warm_{time.strftime('%Y%m%dT%H%M%S')}.log")
    cmd = [
        sys.executable, "-m", "esmfold2_opt", "pred", "--mode", mode, "--variant", variant, "--input", items_one,
        "--out_dir", out_dir, "--seeds", "0",
    ]
    before = _cache_count()
    t0 = time.time()
    lines = []
    with open(log_path, "w", encoding="utf-8") as log:

        def on_line(line: str) -> None:
            lines.append(line)
            log.write(line)
            log.flush()
            if echo or f"{PREFIX} WARNING" in line:
                sys.stderr.write(line)
                sys.stderr.flush()

        rc = run_logged(cmd, on_line)
    wall = time.time() - t0
    activation = next((ln.strip() for ln in lines if ACTIVATION_RX in ln or NOT_ACTIVE_RX in ln), None)
    applied = next((ln.strip() for ln in lines if APPLIED_RX in ln or f"] Running with --mode {mode}." in ln), None)
    from . import outputs  # Lazy import, since `outputs` needs numpy.

    n_cif = len(glob.glob(os.path.join(out_dir, outputs.CIF_DIR, "*.cif")))
    res = {
        "status": "PASS" if (rc == 0 and n_cif > 0 and (mode == "off" or applied)) else "FAIL",
        "mode": mode,
        "variant": variant,
        "activation": activation,
        "applied": applied,
        "exit_code": rc,
        "wall_s": round(wall, 1),
        "log": log_path,
        "predictions": n_cif,
        "triton_cache_files": {"before": before, "after": _cache_count()},
        "command": cmd,
    }
    if rc != 0:
        res["reason"] = f"pred exited {rc}" + (
            " (see the NOT ACTIVE line for the reason)" if rc == EXIT_NOT_ACTIVE else ""
        )
    elif n_cif == 0:
        res["reason"] = "no prediction written"
    elif mode != "off" and any("(--mode off) instead of" in ln for ln in lines):
        res.update(
            status="FAIL",
            exit_code=EXIT_NOT_ACTIVE,
            reason=f"{mode} mode could not be set up, so nothing was warmed up (see the WARNING line)",
        )
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        res["out_dir"] = out_dir
    return res


def summary_line(res: dict) -> str:
    tc = res.get("triton_cache_files") or {}
    return (
        f"{PREFIX} WARM {res.get('status')} mode={res.get('mode')} variant={res.get('variant')} "
        f"predictions={res.get('predictions')} triton_cache={tc.get('before')}->{tc.get('after')} "
        f"rc={res.get('exit_code')} wall={res.get('wall_s')}s log={res.get('log')}"
        + (f" reason={res['reason']}" if res.get("reason") else "")
    )
