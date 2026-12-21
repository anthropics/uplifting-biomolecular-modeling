"""Run upstream's E1.tools.score CLI with the `exact` optimizations enabled.

Usage:
    python -m e1_opt.kit_score --det 0|1 --variant V --pins-path P -- <E1.tools.score options>
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import re
import runpy
import signal
import subprocess
import sys
import threading
import time
from typing import List, Optional, Tuple

from . import report
from ._names import MUST_BE_ABSENT_PREFIXES

TOOL_MODULE = "E1.tools.score"
CHILD_PREFIXES = (report.STOCK_PREFIX, report.KIT_PREFIX)
RE_KIT_LINE = re.compile(r"^\[e1-opt\] (?:KIT|OPTIMIZATION)\b")
PR_SET_PDEATHSIG = 1
KIT_REFUSED = "KitRefused"  # Must match the kit's exception class name.
# Last line of an uncaught kit error on the child's stderr.
RE_KIT_REFUSED = re.compile(r"^(?:[\w.]+\.)?(?:" + KIT_REFUSED + r"|PinDrift|PinUncensused): (?P<reason>.+)$")


def command(
    python: str, tool_args: List[str], *, det: int = 0, variant: Optional[str] = None, pins_path: Optional[str] = None
) -> List[str]:
    return [
        python, "-m", "e1_opt.kit_score", "--det", str(int(det)), "--variant", str(variant),
        "--pins-path", str(pins_path), "--", *tool_args,
    ]


def relay(
    cmd: List[str], env: dict, cwd: Optional[str] = None, out=None, timeout: Optional[float] = None, err=None
) -> Tuple[int, float, List[str]]:
    """Run `cmd`, relay its stdout and stderr, and collect the kit's status lines.

    Returns (exit_code, wall_s, kit_lines).
    """
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    t0 = time.perf_counter()
    prctl = getattr(ctypes.CDLL(None), "prctl", None)
    p = subprocess.Popen(
        cmd,
        env=env,
        cwd=cwd,
        close_fds=False,
        preexec_fn=prctl and (lambda: prctl(PR_SET_PDEATHSIG, ctypes.c_ulong(signal.SIGTERM))),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1,
    )
    kit_lines, err_lines = [], []

    def pump_err():
        for line in p.stderr:
            if report.fell_back([line]):
                kit_lines.append(line)
            with contextlib.suppress(OSError, ValueError):  # Keep reading so the child can't block on a full pipe.
                err.write(line)
                err.flush()
            s = line.rstrip("\n")
            if RE_KIT_REFUSED.match(s):
                err_lines.append(s)

    t = threading.Thread(target=pump_err, daemon=True)
    t.start()
    try:
        for line in p.stdout:
            if report.should_print(line):
                out.write(line)
                out.flush()
            s = line.rstrip("\n")
            if (
                RE_KIT_LINE.match(s)
                or report.RE_NOT_ACTIVE.match(s)
                or s.startswith(CHILD_PREFIXES)
                or s.startswith(MUST_BE_ABSENT_PREFIXES)
            ):
                kit_lines.append(s)
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
        rc = rc if rc else 124
    finally:
        t.join()
        for stream in (p.stdout, p.stderr):
            if stream:
                stream.close()
    return rc, time.perf_counter() - t0, kit_lines + err_lines


def refusal(kit_lines: List[str]) -> Optional[str]:
    for s in kit_lines:
        m = RE_KIT_REFUSED.match(s)
        if m:
            return m.group("reason")
    return None


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m e1_opt.kit_score", description="Run E1.tools.score with the optimizations on"
    )
    ap.add_argument("--det", type=int, default=0, choices=(0, 1))
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pins-path", required=True)
    ap.add_argument("tool_args", nargs=argparse.REMAINDER, help="Options for E1.tools.score, after --")
    a = ap.parse_args(argv)
    if a.tool_args and a.tool_args[0] == "--":
        a.tool_args = a.tool_args[1:]
    return a


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    report.IN_SUBPROCESS = True
    from . import stack, stock_score

    pins = stock_score.load_pins_by_path(a.pins_path)
    if a.det:
        from . import det

        det.apply_env(pins, 1)
        det.apply_torch(pins, 1)
    stack.arm("exact", a.variant, det=bool(a.det))
    sys.argv = [TOOL_MODULE, *a.tool_args]
    try:
        runpy.run_module(TOOL_MODULE, run_name="__main__", alter_sys=True)
    except SystemExit as e:
        code = e.code
        return 0 if code is None else (code if isinstance(code, int) else 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
