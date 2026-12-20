"""Run the upstream atlasfold CLI in a clean subprocess for mode `off`."""

import os
import subprocess
import sys
from typing import List, Sequence

ABSENT_PREFIXES = ("ATLASFOLD_OPT", "AFO_", "FPF_", "OPT_CORE_")


def clean_env(extra: dict = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(k.startswith(p) for p in ABSENT_PREFIXES)}
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and os.path.abspath(p) != here]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    # Cap Numba threads at the CPU count, or upstream's request for four fails.
    if hasattr(os, "sched_getaffinity") and (cpus := len(os.sched_getaffinity(0))) < 4:
        env.setdefault("NUMBA_NUM_THREADS", str(cpus))
    env.update(extra or {})
    return env


# The subprocess loads phase_timing.py by path, since clean_env() removes opt/ from PYTHONPATH.
PHASE_TIMING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_timing.py")
BOOT = (
    f"import importlib.util, sys; _s = importlib.util.spec_from_file_location('afo_phase_timing', {PHASE_TIMING!r}); "
    "_m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m); _m.install(); "
    "from atlasfold.cli import main; sys.exit(main())"
)


def command(stock_argv: Sequence[str]) -> List[str]:
    return [sys.executable, "-c", BOOT, *stock_argv]


def run(stock_argv: Sequence[str], extra_env: dict = None) -> int:
    try:
        from opt_core.process import sigterm_on_parent_exit

        ends_with_us = sigterm_on_parent_exit()
    except ImportError:
        ends_with_us = None
    # Keep fds open so process substitution inputs work.
    return subprocess.call(command(stock_argv), env=clean_env(extra_env), preexec_fn=ends_with_us, close_fds=False)
