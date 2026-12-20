"""Run upstream's E1.tools.score CLI for mode `off`.

Checks that no kit variables, modules or paths are present, then runs the tool's `__main__`.

Usage:
    python -s -m e1_opt.stock_score --variant <v> --det <0|1> --pins-path <file> -- <tool options>
"""

from __future__ import annotations

import argparse
import glob
import os
import runpy
import site
import sys
from typing import List, Optional

PREFIX = "[e1-opt off]"
from ._names import (
    MUST_BE_ABSENT_PREFIXES,
    ABSENT_STARRED,
    KIT_MODULE_PREFIXES,
    KIT_DIR_MARKERS,
    PINS_MODULE_NAME,
    EXIT_NOT_CLEAN,
)


def clean_env(environ=None, extra_unset=(), keep=()) -> tuple:
    """Return a copy of `environ` without kit variables or paths, plus the removed variable names."""
    environ = os.environ if environ is None else environ
    env, unset = {}, []
    for k, v in environ.items():
        if (k.startswith(MUST_BE_ABSENT_PREFIXES) and k not in keep) or k in extra_unset:
            unset.append(k)
            continue
        env[k] = v
    pp = env.get("PYTHONPATH")
    if pp:
        keep = [p for p in pp.split(os.pathsep) if p and not _is_kit_dir(p)]
        if keep:
            env["PYTHONPATH"] = os.pathsep.join(keep)
        else:
            env.pop("PYTHONPATH", None)
    return env, sorted(unset)


def command(python: str, variant: str, det: int, pins_path: str, tool_args: List[str]) -> List[str]:
    # Hide pip's per-user directory, unless E1 or the kit is installed there.
    isolate = (
        [] if site.USER_SITE in sys.path and glob.glob("[eE]1[-_]*.dist-info", root_dir=site.USER_SITE) else ["-s"]
    )
    return [
        python, *isolate, "-m", "e1_opt.stock_score", "--variant", variant, "--det", str(int(det)),
        "--pins-path", pins_path, "--", *tool_args,
    ]


def _is_kit_dir(p: str) -> bool:
    q = os.path.abspath(p) if p else ""
    return any(m in q for m in KIT_DIR_MARKERS)


def env_proof(environ=None, modules=None, path=None) -> dict:
    """Report kit variables, modules and sys.path entries visible to this process."""
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    present = sorted(k for k in environ if k.startswith(MUST_BE_ABSENT_PREFIXES))
    kit_modules = sorted(m for m in modules if m.split(".")[0] in KIT_MODULE_PREFIXES)
    kit_dirs = sorted({p for p in path if p and _is_kit_dir(p)})
    absent = list(ABSENT_STARRED)
    return {
        "ok": not present and not kit_modules and not kit_dirs,
        "present": present,
        "absent": absent,
        "kit_modules": kit_modules,
        "kit_dirs": kit_dirs,
    }


def env_check_lines(environ=None) -> List[str]:
    environ = os.environ if environ is None else environ
    return [f"{k}={environ[k]}" for k in sorted(environ) if k.startswith(MUST_BE_ABSENT_PREFIXES)]


def env_clean_line(proof: dict) -> str:
    return f"{PREFIX} Environment check passed: absent={','.join(proof['absent'])} kit_modules=none kit_dirs=none"


def env_failed_line(proof: dict) -> str:
    return (
        f"{PREFIX} ERROR: Mode off needs an environment without the kit's variables, modules or paths: "
        f"present={','.join(proof['present']) or 'none'} kit_modules={','.join(proof['kit_modules']) or 'none'} "
        f"kit_dirs={','.join(proof['kit_dirs']) or 'none'}"
    )


def load_pins_by_path(path: str):
    """Load the pins module from its file so that no `e1_engines.*` package is imported."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(PINS_MODULE_NAME, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PINS_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def arm_pin(pins, size: str) -> None:
    """Patch E1Scorer.__init__ to call `apply_autotune_pin` on the first construction."""
    import E1.scorer as SC

    orig = SC.E1Scorer.__init__
    state = {"done": False}

    def __init__(self, model, *args, **kwargs):
        if not state["done"]:
            state["done"] = True
            pins.apply_autotune_pin(size)
        orig(self, model, *args, **kwargs)

    __init__.__wrapped__ = orig
    SC.E1Scorer.__init__ = __init__


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -s -m e1_opt.stock_score", description="Run the original E1.tools.score (mode off)"
    )
    ap.add_argument("--variant", required=True)
    ap.add_argument("--det", type=int, default=0, choices=(0, 1))
    ap.add_argument("--pins-path", default=None, help="Path to the kit's pins.py, which lists the expected versions")
    ap.add_argument("tool_args", nargs=argparse.REMAINDER, help="Options for E1.tools.score, after --")
    a = ap.parse_args(argv)
    if a.tool_args and a.tool_args[0] == "--":
        a.tool_args = a.tool_args[1:]
    return a


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    proof = env_proof()
    if not proof["ok"]:
        print(env_failed_line(proof), flush=True)
        for ln in env_check_lines():
            print(ln, flush=True)
        return EXIT_NOT_CLEAN
    print(env_clean_line(proof), flush=True)
    if not a.pins_path or not os.path.isfile(a.pins_path):
        print(
            f"{PREFIX} NOT ACTIVE: --pins-path must be the path to the kit's pins.py, got {a.pins_path!r}", flush=True
        )
        return EXIT_NOT_CLEAN
    from . import accel

    route = accel.route_name("off")
    from . import report, stack

    report.IN_SUBPROCESS = True
    stack.use_own_kernel()
    pins = load_pins_by_path(a.pins_path)
    if a.det:
        from . import det

        det.apply_env(pins, 1)  # Set the environment before torch is imported.
        det.apply_torch(pins, 1)
        arm_pin(pins, a.variant)
    accel.install("off", route, pins)
    sys.argv = ["E1.tools.score", *a.tool_args]
    try:
        runpy.run_module("E1.tools.score", run_name="__main__", alter_sys=True)
    except SystemExit as e:
        code = e.code
        return 0 if code is None else (code if isinstance(code, int) else 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
