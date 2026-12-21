"""Run the design driver script in a fresh Python process."""

from __future__ import annotations

import os
import sys
from typing import Callable, List, Optional, Tuple

from . import det, stack
from .modes import DRIVER_RELPATH, Resolution


def strip_env(env: dict, prefixes: List[str], exceptions: List[str]) -> Tuple[dict, List[str]]:
    """Drop variables whose names start with any of `prefixes`, except `exceptions`."""
    out, dropped = {}, []
    for k, v in env.items():
        if any(k.startswith(p) for p in prefixes) and k not in exceptions:
            dropped.append(k)
            continue
        out[k] = v
    return out, dropped


def compose(
    res: Resolution,
    *,
    seed: int,
    out_dir: str,
    tag: str,
    shape_flags: List[str],
    settings_flags: List[str],
    det_level: int,
    features_out: Optional[str] = None,
    base_env: Optional[dict] = None,
    python: Optional[str] = None,
) -> Tuple[List[str], dict, dict]:
    """Return (argv, env, notes) for one driver run."""
    base_env = dict(os.environ if base_env is None else base_env)
    p = stack.pins()
    prefixes = stack.stock_env_absent(p)
    env, dropped = strip_env(base_env, prefixes, stack.stock_env_exceptions(p))
    for k in stack.PACKAGE_ENV:
        if env.pop(k, None) is not None and k not in dropped:
            dropped.append(k)
    if env.get(stack.LIBRARY_CACHE_ENV):
        env[stack.LIBRARY_CACHE_ENV] = stack.absolute(env[stack.LIBRARY_CACHE_ENV])
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(map(stack.absolute, filter(None, env["PYTHONPATH"].split(os.pathsep))))
    env.update(res.env)
    if res.mode in ("fast", "big"):
        stack.turn_off_xla_rematerialization(env)
    env = det.apply_env(env, det_level)
    argv = [
        python or os.path.abspath(sys.executable), os.path.join(stack.kit_home(), DRIVER_RELPATH), "--tag", tag,
        "--out", out_dir, "--seed", str(seed),
    ]
    argv += list(shape_flags) + list(settings_flags) + list(res.flags)
    if features_out:
        argv += ["--features-out", features_out]
    notes = {
        "dropped": dropped,
        "row_env": dict(res.env),
        "det_env": {k: env[k] for k in det.ENV if k in env},
        "cwd": os.path.join(stack.kit_home(), "tools"),
    }
    return argv, env, notes


def run_logged(
    cmd: List[str], on_line: Callable[[str], None], timeout: Optional[float] = None, **popen_kw
) -> Tuple[int, bool]:
    """Run `cmd` in its own process group, streaming merged output to `on_line`.

    Returns (exit_code, timed_out).
    """
    from opt_core.process import run_logged as core_run_logged

    res = core_run_logged(list(cmd), timeout_s=timeout, on_line=lambda line: on_line(line.rstrip("\n")), **popen_kw)
    return res.rc, res.timed_out


def launch(
    argv: List[str], env: dict, *, cwd: str, timeout: Optional[float], on_line: Callable[[str], None]
) -> Tuple[int, bool]:
    return run_logged(argv, on_line, timeout=timeout, cwd=cwd, env=env)
