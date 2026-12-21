"""Launch a ColabDesign run for one mode in a subprocess with a cleaned environment."""

from __future__ import annotations

import os
import sys
import time
from typing import Callable, List, Optional, Tuple

from opt_core import process as _core_process

from . import modes, names, stack


def strip_env(env: dict, prefixes: List[str], keep: Optional[dict] = None) -> Tuple[dict, List[str]]:
    """Remove variables with the given prefixes or in `stack.PACKAGE_ENV`, then add `keep`.

    Return (env, dropped names).
    """
    out, dropped = {}, []
    for k, v in env.items():
        if any(k.startswith(p) for p in prefixes):
            dropped.append(k)
            continue
        out[k] = v
    for k in stack.PACKAGE_ENV:
        if out.pop(k, None) is not None and k not in dropped:
            dropped.append(k)
    out.update(keep or {})
    return out, sorted(dropped)


def compose(
    res: modes.Resolved, script_args: List[str], *, out_dir: str, base_env: Optional[dict] = None, environ=None
) -> Tuple[List[str], dict, dict]:
    """Return (argv, env, notes) for launching mode `res` with `script_args`."""
    base = dict(os.environ if base_env is None else base_env)
    p = stack.pins(environ)
    keep = {}
    env, dropped = strip_env(base, stack.stock_env_absent(p, "stock" if res.route == "stock" else "kit"), keep)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Make cache paths absolute, since the child process runs in another directory.
    for name in filter(env.get, ("MODEL_OPT_JIT_ROOT", "JAX_COMPILATION_CACHE_DIR", "XDG_CACHE_HOME")):
        env[name] = names.absolute(os.path.expanduser(env[name]))
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            path and names.absolute(path) for path in env["PYTHONPATH"].split(os.pathsep)
        )
    pins_path = stack.pins_path(environ)
    if res.route == "stock":
        argv = [sys.executable, "-s", "-m", "colabdesign_opt.stock_launch", "--pins", pins_path, "--", *script_args]
    else:
        argv = [
            sys.executable, "-s", "-m", "colabdesign_opt.kit_launch", "--pins", pins_path,
            "--mode", res.mode, "--", *script_args,
        ]
    notes = {"env_dropped": dropped, "env_kept": keep, "argv": argv}
    return argv, env, notes


def launch(
    argv: List[str],
    env: dict,
    *,
    cwd: str,
    log_path: str,
    timeout: Optional[float],
    echo: Optional[Callable[[str], None]] = None,
) -> dict:
    """Run `argv`, writing each output line to `log_path` and `echo`."""
    lines: List[str] = []
    stamps: List[float] = []
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    echo = echo or (lambda s: (sys.stderr.write(s + "\n"), sys.stderr.flush()))
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as fh:

        def on_line(s: str):
            fh.write(s + "\n")
            fh.flush()
            lines.append(s)
            stamps.append(time.perf_counter() - t0)
            echo(s)

        r = _core_process.run_logged(
            argv, timeout_s=timeout, on_line=lambda raw: on_line(raw.rstrip("\n")), env=env, cwd=cwd
        )
    return {
        "exit_code": r.rc,
        "timed_out": r.timed_out,
        "wall_s": time.perf_counter() - t0,
        "lines": lines,
        "stamps": stamps,
        "log": log_path,
    }
