"""Launch colabfold_batch with or without the kit's optimizations.

Mode `off` removes kit variables and kit directories from the environment and checks that none remain.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Callable, List, Optional

from opt_core import process as _core_process

from . import ablation as _ablation, manifest as _manifest, modes as _modes, report as _report
from .stack import KIT_MODULE_FILE, PACKAGE_ENV_PREFIXES, kit_home, pins

STOCK_CLI = "colabfold_batch"
IMPORT_FORM = "import sys; from colabfold.batch import main; sys.exit(main())"
IMPORT_FORM_NAME = "import-form"
FORMS = (STOCK_CLI, IMPORT_FORM_NAME)


class LaunchError(RuntimeError):
    """Raised when colabfold_batch cannot be launched on this interpreter."""


def script_interpreter(path: str) -> Optional[str]:
    """Return the interpreter named by a script's shebang, or None if there is none."""
    with open(path, "rb") as fh:
        first = fh.readline(512)
    if not first.startswith(b"#!"):
        return None
    return first[2:].decode("utf-8", "replace").strip().split()[0] if first[2:].strip() else None


def importable(name: str) -> bool:
    """Return whether a top-level module can be imported on this interpreter."""
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def launch_form(executable: Optional[str] = None) -> dict:
    """Return how to launch colabfold_batch on an interpreter, and why.

    Use the console script if its shebang names that interpreter, else `python -c`.
    """
    py = executable or sys.executable
    script = os.path.join(os.path.dirname(py), STOCK_CLI)
    d = {
        "argv": None,
        "form": None,
        "script": script if os.path.isfile(script) else None,
        "shebang": None,
        "reason": None,
    }
    if d["script"]:
        d["shebang"] = script_interpreter(script)
        if d["shebang"] is not None and os.path.realpath(d["shebang"]) == os.path.realpath(py):
            d.update(
                argv=[script],
                form=STOCK_CLI,
                reason=f"the console script beside the interpreter, its shebang naming it ({d['shebang']})",
            )
            return d
        why = f"{script} has the shebang {d['shebang']!r}, not this interpreter ({py})"
    else:
        why = f"no {STOCK_CLI} beside {py}"
    if os.path.realpath(py) == os.path.realpath(sys.executable) and not importable("colabfold"):
        raise LaunchError(
            f"cannot start colabfold_batch: {why}, and {py} cannot import colabfold. "
            "Run: pip install 'colabfold[alphafold]==1.6.1'"
        )
    d.update(
        argv=[py, "-c", IMPORT_FORM],
        form=IMPORT_FORM_NAME,
        reason=f"{why}: the import form runs the script's body on this interpreter",
    )
    return d


def cli_argv(executable: Optional[str] = None) -> List[str]:
    return launch_form(executable)["argv"]


def cli_name(argv: List[str]) -> str:
    return STOCK_CLI if os.path.basename(argv[0]) == STOCK_CLI else IMPORT_FORM_NAME


def compose(
    options: Optional[List[str]], input_path: str, results: str, data_dir: Optional[str] = None, dashdash: bool = False
) -> List[str]:
    """Build the model process's argv, adding `--data` when `data_dir` is given."""
    argv = cli_argv() + list(options or [])
    if data_dir:
        argv += ["--data", data_dir]
    if dashdash:
        argv.append("--")
    argv += [input_path, results]
    return argv


def _prefixes() -> tuple:
    return tuple(pins().get("stock_proof", {}).get("must_be_absent_prefixes", list(PACKAGE_ENV_PREFIXES)))


def _is_kit_dir(p: str) -> bool:
    """Return whether `p` contains af2_pallas_attn.py, directly or under af2_pallas_flash/."""
    return os.path.isfile(os.path.join(p, _modes.KIT_MODULE + ".py")) or os.path.isfile(
        os.path.join(p, KIT_MODULE_FILE)
    )


def _kit_dirs_on(pythonpath: Optional[str]) -> List[str]:
    try:
        kit = os.path.realpath(kit_home())
    except FileNotFoundError:
        kit = None
    out = []
    for p in (pythonpath or "").split(os.pathsep):
        if p and ((kit and os.path.realpath(p).startswith(kit)) or _is_kit_dir(p)):
            out.append(p)
    return out


def stock_env(environ: Optional[dict] = None) -> dict:
    """Return the caller's environment without kit variables or kit directories on PYTHONPATH."""
    environ = dict(os.environ if environ is None else environ)
    prefixes = _prefixes()
    env = {k: v for k, v in environ.items() if not k.startswith(prefixes) and k != _ablation.ENV}
    if "PYTHONPATH" in env:
        bad = set(_kit_dirs_on(env["PYTHONPATH"]))
        keep = [p for p in env["PYTHONPATH"].split(os.pathsep) if p not in bad]
        if keep:
            env["PYTHONPATH"] = os.pathsep.join(keep)
        else:
            env.pop("PYTHONPATH")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def fast_env(
    mode: str, environ: Optional[dict] = None, launch_id: Optional[str] = None, work_dir: Optional[str] = None
) -> dict:
    """Return the environment for a mode other than `off`, with COLABFOLD_OPT set to `mode`.

    Drop the caller's AF_PALLAS_ATTN* and COLABFOLD_OPT_WORK_DIR variables.
    """
    env = {
        k: v for k, v in dict(os.environ if environ is None else environ).items() if not k.startswith(_modes.KIT_SWITCH)
    }
    env[_modes.ENV] = mode
    if launch_id:
        env[_manifest.ENV_LAUNCH_ID] = launch_id
    env.pop(_manifest.ENV_WORK_DIR, None)
    if work_dir:
        env[_manifest.ENV_WORK_DIR] = work_dir
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def proof(env: dict, argv: List[str]) -> dict:
    prefixes = _prefixes()
    present = sorted(k for k in env if k.startswith(prefixes) or k == _ablation.ENV)
    kit_dirs = _kit_dirs_on(env.get("PYTHONPATH"))
    return {
        "cli": cli_name(argv),
        "argv0": argv[0],
        "launch": launch_form(),
        "prefixes": list(prefixes),
        "env_present": present,
        "kit_dirs": kit_dirs,
        "ok": not present and not kit_dirs,
    }


def proof_line(p: dict) -> str:
    return _report.stock_line(p)


def run_logged(argv: List[str], env: dict, cwd: str, on_line: Callable[[str], None]) -> int:
    """Run argv to completion, passing each output line to `on_line`, and return its exit code."""
    return _core_process.run_logged(argv, timeout_s=None, on_line=on_line, env=env, cwd=cwd).rc
