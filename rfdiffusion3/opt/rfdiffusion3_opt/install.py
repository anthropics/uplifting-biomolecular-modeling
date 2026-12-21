"""Apply, check or remove this kit's file overlay on rfd3 using install.sh.

install.sh runs without this package's environment variables, so that its own rfd3 import does not
trigger autoload. install.sh finds site-packages through `python` on PATH, so the chosen
interpreter's bin directory is put first.

Usage:
    python -m rfdiffusion3_opt.install status|classify|rebind|apply|check-only|uninstall [--python <interpreter>]
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Dict, List, Optional

from . import registry

FLAGS = {
    "status": "--status",
    "classify": "--classify",
    "rebind": "--rebind",
    "apply": "apply",
    "check-only": "--check-only",
    "uninstall": "--uninstall",
}
EXIT_NO_RFD3 = 2
EXIT_REFUSED = 4


class InstallRefused(RuntimeError):
    """Raised when install.sh finds a target file in an unknown state.

    This package never passes --force to override the error.
    """


def _env(python: str) -> Dict[str, str]:
    from . import stack

    env = {k: v for k, v in os.environ.items() if k not in stack.PACKAGE_ENV and k not in stack.lever_names()}
    env["PATH"] = os.path.dirname(os.path.abspath(python)) + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run(action: str, python: Optional[str] = None, kit: Optional[str] = None) -> subprocess.CompletedProcess:
    if action not in FLAGS:
        raise ValueError(f"action must be one of {'|'.join(FLAGS)}")
    kit = kit or registry.kit_home()
    script = os.path.join(kit, "install.sh")
    if not os.path.isfile(script):
        raise FileNotFoundError(f"the kit installer is missing: {script}")
    python = python or sys.executable
    cmd: List[str] = ["bash", script, FLAGS[action]]
    return subprocess.run(cmd, env=_env(python), cwd=kit, capture_output=True, text=True)


def parse_status(text: str) -> Dict[str, str]:
    """Parse `--status` output into {file: state}, plus a "site-packages" entry."""
    out = {}
    for line in text.splitlines():
        if line.startswith("site-packages: "):
            out["site-packages"] = line.split(": ", 1)[1].strip()
        elif line.startswith("  "):
            parts = line.split()
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def apply(python: Optional[str] = None, kit: Optional[str] = None) -> str:
    r = run("apply", python, kit)
    if r.returncode == EXIT_REFUSED:
        raise InstallRefused((r.stdout + r.stderr).strip())
    if r.returncode != 0:
        raise RuntimeError(f"install.sh exited {r.returncode}: {(r.stdout + r.stderr).strip()[-600:]}")
    return r.stdout.strip()


def main(argv: Optional[List[str]] = None) -> int:
    from ._autoload import core_gate

    core_gate()  # Check the opt_core version pin first, since `_env` imports `stack`, which imports opt_core.
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m rfdiffusion3_opt.install",
        description="Apply, check or remove the kit's patches to the installed rfd3 package.",
    )
    ap.add_argument(
        "action",
        choices=sorted(FLAGS),
        help=(
            "apply installs the patches, rebind also updates a previous install, uninstall removes them, "
            "check-only tests whether they are installed, status shows the state of each file, and "
            "classify shows the overall state"
        ),
    )
    ap.add_argument(
        "--python",
        default=None,
        help="the Python executable of the environment to patch or check (default: the current one)",
    )
    a = ap.parse_args(argv)
    python = a.python or sys.executable
    # Check that rfd3 is importable first, to give a clear error instead of a traceback.
    probe = subprocess.run([python, "-c", "import rfd3"], env=_env(python), capture_output=True, text=True)
    if probe.returncode != 0:
        from ._autoload import TAG

        cause = ([ln for ln in probe.stderr.splitlines() if ln.strip()] or ["exit %d" % probe.returncode])[-1]
        from ._emit import emit

        emit(
            f"[{TAG}] install {a.action}: can't import rfd3 with {python} ({cause}). Install RFdiffusion3 "
            "there first (see STOCK.md)."
        )
        return EXIT_NO_RFD3
    r = run(a.action, python)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
