"""Download the Complexa checkpoints with upstream's script and verify their checksums.

The script runs in a temporary directory whose `ckpts/` links to DIR, so upstream's checkout is
never written.

Usage:

    python -P -m complexa_opt.weights DIR
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, List, Optional

from . import TAG

PREFIX = f"[{TAG} install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
UPSTREAM_SCRIPT = os.path.join("env", "download_startup.sh")
UPSTREAM_FLAG = "--complexa"  # Downloads complexa.ckpt and complexa_ae.ckpt.
UPSTREAM_CKPT_DIR = "ckpts"


def upstream_script() -> str:
    """Return the path of `env/download_startup.sh` in upstream's pinned checkout."""
    from . import stack

    cp = stack.check_pins()
    _version, pkg_dir, direct_url = cp.installed_upstream()
    checkout = cp.checkout_dir(direct_url, pkg_dir)
    if not checkout:
        raise RuntimeError(
            f"can't find the download script. Set {cp.ENV_UPSTREAM} to the Proteina-Complexa source folder"
        )
    script = os.path.join(checkout, UPSTREAM_SCRIPT)
    if not os.path.isfile(script):
        raise RuntimeError(
            f"{script} not found. Set {cp.ENV_UPSTREAM} to the source folder of the supported "
            "Proteina-Complexa version (see STOCK.md)"
        )
    return script


def _safe_temp_dir(path: str) -> bool:
    """Return whether `path` has room for a file, and isn't group- or world-writable without the sticky bit."""
    try:
        with tempfile.TemporaryFile(dir=path) as file:
            file.write(bytes(1 << 17))
    except OSError:
        return False
    return bool((mode := os.stat(path).st_mode) & 0o1000 or not mode & 0o022)


def upstream_route(downloads_dir: str, script: Optional[str] = None) -> Callable[[], int]:
    """Return a callable that runs upstream's downloader with `ckpts/` linked to `downloads_dir`."""
    script = script or upstream_script()

    def route() -> int:
        # Use `downloads_dir` only as a last resort, since its disk may not support symlinks.
        parent = next(filter(_safe_temp_dir, (tempfile.gettempdir(), "/tmp", "/var/tmp", "/dev/shm")), downloads_dir)
        root = tempfile.mkdtemp(prefix="complexa_weights_", dir=parent)
        env_dir = os.path.join(root, os.path.dirname(UPSTREAM_SCRIPT))
        copy = os.path.join(root, UPSTREAM_SCRIPT)
        link = os.path.join(root, UPSTREAM_CKPT_DIR)
        try:
            os.makedirs(env_dir)
            shutil.copy2(script, copy)
            os.symlink(downloads_dir, link)
            return subprocess.run(["bash", copy, UPSTREAM_FLAG], cwd=root).returncode
        finally:
            if os.path.islink(link):
                os.unlink(link)
            if os.path.isfile(copy):
                os.remove(copy)
            for d in (env_dir, root):
                if os.path.isdir(d) and not os.listdir(d):
                    os.rmdir(d)

    return route


def fetch(
    downloads_dir: str,
    files: Optional[List[dict]] = None,
    route: Optional[Callable[[], int]] = None,
    gate: Optional[Callable[[str], dict]] = None,
    out=None,
) -> int:
    """Download missing checkpoints, then verify all files against their pinned checksums."""
    from . import inputs, stack

    out = out or sys.stdout
    if files is None:
        files = stack.pins()["weights"]["files"]
    for w in files:
        path = os.path.join(downloads_dir, w["file"])
        if why := stack.check_pins().ambiguous(path):
            print(f"{PREFIX} ERROR: can't use {path}: {why}", file=out, flush=True)
            return EXIT_FAIL
    downloads_dir = inputs.absolute(downloads_dir)
    os.makedirs(downloads_dir, exist_ok=True)
    if gate is None:
        gate = lambda d: stack.weights_gate({stack.ENV_WEIGHTS: d}, with_sha=True)  # noqa: E731
    absent = [w["file"] for w in files if not os.path.isfile(os.path.join(downloads_dir, w["file"]))]
    for w in files:
        state = f"downloading ({w['bytes'] / 1e9:.1f} GB)" if w["file"] in absent else "already exists"
        print(f"{PREFIX} {w['file']}: {state}", file=out, flush=True)
    if absent:
        try:
            if route is None:
                route = upstream_route(downloads_dir)
            rc = route()
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} ERROR: couldn't download {', '.join(absent)}: {type(e).__name__}: {e}", file=out, flush=True
            )
            return EXIT_FAIL
        print(f"{PREFIX} The download script exited with code {rc}. Verifying the files...", file=out, flush=True)
    verdict = gate(downloads_dir)
    print(verdict["line"], file=out, flush=True)
    if not verdict["pinned"]:
        print(
            f"{PREFIX} ERROR: {len(verdict['bad'])} file(s) in {downloads_dir} failed verification: "
            f"{'; '.join(verdict['bad'])}. Delete any bad files, then run this command again to download them.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {len(files)}/{len(files)} files verified. To use them, run: export "
        f"CKPT_PATH={shlex.quote(downloads_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -P -m complexa_opt.weights DIR   (or: bash run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    try:
        return fetch(argv[0])
    except OSError as e:
        print(f"{PREFIX} ERROR: {argv[0]} can't be used as the weights folder ({e})")
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
