"""Clone ProteinMPNN at the pinned commit and verify its weight checksums.

An existing checkout in DIR is kept and only checked. The clone keeps .git because ProteinMPNN
records the commit in its .fa output headers.

    python -m proteinmpnn_opt.weights DIR [--variant soluble|vanilla]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from . import stack, upstream
from .modes import VARIANTS

ENV_CLONE = "MPNN_DIR"


class WeightsError(Exception):
    """Raised when the ProteinMPNN checkout cannot be fetched."""


def check_pins_module():
    path = os.path.join(stack.stock_dir(), "check_pins.py")
    spec = importlib.util.spec_from_file_location("proteinmpnn_stock_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(cmd: List[str], what: str) -> None:
    r = subprocess.run(cmd, text=True, capture_output=True)
    words = ((r.stdout or "") + (r.stderr or "")).strip()
    if words:
        print(words, file=sys.stderr)
    if r.returncode != 0:
        raise WeightsError(
            f"{what} failed with exit code {r.returncode}: {' '.join(cmd)}" + (f" ({words[-600:]})" if words else "")
        )


def fetch_checkout(cp, pins: dict, dest: str) -> str:
    """Clone ProteinMPNN at the pinned commit unless `dest` has a checkout."""
    up = pins["upstream"]
    if os.path.isfile(os.path.join(dest, "protein_mpnn_run.py")):
        head = cp.git_head(dest)
        at = f"commit {head[:8]}" if head else "git can't read its commit"
        pin = "" if head == up["commit"] else f"; the tested commit is {up['commit'][:8]}"
        return f"using the existing ProteinMPNN clone in {dest} ({at}{pin}). {upstream.UNCHECKED}"
    if os.path.isdir(dest) and os.listdir(dest):
        raise WeightsError(
            f"{dest} is not empty and does not contain protein_mpnn_run.py. Use a new or empty folder, or your "
            "existing ProteinMPNN clone"
        )
    git = shutil.which("git")
    if not git:
        raise WeightsError(
            "git is not on PATH. Install git and try again, or copy a ProteinMPNN clone from another "
            f"machine ({up['install']})"
        )
    # Pin the commit in a temporary clone, since git won't run in `dest` if another user owns it.
    with tempfile.TemporaryDirectory(dir=stack.temp_root()) as copy:
        _run([git, "clone", "--quiet", "--bare", up["repo"], copy], "cloning ProteinMPNN")
        _run([git, "--git-dir", copy, "update-ref", "HEAD", up["commit"]], "finding the tested commit")
        _run([git, "clone", "--quiet", "--origin", "origin", copy, dest], "checking out the tested commit")
        # Pass --git-dir so this works even if the current directory is inside a broken repo.
        _run(
            [
                git, "--git-dir", copy, "config", "--file", os.path.join(dest, ".git", "config"),
                "remote.origin.url", up["repo"],
            ],
            "setting the clone's remote URL",
        )
    return f"cloned {up['repo']} into {dest} at {up['commit'][:8]}"


def check_checkout_weights(cp, pins: dict, dest: str) -> Tuple[List[str], List[str]]:
    """Check the pinned weight files and return (ok, errors)."""
    ok, bad = [], []
    for ent in pins["weights"].values():
        wbad, rec = cp.check_weights(pins, os.path.join(dest, ent["path"]))
        if wbad:
            bad.append(
                f"{ent['path']}: file not found in {dest}. Restore it, or use a new folder to "
                "download ProteinMPNN again"
            )
        elif rec["sha256"] != ent["sha256"]:
            bad.append(
                f"{ent['path']}: sha256 {rec['sha256'][:12]} does not match the expected {ent['sha256'][:12]}. "
                "The file was left in place. Restore the original, or use a new folder to download ProteinMPNN again"
            )
        else:
            ok.append(ent["path"])
    return ok, bad


def main(argv: Optional[List[str]] = None, pins: Optional[dict] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m proteinmpnn_opt.weights",
        description=(
            "Clone ProteinMPNN (code and weights) into a folder if it isn't there yet, and verify the checksums of "
            "the default vanilla and soluble weights. Existing files are never changed. Exits with code 1 if the "
            "download or the check fails."
        ),
    )
    p.add_argument("dir", help="a new or empty folder, or an existing ProteinMPNN clone. Set MPNN_DIR to it afterward")
    p.add_argument("--variant", default=None, choices=list(VARIANTS), help="has no effect, since the clone includes both")
    a = p.parse_args(argv)
    dest = str(Path(a.dir).absolute())  # Don't collapse `..`, which may come after a symlink.
    pins = pins if pins is not None else stack.pins()
    cp = check_pins_module()
    try:
        how = fetch_checkout(cp, pins, dest)
        ok, bad = check_checkout_weights(cp, pins, dest)
        tail = f". To use them, run: export {ENV_CLONE}={shlex.quote(dest)}"
    except WeightsError as e:
        print(f"WEIGHTS FAILED: {e}", file=sys.stderr)
        return 1
    print(f"weights: {how}", flush=True)
    if bad:
        for line in bad:
            print(f"WEIGHTS REFUSED: {line}", file=sys.stderr)
        return 1
    print(f"WEIGHTS OK: {len(ok)}/{len(ok)} files verified in {dest}{tail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
