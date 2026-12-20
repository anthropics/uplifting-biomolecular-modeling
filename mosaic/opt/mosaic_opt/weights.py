"""Fetch the Boltz-2 checkpoint and CCD molecules into DIR and check the checkpoint's sha256.

Set MOSAIC_CACHE_DIR to DIR for later runs.

Usage:
    python -m mosaic_opt.weights DIR
"""

from __future__ import annotations

import hashlib
import importlib
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Callable, Optional

PREFIX = "[mosaic-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
FETCH_TOOL = "fetch_public_inputs"
PINNED_FILE = "boltz2_conf.ckpt"
CCD_ARCHIVE = "mols.tar"  # CCD molecules archive, unpacked to mols/.


def sha256_file(path: str, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def ccd_pin(pin: dict) -> Optional[str]:
    """Return the pinned sha256 of the CCD archive, or None if no valid hash is pinned."""
    want = (pin.get("ccd") or {}).get("sha256")
    return want if isinstance(want, str) and re.fullmatch(r"[0-9a-f]{64}", want) else None


def fetch_tool():
    """Import the kit's fetch tool after putting tools/ on sys.path."""
    from . import recipe

    recipe.module()
    return importlib.import_module(FETCH_TOOL)


def _through_proc(path: Path) -> bool:
    """Return whether resolving `path` follows any symlink in /proc."""
    return any(
        p.parent.resolve(strict=True).parts[1:2] == ("proc",)
        or _through_proc(p.parent.resolve(strict=True) / os.readlink(p))
        for p in (path, *path.parents)
        if p.is_symlink()
    )


def fetch(weights_dir: str, pin: dict, ensure: Callable[[str], dict], log: Callable[[str], None] = print) -> dict:
    """Fetch the weights into `weights_dir` if missing and compare their sha256 with `pin`."""
    from . import stack

    want = pin[PINNED_FILE]["sha256"]
    path = os.path.join(weights_dir, stack.WEIGHTS_RELPATH)
    present = os.path.isfile(path)
    log(
        f"{PREFIX} {stack.WEIGHTS_RELPATH}: "
        + (
            "already downloaded, verifying"
            if present
            else f"downloading the checkpoint and CCD molecules (about 5 GB) to {os.path.dirname(path)}"
        )
    )
    rec = ensure(Path(weights_dir))
    got = rec.get("boltz2_conf_ckpt_sha256")
    ccd_want = ccd_pin(pin)
    archive = os.path.join(os.path.dirname(path), CCD_ARCHIVE)
    ccd_got = sha256_file(archive) if ccd_want and os.path.isfile(archive) else None
    if ccd_want:
        log(
            f"{PREFIX} boltz/{CCD_ARCHIVE}: "
            + (f"sha256 {ccd_got}" if ccd_got else "not found, so the CCD molecules cannot be verified")
        )
    return {
        "path": path,
        "present_before": present,
        "fetched_now": bool(rec.get("fetched_now")),
        "sha256": got,
        "want": want,
        "match": got == want,
        "n_mols": int(rec.get("n_mols") or 0),
        "mols_dir": os.path.join(os.path.dirname(path), "mols"),
        "ccd_archive": archive,
        "ccd_sha256": ccd_got,
        "ccd_want": ccd_want,
        "ccd_match": ccd_want is None or ccd_got == ccd_want,
    }


def main(argv=None, ensure: Optional[Callable] = None, pin: Optional[dict] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1 or not argv[0] or argv[0].startswith("-"):
        print(
            "usage: python -m mosaic_opt.weights DIR\n"
            f"Downloads {PINNED_FILE} and the CCD molecules to DIR/boltz/. Set MOSAIC_CACHE_DIR=DIR to use them.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    from . import stack

    weights_dir = str(Path(argv[0]).absolute())
    os.makedirs(weights_dir, exist_ok=True)
    os.environ[stack.LIBRARY_CACHE_ENV] = weights_dir
    pin = stack.pins()["weights"] if pin is None else pin
    if ensure is None:
        ensure = fetch_tool().ensure_weights
    try:
        if _through_proc(checkpoint := Path(weights_dir, stack.WEIGHTS_RELPATH)):
            print(
                f"{PREFIX} REFUSED: {checkpoint} uses a link through /proc, which is not supported. Use a direct path.",
                file=sys.stderr,
            )
            return EXIT_FAIL
        if (mols := checkpoint.parent / "mols").exists():
            print(
                f"{PREFIX} NOT CHECKED: {mols} already exists. "
                "If you don't trust its source, install into an empty folder.",
                flush=True,
            )
        res = fetch(weights_dir, pin, ensure)
    except Exception as e:
        print(
            f"{PREFIX} FAILED: could not download or verify the weights ({type(e).__name__}: {e}). The files already "
            f"in {weights_dir} were kept. If one is damaged, install into an empty folder.",
            file=sys.stderr,
        )
        return EXIT_FAIL
    if not res["match"]:
        print(
            f"{PREFIX} REFUSED: {res['path']} has sha256 {res['sha256']}, but expected {res['want']}. "
            "Remove the file and run this step again to download it.",
            file=sys.stderr,
        )
        return EXIT_FAIL
    if not res["ccd_match"]:
        if res["ccd_sha256"] is None and res["n_mols"] == 0:
            print(
                f"{PREFIX} REFUSED: {res['ccd_archive']} is missing and {res['mols_dir']} has no CCD molecules. "
                f"Remove {res['mols_dir']} and run this step again to download them.",
                file=sys.stderr,
            )
            return EXIT_FAIL
        if res["ccd_sha256"] is not None:
            print(
                f"{PREFIX} REFUSED: {res['ccd_archive']} has sha256 {res['ccd_sha256']}, but expected "
                f"{res['ccd_want']}. Remove it and {res['mols_dir']}, then run this step again to download them.",
                file=sys.stderr,
            )
            return EXIT_FAIL
    fetched = ', fetched now' if res['fetched_now'] else ''
    if res["ccd_want"] and res["ccd_sha256"] is None:  # Molecules unpacked by an earlier install.
        print(
            f"{PREFIX} WEIGHTS OK: 1/1 file verified ({stack.WEIGHTS_RELPATH}{fetched}); CCD molecules: "
            f"{res['n_mols']} files under {res['mols_dir']} (not verified, because boltz/{CCD_ARCHIVE} is missing; to "
            f"verify them, remove {res['mols_dir']} and run this step again); "
            f"MOSAIC_CACHE_DIR={shlex.quote(weights_dir)}",
            flush=True,
        )
        return EXIT_OK
    if res["ccd_want"]:
        print(
            f"{PREFIX} WEIGHTS OK: 2/2 files verified ({stack.WEIGHTS_RELPATH}, boltz/{CCD_ARCHIVE}{fetched}); CCD "
            f"molecules: {res['n_mols']} files under {res['mols_dir']} (only their archive is checked); "
            f"MOSAIC_CACHE_DIR={shlex.quote(weights_dir)}",
            flush=True,
        )
    else:
        print(
            f"{PREFIX} WEIGHTS OK: 1/1 file verified ({stack.WEIGHTS_RELPATH}{fetched}); CCD molecules: "
            f"{res['n_mols']} files under {res['mols_dir']} (not verified); "
            f"MOSAIC_CACHE_DIR={shlex.quote(weights_dir)}",
            flush=True,
        )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
