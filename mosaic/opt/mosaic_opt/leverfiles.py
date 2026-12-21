"""Copy the kit's mosaic_fast/__init__.py into the installed mosaic package as mosaic.fast.

Usage:
    python -m mosaic_opt.leverfiles [--dry-run]
"""

from __future__ import annotations

import filecmp
import os
import shutil
import sys
from typing import Optional

from .registry import KIT_FAST_DIR

PREFIX = "[mosaic-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_NOT_INSTALLED = 0, 1, 3


def source_dir(kit: Optional[str] = None) -> str:
    """Return the kit's mosaic_fast directory."""
    from . import stack

    return os.path.join(kit or stack.kit_home(), KIT_FAST_DIR)


def plan(kit: Optional[str] = None, mosaic_dir: Optional[str] = None) -> dict:
    """Compare each kit file with its installed copy and list extra installed files."""
    from . import stack

    src = source_dir(kit)
    md = stack.installed_mosaic_dir() if mosaic_dir is None else mosaic_dir
    target = os.path.join(md, "fast") if md else None
    names = ["__init__.py"]
    files = {}
    for fn in names:
        got = os.path.join(target, fn) if target else None
        if not got or not os.path.isfile(got):
            files[fn] = "absent"
        else:
            files[fn] = "same" if filecmp.cmp(os.path.join(src, fn), got, shallow=False) else "differs"
    extra = (
        sorted(f for f in os.listdir(target) if f.endswith(".py") and f not in os.listdir(src))
        if target and os.path.isdir(target)
        else []
    )
    return {"source": src, "mosaic_dir": md, "target": target, "files": files, "extra": extra}


def install(kit: Optional[str] = None, mosaic_dir: Optional[str] = None, dry_run: bool = False) -> dict:
    """Copy missing or changed kit files into `<mosaic_dir>/fast/`."""
    p = plan(kit, mosaic_dir)
    if not p["target"]:
        raise ValueError("mosaic is not installed in this Python environment. Follow 'Setup' in README.md first.")
    todo = [fn for fn, st in p["files"].items() if st != "same"]
    p["written"] = [] if dry_run else todo
    p["would_write"] = todo
    if todo and not dry_run:
        os.makedirs(p["target"], exist_ok=True)
        for fn in todo:
            shutil.copyfile(os.path.join(p["source"], fn), os.path.join(p["target"], fn))
    return p


def summary(p: dict, dry_run: bool = False) -> str:
    n, total = len(p["would_write"]), len(p["files"])
    same = total - n
    verb = "would be written" if dry_run else "written"
    head = (
        f"{PREFIX} {p['target']} is up to date, nothing {verb}"
        if n == 0
        else f"{PREFIX} {n} of {total} files {verb} to {p['target']} ({same} up to date)"
    )
    tail = f"; unused files there (left in place): {', '.join(p['extra'])}" if p["extra"] else ""
    return head + tail


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    dry_run = argv == ["--dry-run"]
    if argv and not dry_run:
        print(f"usage: python -m mosaic_opt.leverfiles [--dry-run]  (got {' '.join(argv)!r})", file=sys.stderr)
        return 2
    try:
        p = install(dry_run=dry_run)
    except ValueError as e:
        print(f"{PREFIX} REFUSED: {e}", file=sys.stderr)
        return EXIT_NOT_INSTALLED
    except OSError as e:
        print(
            f"{PREFIX} FAILED: could not write to the installed mosaic package ({type(e).__name__}: {e}). For a "
            "read-only image, run `bash run.sh install` when you build it.",
            file=sys.stderr,
        )
        return EXIT_FAIL
    print(summary(p, dry_run), flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
