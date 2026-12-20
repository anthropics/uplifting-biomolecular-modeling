"""Run the Caliby design script with optimizations and write `opt_manifest.json`.

Usage:
    python -m caliby_opt.design_run --mode M --out_dir DIR -- <design script args>
"""

from __future__ import annotations

import atexit
import contextlib
import gc
import glob
import io
import os
import traceback
import sys
import types
from pathlib import Path
from typing import List, Optional

from .stack import core_gate

core_gate()  # Check the opt_core version before importing it.

from . import ActivationError, enable, manifest, stack  # noqa: E402
from . import activate as _activate  # noqa: E402
from . import report as _report  # noqa: E402
from .cli import EXIT_NOT_ACTIVE  # noqa: E402

WRITER_RELPATH = os.path.join("tests", "xcaliby_design.py")


def writer_path() -> str:
    return os.path.join(stack.kit_dir(stack.KIT_ADDON), WRITER_RELPATH)


def run_main(path: str, args: List[str]) -> int:
    """Run a script as `__main__` in this process and return its exit code."""
    sys.argv = [path] + list(args)
    # Avoid runpy, which drops the module before exit and can leave open files empty.
    script = sys.modules["__main__"] = types.ModuleType("__main__")
    script.__file__ = path
    try:
        exec(compile(Path(path).read_bytes(), path, "exec", dont_inherit=True), vars(script))
    except SystemExit as e:
        code = e.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        sys.stderr.write(str(code) + "\n")
        return 1
    except Exception:  # Return instead of raising so the exit checks in main() still run.
        traceback.print_exc()
        return 1
    return 0


def _open_for_writing() -> set:
    return {
        int(os.path.basename(fd))
        for fd in glob.glob("/proc/self/fd/*")
        if os.path.isfile(fd) and os.lstat(fd).st_mode & 0o200
    } - {0, 1, 2}


class _Closer(list):
    """Open files. When this is freed, it closes the compressed ones, which are complete only then."""

    def __del__(self):
        compressed = [file for file in self if type(file).__module__ in ("bz2", "gzip", "lzma")]
        # Flush before and after, since a compressed file may wrap another, or be wrapped by one.
        for files, finish in ((self, "flush"), (compressed, "close"), (self, "flush")):
            for file in files:
                with contextlib.suppress(Exception):
                    getattr(file, finish)()


def _flush_open_files():
    """Flush unclosed writable files, since buffered writes can be lost at exit."""
    with contextlib.suppress(OSError):
        if writing := _open_for_writing():
            # After the exit hooks, which may still write, Python frees the newest surviving module's contents first.
            last = sys._caliby_opt_last = sys.modules["_caliby_opt_last"] = type(sys)("_caliby_opt_last")
            last.files = _Closer()
            for file in gc.get_objects():
                # Testing against the abstract io.BufferedIOBase would be slow, and fail on unhashable classes.
                if issubclass(type(file), (io.TextIOWrapper, io.BufferedWriter.__base__)):
                    with contextlib.suppress(Exception):
                        if file.fileno() in writing:
                            last.files.append(file)
                            file.flush()


def run_writer(args: List[str]) -> int:
    atexit.register(_flush_open_files)
    return run_main(writer_path(), args)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m caliby_opt.design_run")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--clean_workers", type=int, default=None)
    ap.add_argument("--model_name", default=None, help='Caliby model name or path to a .ckpt file.')
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("writer_args", nargs=argparse.REMAINDER, help="Arguments to pass to the design script, after '--'.")
    a = ap.parse_args(argv)
    wargs = list(a.writer_args)
    if wargs and wargs[0] == "--":
        wargs = wargs[1:]
    try:
        rep = enable(a.mode, a.variant, clean_workers=a.clean_workers, ckpt=a.model_name)
    except ActivationError:
        manifest.write(
            a.out_dir,
            None,
            command="design",
            argv=sys.argv,
            exit_code=EXIT_NOT_ACTIVE,
            extra={"reason": "activation refused (see stderr)"},
        )
        return EXIT_NOT_ACTIVE
    _report.exit_owned()
    manifest.write(a.out_dir, rep, command="design", argv=sys.argv, settings={"writer_args": wargs})
    rc = run_writer(wargs)
    done = _activate.completion(rep)
    _report.repeat_warnings()
    # Fail if an optimization module was not loaded from its kit file.
    rc = _activate.modules_exit(rc, done, EXIT_NOT_ACTIVE)
    manifest.update(a.out_dir, exit_code=rc, **done)
    return rc


if __name__ == "__main__":
    sys.exit(main())
