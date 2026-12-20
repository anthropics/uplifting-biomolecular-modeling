"""Download the ProGen2 checkpoints into DIR and verify them against stock/PINS.json.

The download and unpacking follow stock/src/progen2/README.md. Files that fail the check are kept
for inspection.

Usage:
    python -m progen2_opt.weights DIR [--model M]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import shlex
import subprocess
import sys
import tarfile
import time
from typing import Callable, List, Optional, Sequence, Tuple

from . import modes, stack, stock_compat

PREFIX = "[progen2-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
ARCHIVE = "progen2-opt-download.tar.gz"
SUMS_NAME = "SHA256SUMS"  # Later checks rely on this checksum file, so write it only after verifying the checkpoint.
CHUNK = 1 << 24


class Refused(Exception):
    """Raised when a checkpoint cannot be fetched, verified or unpacked. Nothing is deleted."""


def sizes_for(variant: Optional[str]) -> List[str]:
    """Return the upstream checkpoint names to fetch, by default all seven."""
    return [modes.UPSTREAM_NAME[variant]] if variant else [modes.UPSTREAM_NAME[v] for v in modes.VARIANTS]


def new_file(path: str):
    if os.path.lexists(path):
        os.remove(path)
    return open(path, "xb")


@contextlib.contextmanager
def held(folder: str, linked: bool = False):
    """Yield a path to `folder` that stays valid across renames, provided /proc is available."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | (0 if linked else os.O_NOFOLLOW))
    try:
        yield f"/proc/self/fd/{fd}" if os.path.isdir(f"/proc/self/fd/{fd}") else folder
    finally:
        os.close(fd)


def download(url: str, dest: str, out=None) -> str:
    """Stream `url` to `dest` through a .part file and return its sha256."""
    import urllib.request

    out = out or sys.stdout
    part = dest + ".part"
    h = hashlib.sha256()
    n = 0
    t0 = time.time()
    mark = 0
    with urllib.request.urlopen(url) as r, new_file(part) as fh:
        while True:
            b = r.read(CHUNK)
            if not b:
                break
            fh.write(b)
            h.update(b)
            n += len(b)
            if n - mark >= (1 << 30):
                mark = n
                print(f"{PREFIX}   … {n / 1e9:.1f} GB in {time.time() - t0:.0f}s", file=out, flush=True)
    os.replace(part, dest)
    return h.hexdigest()


def unpack(archive: str, size_dir: str, names: Sequence[str]) -> List[str]:
    """Extract the named members of `archive` into `size_dir` and return their names."""
    written = []
    with tarfile.open(archive, "r:*") as tf:
        for m in tf:
            base = os.path.basename(m.name)
            if not m.isfile() or base not in names:
                continue
            dst = os.path.join(size_dir, base)
            src = tf.extractfile(m)
            with new_file(dst + ".part") as fh:
                while True:
                    b = src.read(CHUNK)
                    if not b:
                        break
                    fh.write(b)
            written.append(base)
    # Rename last, so interruptions leave only .part files.
    for dst in {os.path.join(size_dir, base) for base in written}:
        os.replace(dst + ".part", dst)
    return written


def pins_check(weights_dir: str, sizes: Sequence[str]) -> Tuple[int, str]:
    """Run check_pins.py on the weights in a clean interpreter."""
    script = os.path.join(stack.tree_home(), "stock", "check_pins.py")
    cmd = [
        stack.python(), "-I", script, "--skip", "interpreter", "--skip", "packages", "--skip", "stock-files",
        "--weights-dir", weights_dir, "--hash-weights",
    ]
    for s in sizes:
        cmd += ["--size", s]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=stack.PROCESS_TIMEOUT_S)
    return r.returncode, (r.stdout + r.stderr)


def write_sums(size_dir: str, files: dict) -> None:
    """Write the pinned SHA-256 hashes of `files` to `size_dir` in sha256sum format."""
    with new_file(os.path.join(size_dir, SUMS_NAME)) as fh:
        for name, pin in files.items():
            if pin.get("sha256"):
                fh.write(f"{pin['sha256']}  {name}\n".encode())


def fetch(
    weights_dir: str,
    sizes: Sequence[str],
    pins: Optional[dict] = None,
    out=None,
    transfer: Optional[Callable[[str, str], str]] = None,
    checker: Optional[Callable[[str, Sequence[str]], Tuple[int, str]]] = None,
) -> int:
    """Fetch missing checkpoints, then verify the files against their pinned SHA-256 hashes."""
    out = out or sys.stdout
    pins = pins or stack.pins()
    transfer = transfer or (lambda url, dest: download(url, dest, out))
    checker = checker or pins_check
    weights_dir = stack.absolute(weights_dir)
    os.makedirs(weights_dir, exist_ok=True)
    n_files = n_pinned = 0
    failed = []
    print(f"{PREFIX} weights directory: {weights_dir}, models: {', '.join(sizes)}", file=out, flush=True)
    for size in sizes:
        pin = pins["weights"][size]
        files = pin["files"]
        n_files += len(files)
        n_pinned += sum(1 for f in files.values() if f.get("sha256"))
        size_dir = os.path.join(weights_dir, size)
        present = [f for f in files if os.path.isfile(os.path.join(size_dir, f))]
        own = [f for f in stock_compat.WEIGHTS_FILES if f not in files and os.path.isfile(os.path.join(size_dir, f))]
        if own or len(present) == len(files):
            print(f"{PREFIX} {size}: {', '.join(present + own)} found, skipping download", file=out, flush=True)
            continue
        os.makedirs(size_dir, exist_ok=True)
        url = pin["url"]
        archive = os.path.join(size_dir, ARCHIVE)
        tar_pin = pin.get("tarball") or {}
        linked, holding = os.path.islink(size_dir), contextlib.ExitStack()
        try:
            here = holding.enter_context(held(size_dir, linked))
            fetched = os.path.join(here, ARCHIVE)
            leftovers = {ARCHIVE, *(name + ".part" for name in (ARCHIVE, os.path.basename(url), *files))}
            if linked and set(os.listdir(here)) - leftovers:
                raise Refused(
                    f"{size}: {size_dir} is a link to a folder that is not empty, so nothing was downloaded. Remove "
                    "the link, or point it at an empty folder"
                )
            gb = f" ({tar_pin['size_bytes'] / 1e9:.1f} GB)" if tar_pin.get("size_bytes") else ""
            print(f"{PREFIX} {size}: downloading {url}{gb} -> {size_dir}/", file=out, flush=True)
            t0 = time.time()
            try:
                got = transfer(url, fetched)
            except Refused:
                raise
            except Exception as e:  # noqa: BLE001
                raise Refused(
                    f"{size}: download of {url} failed: {type(e).__name__}: {e} (a partial "
                    f"{os.path.basename(archive)}.part may remain in {size_dir})"
                )
            if tar_pin.get("sha256") and got != tar_pin["sha256"]:
                raise Refused(
                    f"{size}: {archive} has sha256 {got}, but stock/PINS.json expects {tar_pin['sha256']}: run "
                    "install again to download a new copy. The archive was kept, but not unpacked"
                )
            # Skip existing files, which may be the user's own.
            absent = [f for f in files if not os.path.isfile(os.path.join(here, f))]
            written = unpack(fetched, here, absent)
            missing = [f for f in absent if f not in written]
            if missing:
                raise Refused(f"{size}: {archive} does not contain {', '.join(missing)}. The archive was kept")
            os.remove(fetched)
            print(
                f"{PREFIX} {size}: downloaded and unpacked in {time.time() - t0:.0f}s "
                f"({', '.join(written)}); archive removed",
                file=out,
                flush=True,
            )
        except Refused as e:
            failed.append(str(e))
            print(f"{PREFIX} FAILED {e}", file=out, flush=True)
        finally:
            holding.close()
    if failed:
        print(
            f"{PREFIX} ERROR: {len(failed)} of {len(sizes)} models could not be downloaded (see above). The weights "
            f"already in {weights_dir} are unchanged",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    rc, text = checker(weights_dir, sizes)
    for line in text.splitlines():
        print(f"{PREFIX} check_pins: {line}", file=out, flush=True)
    if rc != 0:
        print(
            f"{PREFIX} ERROR: the weights failed verification (exit code {rc}, see above). The "
            "files were left in place",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    for size in sizes:
        # Skip symlinked or read-only folders when writing SHA256SUMS.
        with contextlib.suppress(OSError), held(os.path.join(weights_dir, size)) as here:
            write_sums(here, pins["weights"][size]["files"])
    print(
        f"{PREFIX} WEIGHTS OK: {n_pinned}/{n_pinned} checksums match, {n_files} files in {weights_dir} ({len(sizes)} "
        f"model{'s' if len(sizes) != 1 else ''}). To use them: export PROGEN2_WEIGHTS={shlex.quote(weights_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m progen2_opt.weights", description=__doc__.splitlines()[0], allow_abbrev=False
    )
    p.add_argument("weights_dir", metavar="DIR", help="where to save the checkpoints, one folder per model")
    p.add_argument(
        "--model", default=None, help=f"the model to download ({'|'.join(modes.MODEL_NAMES)}); default: all seven"
    )
    a = p.parse_args(argv)
    variant = None
    if a.model is not None:
        try:
            variant = modes.variant_of_model(a.model)
        except ValueError as e:
            print(f"{PREFIX} usage: {e}", file=sys.stderr)
            return EXIT_USAGE
    return fetch(a.weights_dir, sizes_for(variant))


if __name__ == "__main__":
    sys.exit(main())
