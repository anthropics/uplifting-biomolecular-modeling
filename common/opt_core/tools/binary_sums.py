#!/usr/bin/env python
"""Check or update the SHA256SUMS entries for the compiled binaries in opt_core.

After adding or rebuilding a binary, run:

    python tools/binary_sums.py --write
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.join(os.path.dirname(HERE), "opt_core")
SUMS = "SHA256SUMS"
BINARY_SUFFIXES = (".so", ".cubin", ".xz", ".ptx", ".fatbin")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binaries(package: str = PACKAGE) -> List[str]:
    out = []
    for root, dirs, files in os.walk(package):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        out += [os.path.join(root, f) for f in sorted(files) if f.endswith(BINARY_SUFFIXES)]
    return out


def sums_files(package: str = PACKAGE) -> List[str]:
    out = []
    for root, dirs, files in os.walk(package):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        if SUMS in files:
            out.append(os.path.join(root, SUMS))
    return out


def read_sums(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            digest, rel = ln.split(None, 1)
            out[rel.strip()] = digest.lower()
    return out


def covering(path: str, package: str = PACKAGE):
    p = os.path.abspath(path)
    d = os.path.dirname(p)
    nearest = None
    while True:
        cand = os.path.join(d, SUMS)
        if os.path.isfile(cand):
            key = os.path.relpath(p, d).replace(os.sep, "/")
            if key in read_sums(cand):
                return cand, key
            nearest = nearest or cand
        if d == os.path.abspath(package) or os.path.dirname(d) == d:
            return (nearest, None) if nearest else None
        d = os.path.dirname(d)


def check(package: str = PACKAGE) -> List[str]:
    """Return an error message for each unlisted or mismatched binary."""
    problems = []
    for p in binaries(package):
        rel = os.path.relpath(p, package)
        cov = covering(p, package)
        if cov is None:
            problems.append(f"{rel}: no {SUMS} in or above its directory")
            continue
        sums_path, key = cov
        want = read_sums(sums_path).get(key) if key is not None else None
        if want is None:
            problems.append(f"{rel}: not listed in {os.path.relpath(sums_path, package)}")
        elif sha256_file(p) != want:
            problems.append(f"{rel}: sha256 differs from {os.path.relpath(sums_path, package)}")
    return problems


def write(package: str = PACKAGE) -> List[Tuple[str, int]]:
    """Update SHA256SUMS files to match the binaries under `package`.

    A binary listed in a parent directory's SHA256SUMS is updated there. Other directories with
    binaries get a fresh SHA256SUMS.
    """
    todo, refresh = set(), {}
    for p in binaries(package):
        cov = covering(p, package)
        if cov is not None and cov[1] is not None and os.path.dirname(cov[0]) != os.path.dirname(p):
            if read_sums(cov[0])[cov[1]] != sha256_file(p):
                refresh.setdefault(cov[0], {})[cov[1]] = sha256_file(p)
            continue
        todo.add(os.path.dirname(p))
    written = []
    for sums_path, moved in sorted(refresh.items()):
        lines = []
        with open(sums_path, encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.split(None, 1)
                key = parts[1].strip() if len(parts) == 2 else None
                lines.append(f"{moved[key]}  {key}\n" if key in moved else ln)
        with open(sums_path, "w", encoding="utf-8") as fh:
            fh.write("".join(lines))
        written.append((sums_path, len(moved)))
    for d in sorted(todo):
        names = sorted(f for f in os.listdir(d) if f.endswith(BINARY_SUFFIXES) and os.path.isfile(os.path.join(d, f)))
        text = "".join(f"{sha256_file(os.path.join(d, f))}  {f}\n" for f in names)
        with open(os.path.join(d, SUMS), "w", encoding="utf-8") as fh:
            fh.write(text)
        written.append((os.path.join(d, SUMS), len(names)))
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="Write or update the SHA256SUMS files, then check them.")
    ap.add_argument(
        "--package",
        default=PACKAGE,
        help="Path to the opt_core package directory. Default: the one next to this script.",
    )
    args = ap.parse_args(argv)
    package = os.path.abspath(args.package)
    if args.write:
        for path, n in write(package):
            print(f"wrote {os.path.relpath(path, package)} ({n} entries)")
    problems = check(package)
    for line in problems:
        print(line)
    n_bin, n_sums = len(binaries(package)), len(sums_files(package))
    print(f"{n_bin} binaries, {n_sums} {SUMS} files, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
