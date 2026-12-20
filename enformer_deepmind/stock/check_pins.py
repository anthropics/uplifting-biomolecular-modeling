#!/usr/bin/env python3
"""Check packages (--stack) and Enformer weights (--weights) against stock/PINS.json.

Usage: python -I stock/check_pins.py [--quiet] [--stack] [--weights DIR]
"""

import hashlib
import importlib.metadata as md
import json
import os
import stat
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = json.load(open(os.path.join(HERE, "PINS.json"), encoding="utf-8"))
TAG = "[enformer-deepmind-opt]"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_steady(path):
    """Raise OSError if absolute `path` resolves via a /proc symlink, whose target may change."""
    while path != (head := os.path.dirname(path)):
        if stat.S_ISLNK(os.lstat(path).st_mode):
            folder = Path(head).resolve(strict=True)
            if folder.parts[1:2] == ("proc",):
                raise OSError(f"{path} is an unsupported kind of link")
            require_steady(os.path.join(folder, os.readlink(path)))
        path = head


def main(argv):
    quiet = "--quiet" in argv
    rc = 0
    if "--weights" in argv:
        given = argv[argv.index("--weights") + 1]
        d = os.path.abspath(given)
        if os.path.exists(given) and not (os.path.exists(d) and os.path.samefile(given, d)):
            print(f"{TAG} Weights check failed: {given} is ambiguous. Use a path without '..'.", file=sys.stderr)
            return 3
        w = PINS["weights"]["tfhub:deepmind/enformer/1"]
        entry = os.path.join(d, w["tfhub_cache_key"])  # Model folder inside a TFHUB_CACHE_DIR.
        folders = [entry] if os.path.lexists(entry) else []
        if not folders or any(
            os.path.lexists(os.path.join(d, name)) for name in ("saved_model.pb", "saved_model.pbtxt")
        ):
            folders.append(d)
        for p, meta in [(os.path.join(folder, rel), meta) for folder in folders for rel, meta in w["files"].items()]:
            if not os.path.isfile(p):
                print(f"{TAG} Weights check failed: {p} is missing.", file=sys.stderr)
                rc = 3
                continue
            try:
                require_steady(p)
                if os.path.islink(p) and os.path.lexists(p + "txt"):
                    raise OSError(f"it is a link, and {p}txt also exists")
            except OSError as e:
                print(
                    f"{TAG} Weights check failed: {p} cannot be checked ({e}). Use a copy without links.",
                    file=sys.stderr,
                )
                rc = 3
                continue
            digest = sha256_file(p)
            if digest != meta["sha256"]:
                print(
                    f"{TAG} Weights check failed: {p} has SHA-256 {digest}, expected {meta['sha256']}.", file=sys.stderr
                )
                rc = 3
            elif not quiet:
                print(f"{TAG} Weights OK: {p} ({meta['size_bytes']} bytes)")
        if rc:
            return rc
    if "--stack" in argv:
        diffs = []
        for dist, want in PINS.get("pins", {}).items():
            try:
                have = md.version(dist)
            except md.PackageNotFoundError:
                have = None
            if have != want:
                diffs.append(f"{dist}: installed {have}, tested with {want}")
        for d in diffs:
            print(f"{TAG} Different version of {d}", file=sys.stderr)
        if diffs:
            return 4
        if not quiet:
            print(f"{TAG} Package versions OK: " + ", ".join(f"{k}=={v}" for k, v in PINS.get("pins", {}).items()))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
