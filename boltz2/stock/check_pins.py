#!/usr/bin/env python3
"""Check that the installed boltz matches the pinned version and source tree.

Usage:
    python -I stock/check_pins.py [--quiet] [--ckpt]

`--ckpt` also checks the boltz2_conf.ckpt hash.
"""

import glob
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def pins(path=None):
    return json.load(open(path or os.path.join(HERE, "PINS.json")))


def installed_tree_digest(root):
    """Return (n_py_files, sha256) over the sorted, concatenated boltz .py sources."""
    files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    h = hashlib.sha256()  # Use hashlib directly so that this script runs without opt_core installed.
    for f in files:
        h.update(open(f, "rb").read())
    return len(files), h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check(p, ckpt=False, environ=None):
    """Return (bad, detail): a list of problem messages and a dict of findings."""
    environ = os.environ if environ is None else environ
    bad, detail = [], {"version": None, "root": None, "n_py_files": None, "sha256_all_py_concat": None, "pinned": False}
    want_v = p["boltz_version"]
    tree = p["upstream"]["installed_tree"]
    try:
        detail["version"] = md.version("boltz")
    except md.PackageNotFoundError:
        bad.append(
            f"boltz: not installed (expected version {want_v}, install with: {p['upstream']['install']}). If you "
            "installed it with 'pip install --user' or put it on PYTHONPATH, use a virtual environment instead."
        )
        return bad, detail
    spec = importlib.util.find_spec("boltz")
    root = os.path.dirname(spec.origin) if spec and spec.origin else None
    detail["root"] = root
    if detail["version"] != want_v:
        bad.append(f"boltz: expected version {want_v}, got {detail['version']}")
    if root is None:
        bad.append("boltz: the package is installed but cannot be imported (boltz/__init__.py not found)")
        return bad, detail
    n, sha = installed_tree_digest(root)
    detail["n_py_files"], detail["sha256_all_py_concat"] = n, sha
    if not (n == tree["n_py_files"] and sha == tree["sha256_all_py_concat"]):
        bad.append(
            f"boltz installation at {root} differs from the unmodified {p['upstream']['tag']} release: expected "
            f"{tree['n_py_files']} .py files with checksum {tree['sha256_all_py_concat'][:16]}…, got {n} files with "
            f"checksum {sha[:16]}…. Reinstall that release to use this kit (this discards any edits), or, if the "
            "edits are your own, run 'boltz predict' directly."
        )
    detail["pinned"] = not bad
    if ckpt:
        cache = environ.get("BOLTZ_CACHE") or os.path.expanduser("~/.boltz")
        want = p["weights"]["files"]["boltz2_conf.ckpt"]["sha256"]
        f = os.path.join(cache, "boltz2_conf.ckpt")
        if not os.path.isfile(f):
            bad.append(f"checkpoint: {f} not found (BOLTZ_CACHE={environ.get('BOLTZ_CACHE')})")
        elif runpy.run_path(os.path.realpath(__file__ + "/../../../common/opt_core/opt_core/weights_folder.py"))[
            "can_change"
        ](f):
            bad.append(
                f"checkpoint {f}: its path contains a symbolic link that could point a run to a different file. "
                "Replace the link with a copy of the file."
            )
        else:
            got = file_sha256(f)
            detail["ckpt_sha256"] = got
            if got != want:
                bad.append(f"checkpoint {f}: checksum mismatch, expected {want[:16]}…, got {got[:16]}…")
        detail["pinned"] = not bad
    return bad, detail


def main():
    quiet = "--quiet" in sys.argv[1:]
    bad, detail = check(pins(), ckpt="--ckpt" in sys.argv[1:])
    if not quiet and detail["pinned"]:
        print(
            f"boltz {detail['version']}: installed version verified ({detail['n_py_files']} files, checksum "
            f"{detail['sha256_all_py_concat'][:16]}… at {detail['root']})"
            + (f"; boltz2_conf.ckpt sha256 {detail['ckpt_sha256'][:16]}…" if "ckpt_sha256" in detail else "")
        )
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
