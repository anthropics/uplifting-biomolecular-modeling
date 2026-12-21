#!/usr/bin/env python3
"""Check that borzoi and baskerville are installed at their pinned commits.

    python -E stock/check_pins.py

Compares their .py files with the archives in stock/ and exits with status 3 if any check fails.
`-E` keeps PYTHONPATH and the current directory out of the check.
"""

import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
EXIT_NOT_PINNED = 3


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def dist_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def package_dir(package):
    """Return the directory of an importable top-level package, or None."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith("__init__.py"):
        return None
    return os.path.dirname(os.path.abspath(spec.origin))


def archive_py_files(archive, subdir):
    """Return {relative path: sha256} for .py files under `subdir` in a git archive."""
    out = {}
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf.getmembers():
            if not (m.isfile() and m.name.endswith(".py")):
                continue
            parts = m.name.split("/", 1)
            if len(parts) < 2 or not parts[1].startswith(subdir.rstrip("/") + "/"):
                continue
            out[parts[1][len(subdir.rstrip("/")) + 1 :]] = sha256_bytes(tf.extractfile(m).read())
    return out


def compare_package(package, archive, subdir):
    """Return (package dir or None, number of files compared, mismatched paths)."""
    pdir = package_dir(package)
    if pdir is None:
        return None, 0, []
    want = archive_py_files(archive, subdir)
    bad = []
    for rel, digest in sorted(want.items()):
        p = os.path.join(pdir, rel)
        if not os.path.isfile(p) or sha256_file(p) != digest:
            bad.append(rel)
    return pdir, len(want), bad


def stock_entry(environ, script):
    """Return the path of the upstream script, or None."""
    root = environ.get("BORZOI_DIR")
    if root:
        p = os.path.join(root, "src", "scripts", script)
        return p if os.path.isfile(p) else None
    return shutil.which(script, path=environ.get("PATH"))


def check(pins, root=HERE, environ=None):
    """Return (ok, report lines, failure lines, dependency version note or None)."""
    environ = os.environ if environ is None else environ
    lines, refusals = [], []
    for name in ("baskerville", "borzoi"):
        up = pins["upstream"][name]
        archive = os.path.join(root, os.path.basename(up["archive"]))
        version = dist_version(name)
        if version is None:
            refusals.append(
                f"{name} is not installed. Install {up['repo']} at commit {up['commit'][:7]} (a "
                f"copy is in {up['archive']})."
            )
            continue
        if not os.path.isfile(archive):
            refusals.append(f"{archive} is missing. It is needed to verify {name}.")
            continue
        pdir, n, bad = compare_package(name, archive, f"src/{name}")
        if pdir is None:
            refusals.append(f"{name} {version} is installed, but `{name}` cannot be imported by {sys.executable}")
        elif bad:
            refusals.append(
                f"{name} {version} at {pdir} does not match {up['repo']} @ {up['commit'][:7]}: {len(bad)} of {n} "
                f"files differ from {os.path.basename(archive)} ({', '.join(bad[:6])}{' …' if len(bad) > 6 else ''})"
            )
        else:
            lines.append(f"{name} {version}: OK ({n} files match {os.path.basename(archive)}) at {pdir}")
    for script, pin in sorted(pins["stock_scripts"].items()):
        entry = stock_entry(environ, script)
        if entry is None:
            where = (
                f"$BORZOI_DIR/src/scripts/{script} (BORZOI_DIR={environ.get('BORZOI_DIR')})"
                if environ.get("BORZOI_DIR")
                else f"{script} on PATH (BORZOI_DIR unset)"
            )
            refusals.append(f"could not find {where}. Set BORZOI_DIR to your borzoi repository.")
            continue
        digest = sha256_file(entry)
        if digest != pin["sha256"]:
            refusals.append(
                f"{entry} (sha256 {digest[:12]}…) differs from the pinned version of {script} (sha256 "
                f"{pin['sha256'][:12]}…, {pin['bytes']} bytes)"
            )
        else:
            lines.append(f"{entry}: OK (sha256 {digest[:12]}…)")
    found_py = ".".join(map(str, sys.version_info[:3]))
    off = [] if found_py == pins["python"] else [f"python {found_py} (tested {pins['python']})"]
    for name, want in pins["pins"].items():
        have = dist_version(name)
        if have != want:
            off.append(f"{name} {have or 'not installed'} (tested {want})")
    note = (
        ("NOTE: versions differ from those tested: " + ", ".join(off) + ". Continuing with the installed versions.")
        if off
        else None
    )
    if not off:
        lines.append(
            f"Python {found_py} and {len(pins['pins'])} packages (tensorflow {pins['pins'].get('tensorflow')}, …) "
            "match the tested versions"
        )
    return not refusals, lines, refusals, note


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("usage: python -E stock/check_pins.py", file=sys.stderr)
        return 2
    with open(os.path.join(HERE, "PINS.json")) as fh:
        pins = json.load(fh)
    ok, lines, refusals, note = check(pins)
    for line in lines:
        print(line)
    if note:
        print(note, file=sys.stderr)
    for r in refusals:
        print("ERROR: " + r, file=sys.stderr)
    return 0 if ok else EXIT_NOT_PINNED


if __name__ == "__main__":
    sys.exit(main())
