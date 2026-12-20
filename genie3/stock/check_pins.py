#!/usr/bin/env python3
"""Check that the Genie 3 checkout matches the commit pinned in PINS.json.

Compares each file in the pinned archive with the checkout and reports installed package versions
that differ.

usage: python -I stock/check_pins.py [--quiet] [--no-stack] [--genie3-root DIR] [--json]

Uses only the standard library.
"""

import hashlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
DIST = "genie3"
ENV_ROOT = "GENIE3_ROOT"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(chunk), b""):
            h.update(part)
    return h.hexdigest()


def editable_location(dist=DIST):
    """Return pip's editable install directory and metadata, with None for what is missing."""
    try:
        d = md.distribution(dist)
    except md.PackageNotFoundError:
        return None, None
    raw = d.read_text("direct_url.json")
    info = json.loads(raw) if raw else {}
    url = info.get("url") or ""
    root = url[len("file://") :] if url.startswith("file://") else None
    return root, {"version": d.version, "direct_url": info}


def find_root(arg=None):
    """Return the checkout directory (or None) and how it was found."""
    if arg:
        return os.path.abspath(arg), "--genie3-root"
    env = os.environ.get(ENV_ROOT)
    if env:
        # Use realpath when the path contains '..', since abspath misreads '..' after a symlink.
        return (os.path.realpath if ".." in env.split(os.sep) else os.path.abspath)(env), ENV_ROOT
    root, _ = editable_location()
    return (os.path.abspath(root) if root else None), "pip direct_url.json"


def archive_members(archive):
    """Return {relative path: sha256} for each file in the archive."""
    out = {}
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
            fh = tf.extractfile(m)
            out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _git(root, *args):
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def git_head(root):
    return _git(root, "rev-parse", "HEAD")


def git_modified(root):
    out = _git(root, "status", "--porcelain", "--untracked-files=no")
    if out is None:
        return None
    return [line[3:] for line in out.splitlines() if line.strip()]


def check_checkout(pins, root):
    """Compare the checkout with the pinned archive and git state.

    Returns (error messages, detail).
    """
    up = pins["upstream"][DIST]
    archive = os.path.join(HERE, os.path.basename(up["archive"]))
    detail = {
        "root": root,
        "commit_pinned": up["commit"],
        "archive": os.path.basename(archive),
        "git_head": None,
        "git_modified": None,
        "files_checked": 0,
        "files_differ": [],
        "files_missing": [],
        "pinned": False,
    }
    bad = []
    if root is None or not os.path.isdir(root):
        bad.append(
            f"{DIST}: source directory not found. Clone {up['repo']} at commit {up['commit']}, run 'pip install -e .' "
            f"in it, and set {ENV_ROOT} to its path."
        )
        return bad, detail
    if not os.path.isfile(archive):
        bad.append(f"{DIST}: can't check the source files, because {archive} is missing")
        return bad, detail
    members = archive_members(archive)
    for rel, sha in sorted(members.items()):
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            detail["files_missing"].append(rel)
        elif sha256_file(p) != sha:
            detail["files_differ"].append(rel)
        detail["files_checked"] += 1
    detail["git_head"] = git_head(root)
    detail["git_modified"] = git_modified(root)
    detail["pinned"] = not detail["files_differ"] and not detail["files_missing"]
    if detail["files_missing"]:
        bad.append(
            f"{DIST}: {len(detail['files_missing'])} file(s) missing from {root}: "
            + ", ".join(detail["files_missing"][:6])
        )
    if detail["files_differ"]:
        bad.append(
            f"{DIST}: {len(detail['files_differ'])} file(s) in {root} differ from the tested "
            f"commit {up['commit'][:8]}: " + ", ".join(detail["files_differ"][:6])
        )
    if detail["git_head"] and detail["git_head"] != up["commit"]:
        bad.append(f"{DIST}: {root} is at commit {detail['git_head'][:8]}, not the tested commit {up['commit'][:8]}")
    if detail["git_modified"]:
        bad.append(
            f"{DIST}: git reports {len(detail['git_modified'])} tracked file(s) modified at {root}: "
            + ", ".join(detail["git_modified"][:6])
        )
    return bad, detail


def base_version(v):
    """Strip the local version tag, such as "+cu126"."""
    return v.split("+", 1)[0] if isinstance(v, str) else v


def check_stack(pins):
    """Compare installed package versions with `stack_check` in PINS.json.

    Returns (mismatch messages, detail).
    """
    want = {k: v for k, v in (pins.get("pinned_stack") or {}).get("stack_check", {}).items() if k != "note"}
    bad, detail = [], {}
    for name, ver in want.items():
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            have = None
        ok = base_version(have) == base_version(ver)
        detail[name] = {"installed": have, "pinned": ver, "ok": ok}
        if not ok:
            bad.append(f"stack: {name} is {have or 'not installed'} (tested version: {ver})")
    return bad, detail


def check(pins, root=None, stack=True):
    bad, detail = check_checkout(pins, root)
    detail = {"checkout": detail}
    if stack:
        b2, d2 = check_stack(pins)
        bad += b2
        detail["stack"] = d2
    return bad, detail


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    quiet, stack, as_json = "--quiet" in argv, "--no-stack" not in argv, "--json" in argv
    root = None
    if "--genie3-root" in argv:
        root = argv[argv.index("--genie3-root") + 1]
    pins = json.load(open(os.path.join(HERE, "PINS.json"), encoding="utf-8"))
    found, how = find_root(root)
    bad, detail = check(pins, found, stack)
    if as_json:
        print(json.dumps({"bad": bad, "detail": detail, "found_via": how}, indent=1))
    elif not quiet:
        c = detail["checkout"]
        if c["pinned"]:
            print(
                f"{DIST} {pins['upstream'][DIST]['version']}: OK ({c['files_checked']} files in {c['root']} "
                "match the tested commit)"
            )
        for name, d in (detail.get("stack") or {}).items():
            if d["ok"]:
                print(f"{name} {d['installed']}: pinned")
    stack_bad = [b for b in bad if b.startswith("stack: ")]  # Version mismatches are reported but not fatal.
    for b in stack_bad:
        print(f"check_pins: NOTE {b}", file=sys.stderr)
    checkout_bad = [b for b in bad if not b.startswith("stack: ")]  # A checkout that differs from the pin is an error.
    if checkout_bad:
        for b in checkout_bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
