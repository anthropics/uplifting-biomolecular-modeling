#!/usr/bin/env python3
"""Check that the RFdiffusion checkout, torch and DGL match stock/PINS.json.

usage: python -I stock/check_pins.py [--quiet] [--no-stack] [--rfd-root DIR]

Every file in the pinned archive must be byte-identical in the checkout. Exits with status 3 on
any mismatch.
Uses only the standard library so that it runs without torch.
"""

import hashlib
import importlib.metadata as md
import io
import json
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
DIST = "rfdiffusion"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(chunk), b""):
            h.update(part)
    return h.hexdigest()


def editable_location(dist=DIST):
    """Return (directory, metadata) for an editable install of `dist`. Either may be None."""
    try:
        # Prefer the editable install over an egg-info in the working directory.
        d = next((d for d in md.distributions(name=dist) if d.read_text("direct_url.json")), None) or md.distribution(
            dist
        )
    except md.PackageNotFoundError:
        return None, None
    raw = d.read_text("direct_url.json")
    info = json.loads(raw) if raw else {}
    url = info.get("url") or ""
    root = url[len("file://") :] if url.startswith("file://") else None
    return root, {"version": d.version, "direct_url": info}


def find_root(arg=None):
    """Locate the RFdiffusion checkout. Return (root or None, how it was found)."""
    if arg:
        return os.path.abspath(arg), "--rfd-root"
    env = os.environ.get("RFD_ROOT")
    if env:
        return os.path.abspath(env), "RFD_ROOT"
    root, _ = editable_location()
    return (os.path.abspath(root) if root else None), "pip direct_url.json"


def archive_members(archive):
    """Return the SHA-256 of each file in the archive, keyed by path without the top directory."""
    out = {}
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
            fh = tf.extractfile(m)
            out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def git_head(root):
    try:
        r = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def check_checkout(pins, root):
    """Compare the checkout with the pinned archive. Return (bad, detail)."""
    up = pins["upstream"][DIST]
    archive = os.path.join(HERE, os.path.basename(up["archive"]))
    detail = {
        "root": root,
        "commit_pinned": up["commit"],
        "archive": os.path.basename(archive),
        "git_head": None,
        "files_checked": 0,
        "files_differ": [],
        "files_missing": [],
        "pinned": False,
    }
    bad = []
    if root is None or not os.path.isdir(root):
        bad.append(f"{DIST}: not found. Set RFD_ROOT to a checkout of {up['repo']} at commit {up['commit']}")
        return bad, detail
    if not os.path.isfile(archive):
        bad.append(f"{DIST}: can't check the version, because {archive} is missing")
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
    detail["pinned"] = not detail["files_differ"] and not detail["files_missing"]
    if detail["files_missing"]:
        bad.append(
            f"{DIST}: {len(detail['files_missing'])} file(s) missing from {root}: "
            + ", ".join(detail["files_missing"][:6])
        )
    if detail["files_differ"]:
        bad.append(
            f"{DIST}: {len(detail['files_differ'])} file(s) in {root} differ from the supported "
            f"commit {up['commit'][:8]}: " + ", ".join(detail["files_differ"][:6])
        )
    if bad and detail["git_head"] and detail["git_head"] != up["commit"]:
        bad.append(f"{root} is at commit {detail['git_head'][:8]}, but the supported commit is {up['commit'][:8]}")
    return bad, detail


def base_version(v):
    """Strip a local version tag such as +cu121."""
    return v.split("+", 1)[0] if isinstance(v, str) else v


def check_stack(pins):
    """Compare the installed torch and DGL versions with PINS.json. Return (bad, detail)."""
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
            bad.append(f"{name} {have} is installed, but the supported version is {ver}")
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
    quiet, stack = "--quiet" in argv, "--no-stack" not in argv
    root = None
    if "--rfd-root" in argv:
        root = argv[argv.index("--rfd-root") + 1]
    pins = json.load(open(os.path.join(HERE, "PINS.json"), encoding="utf-8"))
    found, how = find_root(root)
    bad, detail = check(pins, found, stack)
    if not quiet:
        c = detail["checkout"]
        if c["pinned"]:
            print(
                f"{DIST} {pins['upstream'][DIST]['version']}: OK (found at {c['root']} via {how}; all "
                f"{c['files_checked']} files match {c['archive']}; git HEAD {c['git_head'] or 'n/a'})"
            )
        for name, d in (detail.get("stack") or {}).items():
            if d["ok"]:
                print(f"{name} {d['installed']}: OK")
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
