#!/usr/bin/env python3
"""Check installed packages against the "upstream" and "image" sections of PINS.json.

usage: python -I stock/check_pins.py [--quiet]

Exits with status 3 if the original code fails its check, and only warns about the optional packages.
"""

import importlib.metadata as md
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def check(pins):
    """Check each fork against its pinned commit or archive, and return (errors, details)."""
    bad, detail = [], {}
    for name, pin in pins.items():
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            bad.append(
                f"{name}: not installed (want {pin['repo']} @ {pin['commit']}). If you installed it with 'pip install "
                "--user' or put it on PYTHONPATH, use a virtual environment instead"
            )
            detail[name] = {
                "version": None,
                "commit": None,
                "archive": None,
                "pinned": False,
                "source": "not installed",
            }
            continue
        raw = dist.read_text("direct_url.json")
        info = json.loads(raw) if raw else {}
        commit = (info.get("vcs_info") or {}).get("commit_id")
        url = info.get("url") or ""
        archive_name = (
            os.path.basename(url) if info.get("archive_info") is not None and url.startswith("file://") else None
        )
        want_archive = os.path.basename(pin["archive"])
        pinned = bool(commit == pin["commit"] or (archive_name and archive_name == want_archive))
        how = (
            f"commit {commit}"
            if commit
            else (f"archive {archive_name}" if archive_name else "a non-git, non-archive source")
        )
        detail[name] = {
            "version": dist.version,
            "commit": commit,
            "archive": archive_name,
            "pinned": pinned,
            "source": how,
        }
        if not pinned:
            bad.append(
                f"{name} {dist.version}: installed from {how}, expected {pin['repo']} @ "
                f"{pin['commit']} (or {pin['archive']})"
            )
    return bad, detail


def image_pins(image):
    """Check the package versions under "image" in PINS.json, and return (errors, details)."""
    bad, detail = [], {}
    image = image or {}
    for name, want in (image.get("python_packages") or {}).items():
        got = None
        for dist_name in (name, name.replace("_", "-")):
            try:
                got = md.version(dist_name)
                break
            except md.PackageNotFoundError:
                continue
        pinned = got == want
        detail[name] = {"expected": want, "got": got, "pinned": pinned}
        if not pinned:
            bad.append(f'{name}: expected {want}, got {got} (see "image" in stock/PINS.json)')
    return bad, detail


def main():
    allpins = json.load(open(os.path.join(HERE, "PINS.json")))
    quiet = "--quiet" in sys.argv[1:]
    bad, detail = check(allpins["upstream"])
    ibad, idetail = image_pins(allpins.get("image"))
    if not quiet:
        for name, d in detail.items():
            if d["pinned"]:
                print(f"{name} {d['version']}: matches the required version ({d['source']})")
        for name, d in idetail.items():
            if d["pinned"]:
                print(f"{name} {d['got']}: matches the required version (stock/PINS.json \"image\")")
    if ibad:
        print("check_pins: WARNING: optional packages are not as tested: " + "; ".join(ibad), file=sys.stderr)
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
