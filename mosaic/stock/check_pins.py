#!/usr/bin/env python3
"""Check that mosaic, joltz and boltz are installed at the commits pinned in PINS.json.

Usage:
    python -I stock/check_pins.py [--quiet]
"""

import importlib.metadata as md
import json
import os
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))


def check(pins):
    """Return (bad, detail): errors for missing or mismatched packages, and install info."""
    bad, detail = [], {}
    for name, pin in pins.items():
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            bad.append(f"{name}: not installed (expected {pin['repo']} @ {pin['commit']})")
            detail[name] = {
                "version": None,
                "commit": None,
                "archive_name": None,
                "pinned": False,
                "source": "not installed",
            }
            continue
        raw = dist.read_text("direct_url.json")
        info = json.loads(raw) if raw else {}
        commit = (info.get("vcs_info") or {}).get("commit_id")
        archive_name = (
            os.path.basename(urllib.parse.urlsplit(info.get("url") or "").path) if info.get("archive_info") else None
        )
        want_archive = os.path.basename(pin["archive"])
        pinned = bool(commit == pin["commit"] or archive_name == want_archive)
        how = (
            f"commit {commit}"
            if commit
            else (f"archive {archive_name}" if archive_name else "a non-git, non-archive source")
        )
        detail[name] = {
            "version": dist.version,
            "commit": commit,
            "archive_name": archive_name,
            "pinned": pinned,
            "source": how,
        }
        if not pinned:
            bad.append(
                f"{name} {dist.version}: installed from {how}, but expected {pin['repo']} @ "
                f"{pin['commit']} (or {pin['archive']})"
            )
    return bad, detail


def main():
    pins = json.load(open(os.path.join(HERE, "PINS.json")))["upstream"]
    quiet = "--quiet" in sys.argv[1:]
    bad, detail = check(pins)
    if not quiet:
        for name, d in detail.items():
            if d["pinned"]:
                print(f"{name} {d['version']}: OK ({d['source']})")
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
