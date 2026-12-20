#!/usr/bin/env python3
"""Check that upstream packages match the commits or archives pinned in PINS.json.

Uses only the standard library.

Usage:
    python -I stock/check_pins.py [--quiet] [--require-all]
"""

import importlib.metadata as md
import json
import os
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
OPTIONAL = ("protpardelle",)  # Optional for this check only, unless --require-all is given.


def check(pins, require_all=False):
    """Compare installed packages with their pins and return (errors, per-package details)."""
    bad, detail = [], {}
    for name, pin in pins.items():
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            detail[name] = {
                "version": None,
                "commit": None,
                "archive_name": None,
                "pinned": False,
                "source": "not installed",
                "optional": name in OPTIONAL,
            }
            if name in OPTIONAL and not require_all:
                continue
            bad.append(
                f"{name} is not installed. Install it from {pin['archive']}, or from "
                f"{pin['repo']} at commit {pin['commit']}."
            )
            continue
        raw = dist.read_text("direct_url.json")
        info = json.loads(raw) if raw else {}
        commit = (info.get("vcs_info") or {}).get("commit_id")
        archive_name = (
            os.path.basename(urllib.parse.urlparse(info.get("url") or "").path) if "archive_info" in info else None
        )
        want_archive = os.path.basename(pin["archive"])
        pinned = bool(commit == pin["commit"] or (archive_name and archive_name == want_archive))
        how = (
            f"commit {commit}"
            if commit
            else (
                f"archive {archive_name}"
                if archive_name
                else 'an unsupported source, such as PyPI or a local directory'
            )
        )
        detail[name] = {
            "version": dist.version,
            "commit": commit,
            "archive_name": archive_name,
            "pinned": pinned,
            "source": how,
            "optional": name in OPTIONAL,
        }
        if not pinned:
            bad.append(
                f"{name} {dist.version} was installed from {how}. Reinstall it from {pin['archive']}, or from "
                f"{pin['repo']} at commit {pin['commit']}."
            )
    return bad, detail


def main():
    pins = json.load(open(os.path.join(HERE, "PINS.json")))["upstream"]
    argv = sys.argv[1:]
    quiet = "--quiet" in argv
    bad, detail = check(pins, require_all="--require-all" in argv)
    if not quiet:
        for name, d in detail.items():
            if d["pinned"]:
                print(f"{name} {d['version']}: OK (installed from {d['source']})")
            elif d["optional"] and d["source"] == "not installed":
                print(f"{name}: not installed (every design needs it)")
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
