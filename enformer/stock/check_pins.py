#!/usr/bin/env python3
"""Check that the installed enformer-pytorch has the version and files listed in PINS.json.

Usage:
    python -I stock/check_pins.py [--quiet] [--stack NAME] [--freeze NAME]

--stack also checks installed versions against a package list in PINS.json, and --freeze prints that
list. Editable installs are rejected.

Uses only the standard library.
"""

import hashlib
import importlib.metadata as md
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PINS_PATH = os.path.join(HERE, "PINS.json")


def read_pins(path=PINS_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _local_archive_shas(pin):
    """Return {basename: sha256} for the pinned sdist and wheel in this script's directory."""
    out = {}
    for key in ("sdist", "wheel"):
        rel = pin.get(key)
        if rel:
            p = os.path.join(HERE, os.path.basename(rel))
            if os.path.isfile(p):
                out[os.path.basename(rel)] = sha256_file(p)
    return out


def _direct_url(dist):
    try:
        txt = dist.read_text("direct_url.json")
    except Exception:  # noqa: BLE001
        txt = None
    if not txt:
        return None
    try:
        return json.loads(txt)
    except ValueError:
        return None


def check(pins):
    """Check packages against their pins and return (error messages, per-package details)."""
    bad, detail = [], {}
    for name, pin in pins.items():
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            bad.append(f"{name} is not installed; install {pin['install']} (from {pin['sdist']} or {pin['wheel']})")
            detail[name] = {"installed": False, "pinned": False}
            continue
        version_ok = dist.version == pin["version"]
        du = _direct_url(dist)
        how = "PyPI"
        editable = False
        archive_sha = None
        if du:
            if (du.get("dir_info") or {}).get("editable"):
                editable = True
                how = f"editable checkout {du.get('url')}"
            elif du.get("archive_info"):
                archive_sha = (
                    (du["archive_info"].get("hashes") or {}).get("sha256")
                    or (du["archive_info"].get("hash") or "").replace("sha256=", "")
                    or None
                )
                local = _local_archive_shas(pin)
                known = [n for n, s in local.items() if s == archive_sha]
                how = f"archive {known[0]}" if known else f"archive {du.get('url')} (not one of the bundled archives)"
            elif du.get("vcs_info"):
                how = f"repository {du.get('url')} @ {du['vcs_info'].get('commit_id')}"
        # Check only that pinned files exist, not their contents.
        missing = [rel for rel in (pin.get("files") or {}) if not os.path.isfile(dist.locate_file(rel))]
        files_ok = not missing and bool(pin.get("files"))
        pinned = version_ok and files_ok and not editable
        detail[name] = {
            "installed": True,
            "version": dist.version,
            "source": how,
            "archive_sha256": archive_sha,
            "editable": editable,
            "files_checked": len(pin.get("files") or {}),
            "files_missing": missing,
            "pinned": pinned,
        }
        if not version_ok:
            bad.append(
                f"{name} {dist.version} is installed, but {pin['version']} is required; install {pin['install']} "
                f"(from {pin['sdist']} or {pin['wheel']})"
            )
        if editable:
            bad.append(
                f"{name} {dist.version} is installed as an {how}, which is not supported; install {pin['install']} or "
                "one of the archives in stock/"
            )
        if missing:
            bad.append(f"{name} {dist.version} is missing files that are in {pin['sdist']}: " + ", ".join(missing))
    return bad, detail


def stack_check(stacks, stack_id):
    """Return lines describing where installed versions differ from the named stack."""
    if stack_id not in stacks:
        return [
            (
                f"unknown stack '{stack_id}' (choose from: "
                f"{', '.join(k for k in stacks if isinstance(stacks[k], dict) and 'packages' in stacks[k])})"
            )
        ]
    want = stacks[stack_id]["packages"]
    installed = {}
    for d in md.distributions():
        n = (d.metadata["Name"] or "").strip()
        if n:
            installed.setdefault(_norm(n), d.version)
    diffs = []
    for name, ver in sorted(want.items(), key=lambda kv: kv[0].lower()):
        have = installed.get(_norm(name))
        if have is None:
            diffs.append(f"{name} is not installed; the tested '{stack_id}' environment has {ver}")
        elif have != ver:
            diffs.append(f"{name} {have} is installed; the tested '{stack_id}' environment has {ver}")
    return diffs


def _norm(name):
    return name.lower().replace("_", "-").replace(".", "-")


def freeze_lines(stacks, stack_id):
    return [f"{n}=={v}" for n, v in sorted(stacks[stack_id]["packages"].items(), key=lambda kv: kv[0].lower())]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    quiet = "--quiet" in argv
    stack_id = argv[argv.index("--stack") + 1] if "--stack" in argv else None
    freeze_id = argv[argv.index("--freeze") + 1] if "--freeze" in argv else None
    pins = read_pins()
    if freeze_id:
        if freeze_id not in pins["stacks"]:
            print(f"check_pins: unknown stack '{freeze_id}'", file=sys.stderr)
            return 2
        print("\n".join(freeze_lines(pins["stacks"], freeze_id)))
        return 0
    bad, detail = check(pins["upstream"])
    if not quiet:
        for name, d in detail.items():
            if d.get("pinned"):
                print(
                    f"{name} {d['version']} is installed correctly (from {d['source']}; all "
                    f"{d['files_checked']} files found)"
                )
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        return 3
    if stack_id:
        diffs = stack_check(pins["stacks"], stack_id)
        if diffs:
            for line in diffs:
                print(f"check_pins: --stack {stack_id}: {line}", file=sys.stderr)
            return 4
        if not quiet:
            print(
                f"installed versions match the tested '{stack_id}' environment "
                f"({len(pins['stacks'][stack_id]['packages'])} packages)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
