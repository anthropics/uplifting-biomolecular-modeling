#!/usr/bin/env python3
"""Check the environment against the upstream pins in stock/PINS.json.

Upstream source files, and optionally the weights, must match their pinned hashes. Interpreter and
package versions that differ from the pins are reported but not treated as errors. This script uses
only the standard library and must never import torch.

usage: python -I stock/check_pins.py [--weights-dir DIR] [options]
"""

import argparse
import contextlib
import hashlib
import importlib.metadata as md
import os
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGES = ("torch", "transformers", "tokenizers")
# Files that may be loaded instead of pytorch_model.bin, as in stock_compat.WEIGHTS_FILES.
OTHER_WEIGHTS_FILES = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin.index.json")
CHECKS = ("interpreter", "packages", "stock-files", "weights")


def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pins(path=None):
    import json

    with open(path or os.path.join(HERE, "PINS.json")) as f:
        return json.load(f)


def check_interpreter(pins):
    """Compare the interpreter's major.minor version with the pin."""
    want = pins["pins"]["python"]
    got = ".".join(map(str, sys.version_info[:2]))
    full = ".".join(map(str, sys.version_info[:3]))
    ok = got == want
    noted = (
        [] if ok else [f"python {full} is installed instead of {want}.x (tested with {pins['pinned_stack']['python']})"]
    )
    return [], noted, {"version": full, "pinned": ok, "want": want, "pinned_stack": pins["pinned_stack"]["python"]}


def check_packages(pins):
    """Check installed package versions and pinned transformers files."""
    bad, noted, detail = [], [], {}
    for name in PACKAGES:
        want = pins["pins"][name]
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            bad.append(f"{name}: not installed (expected version {want})")
            detail[name] = {"version": None, "pinned": False, "want": want}
            continue
        ok = dist.version == want
        detail[name] = {"version": dist.version, "pinned": ok, "want": want}
        if not ok:
            noted.append(f"{name} {dist.version} is installed instead of {want}")
        if name == "transformers" and ok:
            members = {}
            for rel, want_sha in pins["transformers_wheel"]["members_sha256"].items():
                p = str(dist.locate_file(rel))
                got = sha256_file(p) if os.path.exists(p) else None
                members[rel] = got
                if got != want_sha:
                    noted.append(f"{rel} is modified or missing: sha256 is {got}, expected {want_sha} ({p})")
                    detail[name]["pinned"] = False
            detail[name]["members_sha256"] = members
    return bad, noted, detail


def stock_dir_default():
    return os.environ.get("PROGEN2_STOCK_DIR") or os.path.join(HERE, "src", "progen2")


def check_stock_files(pins, stock_dir):
    """Check that upstream files exist in `stock_dir` and match their pinned hashes."""
    bad, detail = [], {"dir": stock_dir, "files": {}, "sha256": {}}
    if not os.path.isdir(stock_dir):
        return [f"original ProGen2 code not found: {stock_dir}"], detail
    for rel in pins["files"]:
        if not rel.startswith("progen2/"):
            continue
        sub = rel[len("progen2/") :]
        p = os.path.join(stock_dir, sub)
        present = os.path.exists(p)
        detail["files"][sub] = present
        if not present:
            bad.append(f"original file is missing: {p}")
    for rel, want in pins["stock_files"]["files"].items():
        sub = rel[len("progen2/") :]
        p = os.path.join(stock_dir, sub)
        if not os.path.exists(p):
            if detail["files"].get(sub, True):
                bad.append(f"original file is missing: {p}")
            detail["files"][sub] = False
            continue
        got = sha256_file(p)
        detail["sha256"][sub] = got
        if got != want:
            bad.append(f"original file was modified: {sub} has sha256 {got[:8]}, expected {want[:8]} ({p})")
    detail["pinned"] = not bad
    return bad, detail


def size_dir(weights_dir, size):
    """Return the checkpoint directory for `size`, or None if it is absent."""
    for name in (size, size[len("progen2-") :].lower()):
        p = os.path.join(weights_dir, name)
        if os.path.isdir(p):
            return p
    return None


def depends_on_process(path):
    """Return whether this path may resolve to a different file in another process."""
    parent, info = os.path.dirname(path), os.lstat(path)
    if parent not in ("", path) and depends_on_process(parent):
        return True
    return stat.S_ISLNK(info.st_mode) and (
        os.path.ismount("/proc")
        and info.st_dev == os.stat("/proc").st_dev
        or depends_on_process(os.path.join(parent, os.readlink(path)))
    )


def listed_sha(sums_path, filename):
    if not os.path.exists(sums_path):
        return None
    with open(sums_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*").lstrip("./") == filename:
                return parts[0]
    return None


def check_weights(pins, weights_dir, sizes=None, hash_bytes=False):
    """Check weights against the pins, reusing hashes from SHA256SUMS unless `hash_bytes` is set."""
    bad, detail = [], {"dir": weights_dir, "sizes": {}}
    if not os.path.isdir(weights_dir):
        return [f"weights directory not found: {weights_dir}"], detail
    for size in sizes or pins["sizes"]["names"]:
        pin = pins["weights"].get(size)
        if pin is None:
            bad.append(f"unknown model {size!r}; choose from {pins['sizes']['names']}")
            continue
        d = size_dir(weights_dir, size)
        rec = {"dir": d, "files": {}}
        detail["sizes"][size] = rec
        if d is None:
            bad.append(f"{size}: no checkpoint found in {weights_dir}")
            continue
        for name in OTHER_WEIGHTS_FILES:
            with contextlib.suppress(FileNotFoundError):
                os.lstat(os.path.join(d, name))
                bad.append(
                    f"{size}: {os.path.join(d, name)} is not part of the original checkpoint and "
                    "may be loaded in its place"
                )
        for fname, fpin in pin["files"].items():
            want = fpin.get("sha256")
            if not want:
                continue
            p = os.path.join(d, fname)
            if not os.path.exists(p):
                bad.append(f"{size}: {p} is missing")
                rec["files"][fname] = None
                continue
            if depends_on_process(p):
                bad.append(
                    f"{size}: {p} cannot be checked because its path goes through /proc; copy the "
                    "file to an ordinary folder"
                )
                continue
            got = None if hash_bytes else listed_sha(os.path.join(d, "SHA256SUMS"), fname)
            how = "SHA256SUMS line"
            if got is None:
                got, how = sha256_file(p), "bytes"
            rec["files"][fname] = {"sha256": got, "from": how}
            if got != want:
                bad.append(f"{size}: {fname} sha256 is {got} (from its {how}), expected {want}")
    detail["pinned"] = not bad
    return bad, detail


def check_all(pins, stock_dir=None, weights_dir=None, sizes=None, hash_weights=False, skip=()):
    """Run the selected checks and return (errors, details)."""
    bad, detail = [], {"noted": []}
    if "interpreter" not in skip:
        b, n, detail["interpreter"] = check_interpreter(pins)
        bad += b
        detail["noted"] += n
    if "packages" not in skip:
        b, n, detail["packages"] = check_packages(pins)
        bad += b
        detail["noted"] += n
    if "stock-files" not in skip:
        b, detail["stock_files"] = check_stock_files(pins, stock_dir or stock_dir_default())
        bad += b
    if weights_dir is not None and "weights" not in skip:
        b, detail["weights"] = check_weights(pins, weights_dir, sizes, hash_weights)
        bad += b
    return bad, detail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--stock-dir",
        default=None,
        help="directory of the original ProGen2 code (default: $PROGEN2_STOCK_DIR, else stock/src/progen2)",
    )
    ap.add_argument(
        "--weights-dir", default=None, help="also check the checkpoints in this directory, one folder per model"
    )
    ap.add_argument("--size", action="append", default=None, help="check only this model's weights (repeatable)")
    ap.add_argument("--hash-weights", action="store_true", help="hash the weights even if a SHA256SUMS file lists them")
    ap.add_argument("--skip", action="append", choices=CHECKS, default=[], help="skip a check (repeatable)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    pins = load_pins()
    stock_dir = args.stock_dir or stock_dir_default()
    if "stock-files" not in args.skip and not os.path.isdir(stock_dir):
        print(f"check_pins: original ProGen2 code not found: {stock_dir}", file=sys.stderr)
        return 2
    if args.weights_dir is not None and "weights" not in args.skip and not os.path.isdir(args.weights_dir):
        print(f"check_pins: weights directory not found: {args.weights_dir}", file=sys.stderr)
        return 2
    bad, detail = check_all(pins, stock_dir, args.weights_dir, args.size, args.hash_weights, args.skip)
    if not args.quiet:
        d = detail.get("interpreter")
        if d and d["pinned"]:
            print(f"python {d['version']}: pinned ({d['want']}.x)")
        for name, p in (detail.get("packages") or {}).items():
            if p["pinned"]:
                extra = f" ({len(p['members_sha256'])} files verified)" if p.get("members_sha256") else ""
                print(f"{name} {p['version']}: pinned{extra}")
        d = detail.get("stock_files")
        if d and d.get("pinned"):
            print(f"original files at {d['dir']}: pinned ({len(d['files'])} files)")
    d = detail.get("weights")
    if d and d.get("pinned"):
        unread = [s for s, r in d["sizes"].items() if any(f["from"] != "bytes" for f in r["files"].values())]
        if unread:
            print(
                f"weights at {d['dir']}: not hashed ({', '.join(unread)}); only their SHA256SUMS file was checked. To "
                "hash them, run stock/check_pins.py with --hash-weights",
                file=sys.stderr if args.quiet else sys.stdout,
            )
        elif not args.quiet:
            how = ", ".join(f"{s}: {r['files']['pytorch_model.bin']['from']}" for s, r in d["sizes"].items())
            print(f"weights at {d['dir']}: pinned ({how})")
    for n in detail["noted"]:
        print(
            f"check_pins: note: {n}. The optimizations were tested with the versions in environment/requirements.lock",
            file=sys.stderr,
        )
    for b in bad:
        print(f"check_pins: {b}", file=sys.stderr)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
