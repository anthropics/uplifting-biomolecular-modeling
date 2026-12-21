#!/usr/bin/env python3
"""Check that the installed Protenix version and .py files match the pinned wheel.

Usage: python -I stock/check_pins.py [--quiet]

Uses only the standard library, so it runs without torch, the kit or a GPU.
"""

import base64
import hashlib
import importlib.metadata as md
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = "protenix"
STACK_DISTS = ("torch", "triton", "cuequivariance-torch", "cuequivariance-ops-torch-cu13")


def read_pins(path=None):
    with open(path or os.path.join(HERE, "PINS.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def wheel_record(wheel_path):
    """Return {path: sha256 hex} for the wheel's .py files."""
    out = {}
    with zipfile.ZipFile(wheel_path) as z:
        rec = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        for line in z.read(rec).decode().splitlines():
            parts = line.split(",")
            if (
                len(parts) < 2
                or not parts[1].startswith("sha256=")
                or not parts[0].endswith(".py")
                or ".dist-info/" in parts[0]
            ):
                continue
            b64 = parts[1][len("sha256=") :]
            out[parts[0]] = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).hex()
    return out


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dist_version(name):
    try:
        return md.distribution(name).version
    except md.PackageNotFoundError:
        return None


def torch_build():
    """Return torch's version with its local tag, without importing torch."""
    v = dist_version("torch")
    if v is None or "+" in v:
        return v
    try:
        src = md.distribution("torch").locate_file("torch/version.py").read_text(encoding="utf-8")
    except (OSError, AttributeError, ValueError):
        return v
    m = re.search(r"^__version__\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", src, re.M)
    full = m.group(1) if m else None
    return full if full and full.split("+")[0] == v else v


def stack_record(pins):
    st = pins.get("pinned_stack") or {}
    found = {"python": sys.version.split()[0], "torch": torch_build()}
    found.update({n: dist_version(n) for n in STACK_DISTS if n != "torch"})
    return [(n, found.get(n), str(st[n])) for n in ("python",) + STACK_DISTS if n in st and found.get(n) != str(st[n])]


def check(pins=None, wheel_path=None):
    """Return (errors, details), with no errors if the installed Protenix matches the pins."""
    pins = pins or read_pins()
    want = str(pins["protenix_version"])
    wheel_path = wheel_path or os.path.join(HERE, os.path.basename(pins["wheel"]["file"]))
    detail = {"python": sys.version.split()[0], "stack": stack_record(pins), PACKAGE: None}
    try:
        dist = md.distribution(PACKAGE)
    except md.PackageNotFoundError:
        return [
            (
                f"{PACKAGE} is not installed, expected {PACKAGE}=={want} (pip install "
                f"{pins['wheel']['file']}). If you installed it with 'pip install --user' or put it on "
                "PYTHONPATH, use a virtual environment instead"
            )
        ], detail
    bad = []
    d = {
        "version": dist.version,
        "location": str(dist.locate_file("")),
        "pinned": False,
        "files_checked": 0,
        "files_differ": [],
    }
    if dist.version != want:
        bad.append(f"{PACKAGE} {dist.version} is installed, expected {want}")
    if os.path.isfile(wheel_path):
        base = str(dist.locate_file(""))
        for rel, digest in wheel_record(wheel_path).items():
            d["files_checked"] += 1
            p = os.path.join(base, rel)
            if not os.path.isfile(p) or _sha(p) != digest:
                d["files_differ"].append(rel)
        if d["files_differ"]:
            bad.append(
                f"{PACKAGE} {dist.version} at {base}: {len(d['files_differ'])} file(s) differ from the reference "
                f"wheel ({d['files_differ'][:3]}...)"
            )
        if d["files_checked"] == 0:
            bad.append(f"no .py files listed in the reference wheel {wheel_path}")
    else:
        bad.append(f"reference wheel not found: {wheel_path} (wheel.file in stock/PINS.json)")
    d["pinned"] = not bad
    detail[PACKAGE] = d
    return bad, detail


def stack_line(entries):
    if not entries:
        return None
    return (
        "STACK differs from the expected versions: "
        + "; ".join(f"{n} {f or 'absent'}, expected {w}" for n, f, w in entries)
        + " (continuing anyway: `check` and `pred` will report any optimizations that cannot run in this environment)"
    )


def main():
    quiet = "--quiet" in sys.argv[1:]
    pins = read_pins()
    bad, detail = check(pins)
    if not quiet:
        p = detail.get(PACKAGE) or {}
        if p.get("pinned"):
            print(f"{PACKAGE} {p['version']}: verified ({p['files_checked']} files match the wheel) at {p['location']}")
        st = pins.get("pinned_stack") or {}
        print(
            (
                "Python and the GPU libraries match the expected versions"
                if not detail["stack"]
                else "Python and the GPU libraries do not match the expected versions"
            )
            + f" (stock/PINS.json pinned_stack: {', '.join(f'{k} {v}' for k, v in st.items())}); "
            f"python {detail['python']}"
        )
    line = stack_line(detail["stack"])
    if line:  # Warn even with --quiet. Dependency version mismatches don't fail the check.
        print(line, file=sys.stderr)
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
