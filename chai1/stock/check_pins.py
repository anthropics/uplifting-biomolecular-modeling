#!/usr/bin/env python3
"""Check that chai_lab 0.6.1 is installed and matches the pinned wheel.

Usage: python -I stock/check_pins.py [--quiet] [--strict-stack]

Exits 3 on failure. An unpinned torch/CUDA stack fails only with --strict-stack or
CHAI1_OPT_STRICT_STACK=1.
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
ENV_STRICT_STACK = "CHAI1_OPT_STRICT_STACK"
STRICT_FLAG = "--strict-stack"


def strict_stack(argv=(), environ=None):
    """Return True if `--strict-stack` is passed or CHAI1_OPT_STRICT_STACK is 1."""
    environ = os.environ if environ is None else environ
    v = str(environ.get(ENV_STRICT_STACK, "") or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"invalid value {ENV_STRICT_STACK}={v!r}, expected 1, 0 or unset")
    return STRICT_FLAG in list(argv) or v == "1"


def torch_build():
    """Return the installed torch (version, cuda) without importing torch."""
    try:
        dist = md.distribution("torch")
    except md.PackageNotFoundError:
        return None, None
    version, cuda = dist.version, None
    try:
        src = dist.locate_file("torch/version.py").read_text(encoding="utf-8")
    except (OSError, AttributeError, ValueError):
        return version, cuda
    m = re.search(r"^__version__\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", src, re.M)
    full = m.group(1) if m else None
    m = re.search(r"^cuda\b[^=\n]*=\s*['\"]([^'\"]*)['\"]", src, re.M)
    cuda = (m.group(1) or None) if m else None
    if full and "+" not in version and full.split("+")[0] == version:
        version = full
    return version, cuda


def cuda_of_tag(tag):
    m = re.fullmatch(r"cu(\d+)(\d)", str(tag or ""))
    return f"{m.group(1)}.{m.group(2)}" if m else None


def cuda_build(version, cuda):
    tag = version.split("+", 1)[1] if version and "+" in version else None
    return (str(cuda) if cuda else None) or cuda_of_tag(tag)


def torch_label(version, cuda):
    if not version:
        return "torch not installed"
    if "+" in version:
        return f"torch {version}"
    if not cuda:
        return f"torch {version} (CUDA build unknown)"
    return f"torch {version}+cu{str(cuda).replace('.', '')}"


def build_matches(entry, version, cuda):
    """Return True if torch `version` and `cuda` match the pinned build in `entry`."""
    et = str(entry.get("torch") or "")
    ev, etag = et.split("+", 1)[0], (et.split("+", 1)[1] if "+" in et else None)
    iv, itag = version.split("+", 1)[0], (version.split("+", 1)[1] if "+" in version else None)
    if not ev or iv != ev:
        return False
    if itag is not None and etag is not None and itag != etag:
        return False
    icuda, ecuda = cuda_build(version, cuda), (str(entry["cuda"]) if entry.get("cuda") else cuda_of_tag(etag))
    return icuda is not None and ecuda is not None and icuda == ecuda


def stack_verdict(pins=None):
    """Describe the installed torch/CUDA stack and whether it is a pinned one."""
    pins = pins or read_pins()
    up = pins["upstream"]
    spec = next((r for r in up.get("declared_ranges", []) if r.startswith("torch")), None)
    stacks = {k: v for k, v in (pins.get("stacks") or {}).items() if isinstance(v, dict)}
    builds = [str(v["torch"]) for v in stacks.values() if v.get("torch")]
    tv, cuda = torch_build()
    pinned = next((k for k, v in stacks.items() if build_matches(v, tv, cuda)), None) if tv else None
    t = {
        "version": tv,
        "cuda": cuda,
        "cuda_build": (cuda_build(tv, cuda) if tv else None),
        "declared_range": spec,
        "in_range": (torch_in_range(tv, spec) if (tv and spec) else None),
        "pinned_stack": pinned,
        "pinned": pinned is not None,
        "pinned_builds": builds,
    }
    t["line"] = (
        None
        if t["pinned"]
        else (
            f"STACK version mismatch: {torch_label(tv, cuda)} (expected: "
            f"{', '.join('torch ' + b for b in builds) or 'none listed'})"
        )
    )
    return t


def read_pins(path=None):
    with open(path or os.path.join(HERE, "PINS.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def wheel_record(wheel_path):
    """Return {path: sha256 hex} for chai_lab files in the wheel's RECORD."""
    out = {}
    with zipfile.ZipFile(wheel_path) as z:
        rec = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        for line in z.read(rec).decode().splitlines():
            parts = line.split(",")
            if len(parts) < 2 or not parts[1].startswith("sha256=") or not parts[0].startswith("chai_lab/"):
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


def torch_in_range(version, spec):
    def tup(v):
        return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])

    v = tup(version)
    for clause in spec.split(",")[0:]:
        m = re.match(r"^\s*torch\s*|\s*", clause)
        c = clause[m.end() :] if clause.strip().startswith("torch") else clause.strip()
        m = re.match(r"(<=|>=|==|<|>|~=)\s*([\d.]+)", c)
        if not m:
            continue
        op, bound = m.group(1), tup(m.group(2))
        vb = v[: len(bound)] if op in ("<", "<=", ">", ">=") else v
        ok = {
            "<": vb < bound,
            "<=": vb <= bound,
            ">": vb > bound,
            ">=": vb >= bound,
            "==": vb == bound,
            "~=": vb >= bound,
        }[op]
        if not ok:
            return False
    return True


def check(pins=None, wheel_path=None, strict=False):
    """Return (errors, details). An unpinned torch stack is an error only if `strict`."""
    pins = pins or read_pins()
    up = pins["upstream"]
    wheel_path = wheel_path or os.path.join(HERE, os.path.basename(up["wheel"]["file"]))
    bad, detail = [], {"python": sys.version.split()[0]}
    detail["torch"] = stack_verdict(pins)
    detail["torch"]["strict"] = bool(strict)
    if strict and not detail["torch"]["pinned"]:
        bad.append(
            f"{detail['torch']['line']}. This build is not allowed with {STRICT_FLAG} or {ENV_STRICT_STACK}=1. Remove "
            "them to continue with a warning."
        )
    try:
        dist = md.distribution(up["package"])
    except md.PackageNotFoundError:
        detail["chai_lab"] = None
        return [
            (
                f"{up['package']}=={up['version']} is not installed ({up['install']}). If you used 'pip install "
                "--user' or PYTHONPATH, use a virtual environment instead"
            )
        ] + bad, detail
    bad_up = []
    d = {
        "version": dist.version,
        "location": str(dist.locate_file("")),
        "pinned": False,
        "files_checked": 0,
        "files_differ": [],
    }
    if dist.version != up["version"]:
        bad_up.append(f"{up['package']} {dist.version} is installed, expected version {up['version']}")
    if os.path.isfile(wheel_path):
        rec = wheel_record(wheel_path)
        base = dist.locate_file("")
        differ = []
        for rel, want in rec.items():
            if not rel.endswith(".py"):
                continue
            p = os.path.join(str(base), rel)
            d["files_checked"] += 1
            if not os.path.isfile(p) or _sha(p) != want:
                differ.append(rel)
        d["files_differ"] = differ
        if differ:
            bad_up.append(
                f"{up['package']} {dist.version} at {base}: {len(differ)} file(s) differ from the "
                f"expected wheel ({differ[:3]}...)"
            )
        if d["files_checked"] == 0:
            bad_up.append(f"the expected wheel {wheel_path} lists no chai_lab .py files")
    else:
        bad_up.append(f"expected wheel not found: {wheel_path} (set in stock/PINS.json upstream.wheel.file)")
    d["pinned"] = not bad_up
    detail["chai_lab"] = d
    return bad_up + bad, detail


def main():
    quiet = "--quiet" in sys.argv[1:]
    pins = read_pins()
    try:
        strict = strict_stack(sys.argv[1:])
    except ValueError as e:
        print(f"check_pins: {e}", file=sys.stderr)
        sys.exit(3)
    bad, detail = check(pins, strict=strict)
    t = detail.get("torch") or {}
    if not quiet:
        c = detail.get("chai_lab") or {}
        if c.get("pinned"):
            print(
                f"chai_lab {c['version']} at {c['location']} matches the expected wheel "
                f"({c['files_checked']} files checked)"
            )
        ps = (
            (
                f"; matches the expected environment {t['pinned_stack']} (modes "
                f"{','.join((pins.get('stacks') or {}).get(t['pinned_stack'], {}).get('modes', []))})"
            )
            if t.get("pinned_stack")
            else "; not an expected environment (see stock/PINS.json)"
        )
        print(
            f"torch {t.get('version')} (chai-lab declares {t.get('declared_range')}){ps}; python {detail.get('python')}"
        )
    if t.get("line") and not strict:
        print(
            f"{t['line']}. Continuing anyway (use {STRICT_FLAG} or set {ENV_STRICT_STACK}=1 to stop instead).",
            file=sys.stderr,
        )
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
