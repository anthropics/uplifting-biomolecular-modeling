#!/usr/bin/env python3
"""Check installed packages, the checkout or the weights against PINS.json."""

import ast
import contextlib
import filecmp
import hashlib
import importlib.metadata as md
import itertools
import json
import os
import pathlib
import re
import sys
import tarfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(HERE)


def normalize(v):
    """Normalize a version string for comparison, dropping trailing zero fields."""
    if v is None:
        return None
    v = str(v).strip()
    parts = v.split("+")[0].split(".")
    while len(parts) > 1 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts) + ("+" + v.split("+", 1)[1] if "+" in v else "")


def read_pins(path=None):
    with open(path or os.path.join(HERE, "PINS.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def installed_version(name, installed=None):
    if installed is not None:
        for k, v in installed.items():
            if k.lower().replace("_", "-") == name.lower().replace("_", "-"):
                return v
        return None
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def check(pins, installed=None, gpu=False):
    """Compare installed versions with the pins and return (errors, details)."""
    bad, detail = [], {}
    gpu_only = set(pins.get("pins_gpu_only") or [])
    for name, want in pins["pins"].items():
        have = installed_version(name, installed)
        required = gpu or name not in gpu_only
        ok = have is not None and normalize(have) == normalize(want)
        detail[name] = {"want": want, "have": have, "pinned": ok, "required": required}
        if (name, have) == ("nvidia-cublas-cu12", "12.9.2.10"):
            print(
                "NOTE: this kit now needs a newer cuBLAS. To update it, run: pip install --no-deps "
                "nvidia-cublas-cu12==12.9.3.13",
                file=sys.stderr,
            )
        elif not ok and required:
            bad.append(f"{name}: {'not installed' if have is None else 'installed ' + have}; want {want}")
    return bad, detail


def sha256(path):  # Defined here because opt_core may not be installed.
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def check_checkout(pins, checkout_dir, kit_dir=None):
    """Check the checkout's files against PINS.json and the kit's patched copies."""
    C = pins["checkout"]
    root = os.path.join(checkout_dir, C["subtree"])
    if not os.path.isdir(root):
        return [f"{root}: not a directory"], 0
    found = set()
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in fs:
            if f.endswith(".pyc"):
                continue
            p = os.path.join(d, f)
            if os.path.islink(p):
                continue
            found.add(os.path.relpath(p, checkout_dir))
    expected = set(C["relpaths"])
    bad = [f"{rel}: missing" for rel in sorted(expected - found)]
    # Users keep weights and results in the checkout, so ignore non-code files and macOS ._ files.
    bad += [
        f"{rel}: unexpected file"
        for rel in sorted(found - expected)
        if rel.endswith((".py", ".so")) and "/._" not in rel
    ]
    patched_dir = os.path.join(kit_dir or os.path.join(TREE, pins["kit"]["dir"]), "patches", "patched_files")
    for rel in C["patched_relpaths"]:
        if rel not in found:
            continue
        want = os.path.join(patched_dir, rel)
        if (
            os.path.isfile(want)
            and not filecmp.cmp(os.path.join(checkout_dir, rel), want, shallow=False)
            and code(pathlib.Path(checkout_dir, rel).read_bytes()) != code(pathlib.Path(want).read_bytes())
        ):
            bad.append(f"{rel}: does not match the kit's patched copy (move dl_binder_design aside and install again)")
    return bad, len(expected)


def patched(sources, diffs):
    """Return `sources` with the kit's diffs applied, raising if any hunk doesn't match."""
    files, lines, at = {rel: text.splitlines(True) for rel, text in sources.items()}, [], 0
    for line in b"".join(diffs).splitlines(True):
        if line.startswith(b"+++ b/"):
            lines = files.setdefault(line[6:].strip().decode(), [])
        elif hunk := re.match(rb"@@ \S+ \+(\d+)", line):
            at = int(hunk[1]) - 1
        elif not line.startswith((b"#", b"--- a/")):
            if line[:1] != b"+" and lines.pop(at) != line[1:]:
                raise ValueError(line)
            if line[:1] != b"-":
                lines.insert(at, line[1:])
                at += 1
    return {rel: b"".join(lines) for rel, lines in files.items()}


def code(source):
    """Return the AST dump, ignoring comments and layout."""
    try:
        return ast.dump(ast.parse(source))
    except (SyntaxError, ValueError):
        return source


def edited_sources(pins, driver_dir, kit_dir):
    C, fresh = pins["checkout"], {}
    wanted = {
        rel
        for rel in C["relpaths"]
        if re.search(r"/alphafold/model/(modules|common_modules|mapping|utils|config)\.py$", rel)
    }
    with contextlib.suppress(OSError, EOFError, tarfile.TarError, zlib.error), tarfile.open(
        os.path.join(HERE, pins["upstream"]["archive"])
    ) as tar:
        found = (
            (rel, tar.extractfile(member).read()) for member in tar if (rel := member.name.partition("/")[2]) in wanted
        )
        # Stop once all wanted files are found, without decompressing the rest.
        fresh.update(itertools.islice(found, len(wanted)))
    try:  # Apply the diffs to upstream because users may also edit the patched copies.
        parts = [
            part
            for diff in C["patches"]
            for part in re.split(rb"(?m)^(?=--- )", pathlib.Path(kit_dir, diff).read_bytes())
        ]
        fresh = patched(fresh, [part for part in parts if part.split(b"\n")[0][6:].decode(errors="replace") in wanted])
    except (OSError, ValueError, LookupError):
        fresh.update(
            {
                rel: copy.read_bytes()
                for rel in wanted
                if (copy := pathlib.Path(kit_dir, "patches", "patched_files", rel)).is_file()
            }
        )
    return sorted(
        rel
        for rel, text in fresh.items()
        if (own := pathlib.Path(driver_dir, os.path.relpath(rel, C["subtree"]))).is_file()
        and own.read_bytes() != text
        and code(own.read_bytes()) != code(text)
    )


_WEIGHTS_DIGESTS = {}  # (realpath, size, mtime_ns) -> sha256
WEIGHTS_NOT_PINNED = "not pinned (expected {pin12}). Continuing with these weights."


def weights_verdict(pins, params_dir, digest=None):
    """Return the parameter file's SHA-256 and whether it matches the pin."""
    W = pins["weights"]
    p = os.path.join(params_dir, W["file"])
    name = os.path.basename(W["file"])
    if not os.path.isfile(p):
        return {
            "file": p,
            "name": name,
            "present": False,
            "sha256": None,
            "bytes": None,
            "pinned": False,
            "pin": W["sha256"],
            "reason": f"{p}: not found",
        }
    st = os.stat(p)
    cached_utc = None
    if digest is not None:
        have, cached_utc = digest(p)
    else:
        key = (os.path.realpath(p), st.st_size, st.st_mtime_ns)
        if key not in _WEIGHTS_DIGESTS:
            _WEIGHTS_DIGESTS[key] = sha256(p)
        have = _WEIGHTS_DIGESTS[key]
    return {
        "file": p,
        "name": name,
        "present": True,
        "sha256": have,
        "bytes": st.st_size,
        "pinned": have == W["sha256"] and st.st_size == W["bytes"],
        "pin": W["sha256"],
        "reason": None,
        "cached_utc": cached_utc,
    }


def weights_words(v):
    if not v.get("present"):
        return None
    s12 = str(v["sha256"])[:12]
    return (
        f"weights={v['name']} sha256={s12} (pinned)"
        if v.get("pinned")
        else f"weights sha256={s12} {WEIGHTS_NOT_PINNED.format(pin12=str(v.get('pin'))[:12])}"
    )


def check_weights(pins, params_dir):
    """Return (errors, path), where only a missing parameter file is an error."""
    v = weights_verdict(pins, params_dir)
    return ([v["reason"]] if v["reason"] else []), v["file"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pins = read_pins()
    quiet, gpu = "--quiet" in argv, "--gpu" in argv
    bad, detail = [], {}
    if "--checkout" in argv:
        b, n = check_checkout(pins, argv[argv.index("--checkout") + 1])
        if not quiet:
            within_n = [x for x in b if not x.endswith(": unexpected file")]
            print(f"checkout: {n - len(within_n)}/{n} pinned files present" + (f"; {len(b)} problems" if b else ""))
        bad += [f"checkout {x}" for x in b]
    elif "--weights" in argv:
        v = weights_verdict(pins, argv[argv.index("--weights") + 1])
        if not quiet:
            print(f"weights: {v['file']} " + (weights_words(v) or "not found"))
        bad += [f"weights {v['reason']}"] if v["reason"] else []
    else:
        bad, detail = check(pins, gpu=gpu)
        if not quiet:
            for name, d in detail.items():
                state = (
                    "pinned"
                    if d["pinned"]
                    else ("absent (cpu-only host)" if d["have"] is None and not d["required"] else "NOT PINNED")
                )
                print(f"{name} {d['have']}: {state} (want {d['want']})")
    for b in bad:
        print(f"check_pins: {b}", file=sys.stderr)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
