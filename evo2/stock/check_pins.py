"""Check installed packages, the checkpoint and the GPU against PINS.json.

Usage:
    python stock/check_pins.py [--weights CKPT --model_name NAME] [--gpu] [--quiet]
"""

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import pathlib
import stat
import sys
import zipfile
from importlib import metadata as md

HERE = os.path.dirname(os.path.abspath(__file__))
NAMED = ("torch", "triton", "flash_attn", "numpy", "transformer_engine")


def sha256_file(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def wheel_record(wheel_path):
    """Return {relative path: sha256 hex} from a wheel's RECORD file."""
    rec = {}
    with zipfile.ZipFile(wheel_path) as z:
        name = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")][0]
        for line in z.read(name).decode().splitlines():
            parts = line.split(",")
            if len(parts) >= 2 and parts[1].startswith("sha256="):
                rec[parts[0]] = base64.urlsafe_b64decode(parts[1][len("sha256=") :] + "==").hex()
    return rec


def dist_version(name):
    for n in (name, name.replace("_", "-"), name + "_cu12"):
        try:
            return md.version(n)
        except md.PackageNotFoundError:
            continue
    return None


def check_dist(name, pin):
    """Check a package's version and that its files match the bundled wheel."""
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return [f"{name} is not installed. Install {name}=={pin['version']}"], None
    bad = []
    if dist.version != pin["version"]:
        bad.append(f"{name} {dist.version} is installed, but only {pin['version']} is supported")
    wheel = os.path.join(HERE, os.path.basename(pin["archives"]["wheel"]["file"]))
    if not os.path.exists(wheel):
        return bad + [f"Cannot verify {name}, because {wheel} is missing"], None
    n_ok, modified, missing = 0, [], []
    for rel, want in wheel_record(wheel).items():
        if ".dist-info/" in rel:
            continue
        p = dist.locate_file(rel)
        if not os.path.exists(p):
            missing.append(rel)
        elif sha256_file(p) == want:
            n_ok += 1
        else:
            modified.append(rel)
    if modified or missing:
        bad.append(
            f"The installed {name} files differ from the original package. Modified: "
            f"{modified[:5]}. Missing: {missing[:5]}"
        )
    return bad, f"{name} {dist.version}: OK ({n_ok} installed files match {os.path.basename(wheel)})"


def check_stack(pins):
    """Report installed library versions that differ from those pinned in PINS.json."""
    te = dist_version("transformer_engine") if importlib.util.find_spec("transformer_engine") is not None else None
    sid = next(
        (
            s
            for s, st in pins["stacks"].items()
            if (st["pins"].get("transformer_engine") != "absent") == (te is not None)
        ),
        None,
    )
    if sid is None:
        return [
            (
                "No recommended library versions are listed for an environment "
                f"{'with' if te else 'without'} Transformer Engine"
            )
        ]
    notes = [
        (
            f"Environment {sid} ({'transformer_engine ' + te if te else 'no transformer_engine'}) supports "
            f"{', '.join(pins['stacks'][sid]['serves'])}"
        )
    ]
    for name in NAMED:
        want = pins["stacks"][sid]["pins"].get(name)
        got = te if name == "transformer_engine" else dist_version(name)
        if want in (None, "absent") or got is None:
            continue
        if str(got).split("+")[0] != str(want).split("+")[0]:
            notes.append(f"{name} {got} is installed, but {want} is recommended. Continuing anyway")
    return notes


def names_one_file(path):
    """Return False if the path is unresolvable or passes through /proc."""
    done, todo = "/", list(pathlib.Path(path).absolute().parts)
    while todo:
        # normpath is valid because `done` contains no symlinks.
        step = os.path.normpath(os.path.join(done, todo.pop(0)))
        if step.strip("/") == "proc":
            return False
        try:
            if stat.S_ISLNK(os.lstat(step).st_mode):
                todo[:0] = pathlib.Path(os.readlink(step)).parts
            else:
                done = step
        except OSError:
            return False
    return True


def check_weights(model_name, path, pins):
    ck = (pins.get("checkpoints") or {}).get(model_name)
    if ck is None:
        return [
            (
                f"No checksum is known for {model_name}. The model name should be one of: "
                f"{sorted(pins.get('checkpoints') or {})}"
            )
        ]
    if not os.path.isfile(path):
        return [f"The checkpoint {path} is not a file"]
    if not names_one_file(path):
        return [f"The checkpoint {path} cannot be verified through its symbolic links. Use the file's real path"]
    got = sha256_file(path)
    return (
        []
        if got == ck["sha256"]
        else [
            (
                f"{path} has the wrong SHA-256 checksum for {model_name} (got "
                f"{got[:16]}..., expected {ck['sha256'][:16]}...)"
            )
        ]
    )


def check_gpu(pins):
    try:
        import torch
    except ImportError:
        return ["Cannot check the GPU, because PyTorch could not be imported"]
    if not torch.cuda.is_available():
        return ["No CUDA device is visible"]
    notes = []
    for i in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(i)
        sm = f"sm_{cc[0]}{cc[1]}"
        mib = torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)
        cls = next(
            (
                k
                for k, v in pins["gpus"].items()
                if v["sm"] == sm and abs(mib - v["memory_mib"]) <= 0.1 * v["memory_mib"]
            ),
            None,
        )
        notes.append(
            f"GPU {i}: {torch.cuda.get_device_name(i)} {sm} {mib} MiB, "
            + (f"supported ({cls})" if cls else "an untested GPU type. Continuing anyway")
        )
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--model_name", default="evo2_7b")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    pins = json.load(open(os.path.join(HERE, "PINS.json")))
    bad, notes = [], []
    for name, pin in pins["upstream"].items():
        b, note = check_dist(name, pin)
        bad += b
        if note and not b:
            notes.append(note)
    notes += check_stack(pins)
    if a.weights:
        b = check_weights(a.model_name, a.weights, pins)
        bad += b
        if not b:
            notes.append(f"{a.model_name}: {a.weights} has the expected checksum")
    if a.gpu:
        notes += check_gpu(pins)
    if not a.quiet:
        for n in notes:
            print(f"check_pins: {n}")
    if bad:
        for b in bad:
            print(f"check_pins: ERROR: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
