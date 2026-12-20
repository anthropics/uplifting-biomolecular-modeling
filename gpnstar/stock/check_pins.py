"""Check the installed gpn, library versions and checkpoint files against stock/PINS.json.

Usage:
    python stock/check_pins.py [--weights DIR [--variant NAME|all]] [--gpu] [--quiet] [--skip-package]
"""

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import tarfile
from importlib import metadata as md

HERE = os.path.dirname(os.path.abspath(__file__))
# Libraries whose installed versions are checked against PINS.json.
PINNED_STACK = ("torch", "triton", "huggingface_hub", "safetensors", "accelerate", "numpy", "zarr", "nvidia_cudnn_cu13")
REFUSED_IF_OFF = ("transformers",)  # Upstream pins transformers to an exact version.


def sha256_file(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def dist_version(name):
    for n in (name, name.replace("_", "-"), name.replace("-", "_")):
        try:
            return md.version(n)
        except md.PackageNotFoundError:
            continue
    return None


def archive_sources(archive_path, package_dir="src/gpn"):
    """Return {path under site-packages: sha256} for files under src/gpn in the bundled archive."""
    out = {}
    with tarfile.open(archive_path, "r:gz") as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            parts = m.name.split("/", 1)
            if len(parts) < 2 or not parts[1].startswith(package_dir + "/"):
                continue
            rel = "gpn/" + parts[1][len(package_dir) + 1 :]
            out[rel] = hashlib.sha256(t.extractfile(m).read()).hexdigest()
    return out


def check_gpn(pins):
    """Check gpn's version, commit and files against the pin and the bundled archive."""
    up = pins["upstream"]["gpn"]
    try:
        dist = md.distribution("gpn")
    except md.PackageNotFoundError:
        return [f"gpn is not installed. Install gpn {up['version']} from {up['repo']} at commit {up['commit']}"], None
    bad = []
    if dist.version != up["version"]:
        bad.append(f"gpn {dist.version} is installed, but {up['version']} (commit {up['commit'][:8]}) is required")
    commit = None
    try:
        raw = dist.read_text("direct_url.json")
        if raw:
            commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id")
    except (OSError, ValueError):
        commit = None
    if commit is None:
        # This note is printed only if the file comparison below passes.
        commit_note = f"same files as commit {up['commit'][:8]}"
    elif commit != up["commit"]:
        bad.append(f"gpn was installed from commit {commit}, but {up['commit']} is required")
        commit_note = f"commit {commit[:8]} (unsupported)"
    else:
        commit_note = f"commit {commit[:8]}"
    archive = os.path.join(HERE, os.path.basename(up["archive"]))
    if not os.path.exists(archive):
        return bad + [f"cannot verify gpn: {archive} was not found"], None
    got = sha256_file(archive)
    if got != pins["archive"]["sha256"]:
        return bad + [
            (
                f"cannot verify gpn: the sha256 of {os.path.basename(archive)} is {got[:16]}..., expected "
                f"{pins['archive']['sha256'][:16]}..."
            )
        ], None
    n_ok, modified, missing = 0, [], []
    for rel, want in sorted(archive_sources(archive, up.get("package_dir", "src/gpn")).items()):
        p = dist.locate_file(rel)
        if not os.path.exists(p):
            missing.append(rel)
        elif sha256_file(p) == want:
            n_ok += 1
        else:
            modified.append(rel)
    if modified or missing:
        bad.append(
            f"the installed gpn differs from the original (modified: {modified[:5]}, missing: {missing[:5]}). "
            "Reinstall it from the archive in gpnstar/stock/ with pip install --no-deps (this discards any edits)"
        )
    return (
        bad,
        (
            f"gpn {dist.version}: correct version ({commit_note}; {n_ok} installed files match "
            f"{os.path.basename(archive)})"
        ),
    )


def check_stack(pins):
    """Check transformers and the pinned library versions against PINS.json."""
    bad, notes = [], []
    for name in REFUSED_IF_OFF:
        want, got = pins["pins"].get(name), dist_version(name)
        if got is None:
            bad.append(f"{name} is not installed. Install {name}=={want}")
        elif str(got).split("+")[0] != str(want):
            bad.append(f"{name} {got} is installed, but gpn requires {name}=={want}")
        else:
            notes.append(f"{name} {got}: correct version")
    for name in PINNED_STACK:
        want, got = pins["pins"].get(name), dist_version(name)
        if want is None:
            continue
        if got is None:
            bad.append(f"{name} is not installed. Install version {want}")
        elif str(got).split("+")[0] != str(want).split("+")[0]:
            bad.append(
                f"{name} {got} is installed, but {want} is required. Install the versions in "
                "environment/requirements.lock"
            )
        else:
            notes.append(f"{name} {got}: correct version")
    return bad, notes


def snapshot_dir(root, repo, commit):
    """Return the snapshot directory of repo@commit under root, or None."""
    name = "models--" + repo.replace("/", "--")
    for cand in (os.path.join(root, "hub", name, "snapshots", commit), os.path.join(root, name, "snapshots", commit)):
        if os.path.isdir(cand):
            return cand
    if os.path.isfile(os.path.join(root, "config.json")) and os.path.isfile(os.path.join(root, "model.safetensors")):
        return root
    return None


def has_other_default(snap) -> bool:
    """Return whether the cache's default revision differs from `snap`."""
    snapshots, commit = os.path.split(snap)
    try:
        with open(os.path.join(os.path.dirname(snapshots), "refs", "main"), "rb") as fh:
            return fh.read(100) != commit.encode()
    except OSError:
        return os.path.exists(os.path.join(snapshots, "main"))


def has_other_settings(snap) -> bool:
    """Return whether `snap` has JSON files besides config.json, or is unreadable."""
    try:
        return any(
            name.endswith(".json") and name != "config.json" and not name.startswith("._") for name in os.listdir(snap)
        )
    except OSError:
        return True


def check_weights(root, keys, pins):
    bad, notes = [], []
    required = pins.get("weights_layout", {}).get("required_files") or [
        "config.json",
        "*.safetensors",
        "phylo_dist/pairwise.npy",
        "phylo_dist/in_clade.npy",
    ]
    for key in keys:
        var = pins["variants"].get(key)
        if var is None:
            bad.append(f"unknown --variant {key}. Choose from: {sorted(pins['variants'])}")
            continue
        repo, commit = var["hf_repo"], var["snapshot_commit"]
        files = (pins["weights"].get(repo) or {}).get("files")
        if not files:
            notes.append(f"{key}: skipped, because there are no checksums for {repo}")
            continue
        snap = snapshot_dir(root, repo, commit)
        if snap is None:
            bad.append(
                f"{key}: {repo} (revision {commit[:8]}) was not found in {root} (expected "
                f"hub/models--{repo.replace('/', '--')}/snapshots/{commit}/)"
            )
            continue
        if snap != root and has_other_default(snap):
            print(
                f"check_pins: WARNING {key}: in this cache, the repository ID may refer to a different revision than "
                f"the one checked. Load the model from {snap} instead.",
                file=sys.stderr,
            )
        if has_other_settings(snap):
            bad.append(f"{key}: {snap} contains a JSON file other than config.json, or cannot be read")
        n_ok, absent_optional = 0, []
        for rel, want in sorted(files.items()):
            p = os.path.join(snap, rel)
            is_required = any(fnmatch.fnmatch(rel, pat) for pat in required)
            if not os.path.exists(p):
                if is_required:
                    bad.append(f"{key}: the required file {rel} was not found in {snap}")
                else:
                    absent_optional.append(rel)
                continue
            size, got = os.path.getsize(p), sha256_file(p)
            if got != want["sha256"] or size != want["size_bytes"]:
                bad.append(
                    f"{key}: {rel} has sha256 {got[:16]}... ({size} bytes), expected {want['sha256'][:16]}... "
                    f"({want['size_bytes']} bytes) for {repo}"
                )
            else:
                n_ok += 1
        note = f"{key}: {snap}: {n_ok}/{len(files)} files verified ({repo}, revision {commit[:8]})"
        if absent_optional:
            note += f"; optional files not found: {absent_optional}"
        notes.append(note)
    return bad, notes


def check_gpu(pins):
    try:
        import torch
    except ImportError:
        return ["--gpu: could not import torch"]
    if not torch.cuda.is_available():
        return ["--gpu: no CUDA device was found"]
    notes = []
    for i in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(i)
        sm = f"sm_{cc[0]}{cc[1]}"
        mib = torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)
        cls = next(
            (
                k
                for k, v in pins.get("gpus", {}).items()
                if v["sm"] == sm and abs(mib - v["memory_mib"]) <= 0.1 * v["memory_mib"]
            ),
            None,
        )
        notes.append(
            f"GPU {i}: {torch.cuda.get_device_name(i)} {sm} {mib} MiB, "
            + (f"tested ({cls})" if cls else "untested (the optimizations will still be applied)")
        )
    return notes


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Check that gpn, its dependencies and (optionally) the model weights match the versions in stock/PINS.json."
        )
    )
    ap.add_argument(
        "--weights",
        default=None,
        help="also verify the weights in this directory (HF_HOME, a Hub cache or a model snapshot)",
    )
    ap.add_argument(
        "--variant",
        default="v100-200m",
        help="models to verify with --weights: a name, a comma-separated list or 'all' (default: v100-200m)",
    )
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--skip-package", action="store_true", help="skip the package checks and run only --weights or --gpu"
    )
    a = ap.parse_args()
    pins = json.load(open(os.path.join(HERE, "PINS.json")))
    bad, notes = [], []
    if not a.skip_package:
        b, note = check_gpn(pins)
        bad += b
        if note and not b:
            notes.append(note)
        b, n = check_stack(pins)
        bad += b
        notes += n
    if a.weights:
        keys = (
            sorted(pins["variants"]) if a.variant == "all" else [k.strip() for k in a.variant.split(",") if k.strip()]
        )
        b, n = check_weights(a.weights, keys, pins)
        bad += b
        notes += n
    if a.gpu:
        notes += check_gpu(pins)
    if not a.quiet:
        for n in notes:
            print(f"check_pins: {n}")
    if bad:
        for b in bad:
            print(f"check_pins: ERROR: {b}", file=sys.stderr)
        sys.exit(3)
    print("check_pins: OK")


if __name__ == "__main__":
    main()
