#!/usr/bin/env python3
"""Check the ProteinMPNN checkout and weights file against stock/PINS.json.

usage: python -I stock/check_pins.py [--variant soluble|vanilla] [--mpnn-dir DIR]
[--checks package,weights] [--json]

Exits 3 if something is missing or git shows that the checkout isn't based on the tested commit.
Unpinned weights produce only a warning.

Keep this file standard-library only.
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PINS_PATH = os.path.join(HERE, "PINS.json")
VARIANTS = ("soluble", "vanilla")
# Upstream files bundled in stock/src.
STOCK_SRC_FILES = ("protein_mpnn_run.py", "protein_mpnn_utils.py", "helper_scripts/parse_multiple_chains.py")
CHECKS = ("package", "weights")
SELECTED = set(CHECKS)


def load_pins(path=PINS_PATH):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo):
    """Return the checkout's HEAD commit, or None if it can't be determined."""
    if not os.path.isdir(os.path.join(repo, ".git")):
        return None
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def is_based_on(repo, commit):
    """Return whether the checkout's history includes `commit`, without fetching anything."""
    cmd = ["git", "-C", repo, "rev-list", "--missing=allow-any", "HEAD", "--"]
    return commit in subprocess.run(cmd, capture_output=True, text=True).stdout.split()


NOT_PINNED = "NOT PINNED: these are not the tested weights listed in stock/PINS.json. Using them anyway"


def pinned_weights(pins):
    """Map the sha256 of each pinned weights file to its path."""
    names = {}
    for w in pins["weights"].values():
        names.setdefault(w["sha256"], w["path"])
    return names


def weights_file(pins, variant, mpnn_dir=None, model_name=None):
    """Return the weights file path for `variant`, with `model_name` overriding its default file name."""
    v = pins["variants"][variant]
    return os.path.join(
        mpnn_dir or "", os.path.dirname(pins["weights"][v["weights"]]["path"]), f"{model_name or v['model_name']}.pt"
    )


def weights_line(record):
    s12 = record["sha256"][:12]
    return (
        f"weights={record['pinned']} sha256={s12} (pinned)"
        if record["pinned"]
        else f"weights sha256={s12} {NOT_PINNED}"
    )


def check_weights(pins, path):
    """Hash the weights file and look it up in the pins.

    Only a missing file is an error.
    """
    if not os.path.isfile(path):
        return [f"weights file not found: {path}"], {
            "file": path,
            "sha256": None,
            "pinned": None,
            "verdict": None,
            "line": None,
        }
    digest = sha256(path)
    pinned = pinned_weights(pins).get(digest)
    record = {"file": path, "sha256": digest, "pinned": pinned, "verdict": "pinned" if pinned else "not_pinned"}
    record["line"] = weights_line(record)
    return [], record


def check_clone(pins, variant, mpnn_dir, model_name=None, weights_path=None):
    """Check the checkout, its commit and, if selected, the weights file.

    Returns (errors, detail).
    """
    bad, detail = [], {"mpnn_dir": mpnn_dir, "variant": variant, "notes": []}
    up = pins["upstream"]
    if not mpnn_dir:
        bad.append(
            "MPNN_DIR is not set. Set it to your ProteinMPNN clone, or to a new folder and download "
            f"ProteinMPNN there ({up['install']})"
        )
        return bad, detail
    if not os.path.isdir(mpnn_dir):
        bad.append(
            f"MPNN_DIR={mpnn_dir!r} is not a directory. Correct the path, or download "
            f"ProteinMPNN there ({up['install']})"
        )
        return bad, detail
    if not os.path.isfile(os.path.join(mpnn_dir, "protein_mpnn_run.py")):
        bad.append(
            f"MPNN_DIR={mpnn_dir!r} does not contain protein_mpnn_run.py. Correct the path, or download "
            f"ProteinMPNN there ({up['install']})"
        )
    head = git_head(mpnn_dir)
    detail["head"] = head
    detail["pinned_commit"] = up["commit"]
    if head is None:
        detail["notes"].append(
            f"git can't read the commit of {mpnn_dir}, so FASTA headers may say git_hash=unknown. The tested "
            f"commit is {up['commit']}"
        )
    elif head != up["commit"] and not is_based_on(mpnn_dir, up["commit"]):
        bad.append(
            f"{mpnn_dir} is at commit {head}, not the tested commit {up['commit']}. "
            f"To switch to it, run: git -C {shlex.quote(mpnn_dir)} checkout {up['commit']}"
        )
    if "weights" not in SELECTED:
        return bad, detail
    wbad, detail["weights"] = check_weights(
        pins, weights_path or weights_file(pins, variant, mpnn_dir=mpnn_dir, model_name=model_name)
    )
    bad += wbad
    return bad, detail


def check_snapshot(root=None):
    """Return an error message for each missing bundled upstream file."""
    root = root or HERE
    return [
        f"stock/src/{rel}: missing" for rel in STOCK_SRC_FILES if not os.path.isfile(os.path.join(root, "src", rel))
    ]


def check(pins, variant="soluble", mpnn_dir=None, model_name=None, weights_path=None):
    return check_clone(
        pins,
        variant,
        mpnn_dir if mpnn_dir is not None else os.environ.get("MPNN_DIR"),
        model_name,
        weights_path=weights_path,
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Check that the ProteinMPNN clone and the model weights exist, and compare them with the tested "
        "versions in stock/PINS.json. Exits with code 3 if either is missing, or if the clone isn't based on the "
        "tested commit."
    )
    p.add_argument("--variant", default="soluble", choices=VARIANTS)
    p.add_argument("--mpnn-dir", default=None, help="the ProteinMPNN checkout (default: $MPNN_DIR)")
    p.add_argument("--model-name", default=None, help="name of the weights file without .pt, e.g. v_48_020 (default: the one in stock/PINS.json)")
    p.add_argument("--weights-file", default=None, help="path to a weights file to check instead of the one selected by --variant and --model-name")
    p.add_argument("--checks", default=",".join(CHECKS), help="comma-separated checks to run: 'package' checks the clone, and 'weights' also checks the weights file "
                                                              f"(default: {','.join(CHECKS)})")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--json", action="store_true", help="print the details as JSON on stdout")
    a = p.parse_args(argv)
    if not set(a.checks.split(",")) <= set(CHECKS) or not a.checks:
        p.error(f"invalid --checks {a.checks!r}. Use {' or '.join(CHECKS)}, or both separated by a comma")
    SELECTED.intersection_update(a.checks.split(","))
    pins = load_pins()
    bad, detail = check(pins, a.variant, a.mpnn_dir, a.model_name, weights_path=a.weights_file)
    notes = list(detail.get("notes") or [])
    if a.json:
        print(json.dumps({"pinned": not bad, "findings": bad, "notes": notes, "detail": detail}, indent=1))
    if not a.quiet:
        for line in notes:
            print(f"check_pins: note: {line}", file=sys.stderr)
    weights = detail.get("weights") or {}
    if weights.get("line") and not a.quiet:
        print(f"check_pins: {weights['line']}", file=sys.stderr)
    if bad:
        if not a.quiet:
            for line in bad:
                print(f"check_pins: {line}", file=sys.stderr)
        return 3
    if not a.quiet and not a.json:
        if SELECTED != set(CHECKS):
            print(
                f"check_pins: {','.join(c for c in CHECKS if c in SELECTED)} check passed (found ProteinMPNN "
                f"in {detail['mpnn_dir']})"
            )
            return 0
        print(
            f"check_pins: {a.variant} ready (ProteinMPNN {(detail['head'] or 'unknown')[:8]} at {detail['mpnn_dir']}; "
            f"the tested commit is {pins['upstream']['commit'][:8]})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
