#!/usr/bin/env python3
"""Check upstream packages, and optionally weights, against stock/PINS.json.

Mismatches in the accelerator stack (flash_attn, transformer_engine) only produce warnings.

Usage:
    python -I stock/check_pins.py [--quiet] [--weights <dir> [--variant V]]
"""

import argparse
import importlib.metadata as md
import json
import os
import re
import shlex
import stat
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))


def _version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def check(pins):
    """Compare each pinned upstream package to its install metadata and return (bad, detail)."""
    bad, detail = [], {}
    for name, pin in pins.items():
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            bad.append(f"{name}: not installed (expected {pin['repo']} @ {pin['commit']})")
            detail[name] = {
                "version": None,
                "commit": None,
                "archive_url": None,
                "pinned": False,
                "source": "not installed",
            }
            continue
        raw = dist.read_text("direct_url.json")
        info = json.loads(raw) if raw else {}
        commit = (info.get("vcs_info") or {}).get("commit_id")
        archive_url = info.get("url") if info.get("archive_info") is not None else None
        from_our_archive = bool(archive_url and os.path.basename(archive_url) == os.path.basename(pin["archive"]))
        pinned = bool(commit == pin["commit"] or from_our_archive)
        how = (
            f"commit {commit}"
            if commit
            else (
                f"archive {os.path.basename(archive_url.split('?')[0])}"  # A query can hold an access token.
                if archive_url
                else "a source other than git or an archive"
            )
        )
        detail[name] = {
            "version": dist.version,
            "commit": commit,
            "archive_url": archive_url,
            "pinned": pinned,
            "source": how,
        }
        if not pinned:
            bad.append(
                f"{name} {dist.version}: installed from {how}; reinstall it from {pin['repo']} @ "
                f"{pin['commit']} (or {pin['archive']})"
            )
    return bad, detail


def stack(pins_all):
    """Compare flash_attn and transformer_engine to the `accel` stack pins.

    Any installed xformers is reported as drift.
    """
    fa, te, xf = _version("flash_attn"), _version("transformer_engine"), _version("xformers")
    acc = pins_all["stacks"]["accel"]
    detail = {"flash_attn": fa, "transformer_engine": te, "xformers": xf}
    drift = []
    if xf is not None:
        drift.append(f"xformers {xf} is installed, so esm may use it. The tested setup does not include it.")
    if fa == acc["flash_attn"] and te == acc["transformer_engine"]:
        return "accel", detail, drift
    drift.append(
        f"found flash_attn={fa} transformer_engine={te}, but the tested versions are flash_attn {acc['flash_attn']} "
        f"and transformer_engine {acc['transformer_engine']} (listed in environment/requirements.lock)"
    )
    return None, detail, drift


ACCEL_IMPORTS = {
    "flash_attn": (
        "flash_attn",
        "flash_attn.flash_attn_interface",
        "flash_attn.bert_padding",
        "flash_attn.ops.triton.rotary",
    ),
    "transformer_engine": ("transformer_engine", "transformer_engine.pytorch"),
}
_PROBE = r"""
import importlib, json, sys
mods = json.loads(sys.argv[1])
out = {}
try:
    import torch
    out["torch"] = {"ok": True, "version": torch.__version__, "cuda": torch.version.cuda}
except Exception as e:
    out["torch"] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
for m in mods:
    try:
        mod = importlib.import_module(m)
        out[m] = {"ok": True, "version": getattr(mod, "__version__", None), "file": getattr(mod, "__file__", None)}
    except Exception as e:
        out[m] = {"ok": False, "error": ("%s: %s" % (type(e).__name__, e))[:400]}
print("PROBE " + json.dumps(out))
"""


def import_probe(name, pins_all, python=None, timeout=900, runner=None):
    """Import the stack's accelerator modules after torch in a fresh `python -I` process.

    Returns (bad, drift, detail). Only a failed torch import or a subprocess that prints no results
    counts as `bad`.
    """
    st = pins_all["stacks"][name]
    want = {a: st.get(a) for a in ACCEL_IMPORTS}
    mods = [m for a, ms in ACCEL_IMPORTS.items() if want[a] for m in ms]
    if not mods:
        return [], [], {"stack": name, "modules": {}, "note": "no GPU libraries to check"}
    cmd = [python or sys.executable, "-I", "-c", _PROBE, json.dumps(mods)]
    if runner is None:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, out, err = r.returncode, r.stdout, r.stderr
    else:
        rc, out, err = runner(cmd)
    line = next((l for l in out.splitlines() if l.startswith("PROBE ")), None)
    if line is None:
        return (
            [f"the import check did not finish (exit code {rc}): {(err or out).strip()[-300:]}"],
            [],
            {"stack": name, "modules": {}, "rc": rc},
        )
    res = json.loads(line[len("PROBE ") :])
    bad, drift = [], []
    if not (res.get("torch") or {}).get("ok"):
        bad.append(f"torch cannot be imported: {(res.get('torch') or {}).get('error')}")
    for m in mods:
        d = res.get(m) or {"ok": False, "error": "not reported"}
        if not d.get("ok"):
            drift.append(f"{m} cannot be imported ({d.get('error')}). Optimizations that need it cannot run.")
    for accel, ver in want.items():
        if not ver:
            continue
        got = (res.get(accel) or {}).get("version")
        if got is not None and str(got).split("+")[0] != str(ver).split("+")[0]:
            drift.append(f"{accel}: found version {got}, but the tested version is {ver}")
    return bad, drift, {"stack": name, "modules": res, "rc": rc}


def names_one_file(path):
    """Return whether the path resolves to the same file in every process."""
    done, todo = "/", list(Path(path).absolute().parts)
    if re.search(r"\$[\w{]", "/".join(todo)):
        return False
    while todo:
        step = os.path.normpath(os.path.join(done, todo.pop(0)))
        if step.strip("/") == "proc":
            return False
        try:
            if stat.S_ISLNK(os.lstat(step).st_mode):
                todo[:0] = Path(os.readlink(step)).parts
            else:
                done = step
        except OSError:
            return False
    return True


def weights(pins_all, root, variant=None, with_ref=False):
    import hashlib

    bad, n = [], 0
    for v, V in pins_all["variants"].items():
        if variant and v != variant:
            continue
        repo = V["hf_repo"]
        W = pins_all["weights"][repo]
        snap = os.path.join(root, "hf", "hub", "models--" + repo.replace("/", "--"), "snapshots", W["snapshot_commit"])
        ref = Path(snap).parents[1] / "refs" / "main"
        if with_ref and not (ref.is_file() and ref.read_bytes() == W["snapshot_commit"].encode()):
            bad.append(
                f"{repo}: {ref} does not point to the expected snapshot, so those weights would not be "
                "loaded offline. To update it for everyone who uses this cache, delete that file if it exists, "
                f"and run: run.sh install --weights {shlex.quote(root)} --variant {v}"
            )
        for p in ref, *(Path(snap, f) for f in W["weights_files"]):
            if os.path.exists(p) and not names_one_file(p):
                bad.append(
                    f"{repo}: the path {str(p)!a} is ambiguous. Use a regular copy of the file, at a path with no '$'."
                )
                break
        for f in sorted(os.listdir(snap)) if os.path.isdir(snap) else ():
            harmless = f.startswith(".") or f.endswith((".bak", ".fasta", ".log", ".md", ".pdf", ".png", ".sha256"))
            if f not in {name.split("/")[0] for name in W["files"]} and not harmless:
                bad.append(f"{repo}/{ascii(f)[1:-1]}: unexpected file. Move it out of {snap}")
        for f in W["weights_files"]:
            want = W["files"][f]["sha256"]
            p = os.path.join(snap, f)
            if not os.path.exists(p):
                bad.append(f"{repo}/{f}: missing at {p}")
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for c in iter(lambda: fh.read(1 << 24), b""):
                    h.update(c)
            n += 1
            if h.hexdigest() != want:
                bad.append(f"{repo}/{f}: sha256 {h.hexdigest()[:16]}… does not match the expected {want[:16]}…")
    return bad, n


def other_cache(root):
    name = next((n for n in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") if n in os.environ), None)
    if name is None or os.path.realpath(os.environ[name]) == os.path.realpath(os.path.join(root, "hf", "hub")):
        return []
    return [
        (
            f"{name} is set, so the model would load from {os.environ[name]} instead of the verified weights. Unset "
            "it wherever you load the model."
        )
    ]


def main():
    pins_all = json.load(open(os.path.join(HERE, "PINS.json")))
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--weights", metavar="DIR")
    parser.add_argument("--variant", type=lambda name: name.lower().removeprefix("esmc_"), choices=pins_all["variants"])
    args = parser.parse_args()
    quiet, root = args.quiet, args.weights
    bad, detail = check(pins_all["upstream"])
    name, sdetail, drift = stack(pins_all)
    # Probe the `accel` imports even when installed versions differ from the pins.
    ibad, idrift, idetail = import_probe("accel", pins_all)
    bad += ibad
    drift += idrift
    if root is not None:
        wbad, n = weights(pins_all, root, args.variant, with_ref=True)
        bad += wbad
        drift += other_cache(root)
        if not quiet:
            print(
                f"weights {root}: {n} files match their checksums"
                if not wbad
                else f"weights {root}: {len(wbad)} problem(s) found"
            )
    if not quiet:
        for n, d in detail.items():
            if d["pinned"]:
                print(f"{n} {d['version']}: OK ({d['source']})")
        mods = (idetail or {}).get("modules") or {}
        imported = ",".join(m for m, d in mods.items() if m != "torch" and d.get("ok")) or "none"
        print(
            f"GPU libraries: flash_attn={sdetail['flash_attn']} transformer_engine={sdetail['transformer_engine']} "
            f"xformers={sdetail['xformers']} imported={imported}"
        )
    for d in drift:  # Drift is reported but does not change the exit code.
        print(f"check_pins: warning: {d}", file=sys.stderr)
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
