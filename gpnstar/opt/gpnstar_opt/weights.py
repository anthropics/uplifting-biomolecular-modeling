"""Download a pinned GPN-Star snapshot into an HF_HOME and verify its checksums.

    python -m gpnstar_opt.weights DIR [--model KEY|REPO]
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Optional

from . import registry
from .report import verbose
from .stack import sha256_of

PREFIX = "[gpnstar-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
OFFLINE_SWITCHES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
NO_TOKEN = "/proc/no-token"  # A path that nobody can create.


def say(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")
    sys.stderr.flush()


def stage(hf_home: str, key: str, download=None) -> str:
    """Return the snapshot directory of `key`, downloading missing pinned files."""
    ck, snap = registry.checkpoint(key), registry.snapshot_dir(key, hf_home)
    missing = [rel for rel in ck["files"] if not os.path.isfile(os.path.join(snap, rel))]
    if missing or not ck["files"]:
        say(f"Downloading {ck['repo']} (revision {ck['rev'][:12]}) to {hf_home}/hub")
        fetch(os.path.realpath(hf_home), ck, missing or None, download)
    write_ref(Path(snap).parents[1], ck)
    return snap


def fetch(hf_home: str, ck: dict, files: Optional[list], download=None) -> None:
    os.makedirs(os.path.join(hf_home, "hub"), exist_ok=True)
    for k in OFFLINE_SWITCHES:
        os.environ.pop(k, None)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # The kit's setup steps point HF_TOKEN_PATH at the default login, which isn't meant for a mirror.
    default = Path(os.path.expanduser("~/.cache/huggingface/token"))
    if os.environ.get("HF_ENDPOINT") and Path(os.path.expanduser(os.environ.get("HF_TOKEN_PATH", ""))) == default:
        os.environ["HF_TOKEN_PATH"] = NO_TOKEN
        if os.path.exists(default):
            say("NOTE: this download doesn't use your saved Hugging Face login. If you need a login, set HF_TOKEN.")
    os.environ.setdefault("HF_TOKEN_PATH", NO_TOKEN)  # Don't read a login from the weights folder.
    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_CACHE"] = os.path.join(hf_home, "hub")
    if download is None:
        from huggingface_hub import snapshot_download as download
    download(ck["repo"], revision=ck["rev"], allow_patterns=files, cache_dir=os.path.join(hf_home, "hub"))


def write_ref(repo_dir: Path, ck: dict) -> None:
    p = repo_dir / "refs" / "main"
    try:
        if p.is_file() and p.read_bytes() == ck["rev"].encode():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=p.parent) as new:  # Never leave the ref half written.
            with open(os.path.join(new, "main"), "w", encoding="utf-8") as fh:
                fh.write(ck["rev"])
            os.replace(fh.name, p)
        say(f"Set the default revision to {ck['rev']} in {p}")
    except OSError as e:
        say(
            f"WARNING model={ck['key']}: could not write refs/main ({e.strerror or e}), so the repository ID may not "
            "load this revision. Load the model by its snapshot path instead."
        )


def listing(snap: str) -> dict:
    out = {}
    for root, _dirs, files in os.walk(snap):
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, snap).replace(os.sep, "/")
            out[rel] = {"sha256": sha256_of(p), "bytes": os.path.getsize(p)}
    return dict(sorted(out.items()))


def check(snap: str, key: str) -> int:
    ck = registry.checkpoint(key)
    have = listing(snap)
    if verbose() or not ck["files"]:
        for rel, ent in have.items():
            say(f"CHECKSUM model={key} file={rel} sha256={ent['sha256']} bytes={ent['bytes']}")
    if not ck["files"]:
        say(
            f"FAIL model={key}: the files were downloaded but not verified, because stock/PINS.json has no checksums "
            f"for {key} at revision {ck['rev'][:12]}. To accept these files, add the checksums above to its weights "
            "section and run this command again."
        )
        return EXIT_FAIL
    bad = (
        ["the directory contains a JSON file other than config.json, or cannot be read"]
        if registry.has_other_settings(snap)
        else []
    )
    for rel, ent in ck["files"].items():
        h = have.get(rel)
        if h is None:
            bad.append(f"{rel}: not found")
        elif ent.get("sha256") and h["sha256"] != ent["sha256"]:
            bad.append(f"{rel}: sha256 is {h['sha256'][:12]}, expected {ent['sha256'][:12]}")
        elif ent.get("bytes") is not None and int(ent["bytes"]) != h["bytes"]:
            bad.append(f"{rel}: {h['bytes']} bytes, expected {ent['bytes']}")
    if bad:
        say(f"FAIL model={key} snapshot={snap}: " + "; ".join(bad) + " (no files were deleted; try an empty folder)")
        return EXIT_FAIL
    if registry.has_other_default(snap):
        say(
            f"WARNING model={key}: in this cache, the repository ID may refer to a different revision than the one "
            f"verified. Load the model from {snap} instead."
        )
    say(
        f"OK model={key} files={len(ck['files'])} snapshot={snap} (set "
        f"HF_HOME={shlex.quote(str(Path(snap).parents[3]))} to use these weights)"
    )
    return EXIT_OK


def main(argv=None, download=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m gpnstar_opt.weights", description="Download GPN-Star weights and verify their checksums."
    )
    ap.add_argument("dir", help="directory to download to (use it as HF_HOME afterward)")
    ap.add_argument("--model", default=None, help=f"model name or repository ID (default: {registry.PRIMARY})")
    a = ap.parse_args(argv)
    key = registry.resolve(a.model)
    if key is None:
        say(f"Unknown model {a.model!r}. Choose from: {', '.join(registry.keys())}")
        return EXIT_USAGE
    hf_home = str(Path(a.dir).absolute())  # os.path.abspath would wrongly collapse '..' after a symlink.
    if re.search(r"\$[\w{]", hf_home):  # huggingface_hub expands environment variables in HF_HOME.
        say(f"FAIL model={key}: {ascii(hf_home)} contains '$', which is not supported. Choose another directory.")
        return EXIT_FAIL
    try:
        snap = stage(hf_home, key, download=download)
    except Exception as e:  # noqa: BLE001
        say(f"FAIL model={key}: could not download or save the weights: {type(e).__name__}: {e}")
        return EXIT_FAIL
    return check(snap, key)


if __name__ == "__main__":
    sys.exit(main())
