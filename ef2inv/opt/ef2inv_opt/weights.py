"""Download the pinned weight snapshots into DIR, used as HF_HOME, and verify them.

    python -m ef2inv_opt.weights DIR
"""

from __future__ import annotations

import atexit
import importlib.util
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from .cli import _model_opt, _pins


def check_pins_module(model_opt=None):
    path = os.path.join(model_opt or _model_opt(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("ef2inv_stock_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def upstream_fetch(hub_dir):
    """Return fetch(repo_id, commit), which downloads a snapshot into `hub_dir`."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip() not in ("", "0"):
        print(
            f"[ef2inv-opt install] ignoring HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']} in "
            "order to download the weights"
        )
    atexit.register(shutil.rmtree, scratch := tempfile.mkdtemp(prefix="ef2inv-download-"), ignore_errors=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    token = Path(os.path.expanduser(os.environ.get("HF_TOKEN_PATH", os.path.join(os.path.dirname(hub_dir), "token"))))
    # The kit's setup steps point HF_TOKEN_PATH at the default login, which isn't meant for a mirror.
    default = Path(os.path.expanduser("~/.cache/huggingface/token"))
    if "HF_TOKEN_PATH" not in os.environ or (token == default and os.environ.get("HF_ENDPOINT")):
        os.environ["HF_TOKEN_PATH"] = os.path.join(scratch, "token")
        if os.path.lexists(token):
            print(
                f"[ef2inv-opt install] NOTE the download doesn't use {token} as your Hugging Face login. If you "
                "need a login, set HF_TOKEN",
                file=sys.stderr,
            )
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download  # Import after setting HF_HUB_OFFLINE, which is read at import.

    def fetch(repo_id, commit):
        return snapshot_download(repo_id=repo_id, revision=commit, cache_dir=hub_dir)

    return fetch


def complete(snapshot, rec):
    return all(
        os.path.isfile(os.path.join(snapshot, rel)) and os.path.getsize(os.path.join(snapshot, rel)) == fr["size_bytes"]
        for rel, fr in rec["files"].items()
    )


def point_refs_main(cp, hf_home, repo, commit):
    """Point refs/main at the pinned commit, so that it loads offline by repo ID."""
    ref = os.path.join(cp.repo_dir(hf_home, repo), "refs", "main")
    have = open(ref, encoding="utf-8").read() if os.path.isfile(ref) else None
    if have == commit:
        return
    os.makedirs(os.path.dirname(ref), exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(ref)) as new:  # Never leave the ref half written.
        with open(os.path.join(new, "main"), "w", encoding="utf-8") as fh:
            fh.write(commit)
        os.replace(fh.name, ref)
    print(
        f"  {repo}: refs/main {'was ' + cp.plain(have[:12]) + ', now' if have else 'set to'} {commit[:12]} (the "
        "revision that is loaded offline)"
    )


def fetch(dir_, fetcher=None, cp=None, table=None):
    """Fetch missing snapshots, verify every file's hash, and return an exit code."""
    cp = cp or check_pins_module()
    table = table or _pins(_model_opt())["weights"]
    if cp.unsteady(os.path.join(dir_, "hub")):
        sys.exit(
            f"[ef2inv-opt install] WEIGHTS FAILED: {dir_}/hub could point to a different folder in a later run. Use a "
            "path without links or '..'"
        )
    if cp.plain(real := os.path.realpath(dir_)) != real:
        sys.exit(
            f"[ef2inv-opt install] WEIGHTS FAILED: the path {real!r} contains a control character. Rename that folder"
        )
    dir_ = os.path.realpath(dir_)
    hub = os.path.join(dir_, "hub")
    os.makedirs(hub, exist_ok=True)
    os.environ["HF_HOME"] = dir_
    os.environ.pop("ESMCFOLD_CCD_PATH", None)  # Limit the weights check to files under `dir_`.
    n_files = sum(len(rec["files"]) for rec in table.values())
    gib = sum(fr["size_bytes"] for rec in table.values() for fr in rec["files"].values()) / 2**30
    print(
        f'[ef2inv-opt install] installing weights in {dir_} (HF_HOME): {len(table)} repositories, '
        f'{n_files} files, {gib:.1f} GiB'
    )
    for repo, rec in table.items():
        snap = cp.snapshot_dir(dir_, repo, rec)
        if complete(snap, rec):
            print(f"  already downloaded: {repo}@{rec['snapshot_commit'][:12]} ({len(rec['files'])} files)")
            continue
        size = sum(fr["size_bytes"] for fr in rec["files"].values()) / 2**30
        print(
            f"  fetching {repo}@{rec['snapshot_commit'][:12]} ({len(rec['files'])} files, {size:.2f} GiB)", flush=True
        )
        fetcher = fetcher or upstream_fetch(hub)
        try:
            fetcher(repo, rec["snapshot_commit"])
        except Exception as e:
            print(f"  FAILED fetching {repo}@{rec['snapshot_commit'][:12]}: {type(e).__name__}: {e}", file=sys.stderr)
    for repo, rec in table.items():
        if os.path.isdir(cp.snapshot_dir(dir_, repo, rec)):
            point_refs_main(cp, dir_, repo, rec["snapshot_commit"])
    # Run the check from `hub` so it ignores model folders in the caller's directory.
    here = os.getcwd()
    os.chdir(hub)
    try:
        fails, _status, census, lines = cp.weights_gate(table, dir_, hash_files=True)
    finally:
        os.chdir(here)
    for line in lines:
        print("  " + line)
    off = {repo: c for repo, c in census.items() if c["word"] != "pinned"}
    if fails or off:
        for repo, c in off.items():
            print(
                f"[ef2inv-opt install] REFUSED {repo}: {c['word']}"
                + (f" — {cp.plain('; '.join(c['differs']))}" if c["differs"] else "")
                + (f" — missing {cp.plain(', '.join(c['missing']))}" if c["missing"] else ""),
                file=sys.stderr,
            )
        print(
            f"[ef2inv-opt install] WEIGHTS FAILED: {len(off)}/{len(table)} repositories in {dir_} are incomplete or "
            "don't match stock/PINS.json. The files were left in place",
            file=sys.stderr,
        )
        return 1
    print(
        f'[ef2inv-opt install] WEIGHTS OK: {len(table)}/{len(table)} snapshots, {n_files} files verified in {dir_}. '
        f'To use them, run: export HF_HOME={shlex.quote(dir_)}'
    )
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m ef2inv_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return 2
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
