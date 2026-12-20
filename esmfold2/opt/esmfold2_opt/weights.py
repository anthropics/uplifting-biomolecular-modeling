"""Download the pinned ESMFold2 weights into a Hugging Face cache and verify their sha256.

Usage:
    python -m esmfold2_opt.weights DIR
"""

from __future__ import annotations

import atexit
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

PREFIX = "[esmfold2-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
REF_NAME = "main"  # Offline from_pretrained resolves revision main, so refs/main must point at the pinned commit.


def repo_dir(hf_home: str, repo: str) -> str:
    return os.path.join(hf_home, "hub", "models--" + repo.replace("/", "--"))


def pinned_files(pins: dict) -> List[Tuple[str, str, str, int]]:
    """Return (repo, commit, name, size_bytes) for each pinned weight file."""
    out = []
    for repo in sorted(pins["weights"]):
        w = pins["weights"][repo]
        for name in sorted(w["files"]):
            out.append((repo, w["snapshot_commit"], name, int(w["files"][name]["size_bytes"])))
    return out


def upstream_fetch(hf_home: str) -> Callable[[str, str, str], str]:
    """Return a function that downloads one file at its pinned commit.

    Clears the offline variables first, as huggingface_hub reads them on import.
    """
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(var, None)
    os.environ["HF_HOME"] = hf_home
    atexit.register(shutil.rmtree, scratch := tempfile.mkdtemp(prefix="esmfold2-download-"), ignore_errors=True)
    token = Path(os.path.expanduser(os.environ.get("HF_TOKEN_PATH", os.path.join(hf_home, "token"))))
    caches = [os.path.expanduser(d) for d in ("~/.cache", os.environ.get("XDG_CACHE_HOME")) if d]
    # The kit's setup steps point HF_TOKEN_PATH at the default login, so treat that as unset.
    if "HF_TOKEN_PATH" not in os.environ or token in [Path(d, "huggingface", "token") for d in caches]:
        os.environ["HF_TOKEN_PATH"] = os.path.join(scratch, "token")
        if os.path.lexists(token):
            print(
                f"{PREFIX} NOTE the download doesn't use {token} as your Hugging Face login. If you "
                "need a login, set HF_TOKEN",
                file=sys.stderr,
            )
    from huggingface_hub import hf_hub_download

    cache = os.path.join(hf_home, "hub")
    return lambda repo, commit, name: hf_hub_download(repo_id=repo, filename=name, revision=commit, cache_dir=cache)


def read_ref(hf_home: str, repo: str) -> Optional[str]:
    path = os.path.join(repo_dir(hf_home, repo), "refs", REF_NAME)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="surrogateescape") as fh:
        return fh.read()


def point_ref(hf_home: str, repo: str, commit: str) -> Optional[str]:
    prev = read_ref(hf_home, repo)
    if prev != commit:
        ref = os.path.join(repo_dir(hf_home, repo), "refs", REF_NAME)
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(ref)) as new:  # Never leave the ref half written.
            with open(os.path.join(new, REF_NAME), "w", encoding="utf-8") as fh:
                fh.write(commit)
            os.replace(fh.name, ref)
    return prev


def unverified(hf_home: str, repo: str, pin: dict) -> List[str]:
    """Return messages about unexpected entries in the cache of `repo`."""
    from opt_core import weights_folder

    folder, commit = repo_dir("", repo), pin["snapshot_commit"]
    top = os.path.join(hf_home, folder)
    strays = [] if "model.safetensors" in pin["files"] else [f"snapshots/{commit}/model.safetensors"]
    found = [
        f"{folder}/{rel} is not part of the expected weights. Delete it unless it is your own"
        for rel in strays
        if os.path.exists(f"{top}/{rel}")
    ]
    if read_ref(hf_home, repo) not in (None, commit):
        found.append(f"{folder}/refs/{REF_NAME} does not point to the expected snapshot. Run install again")
    looked_for = {f"refs/{REF_NAME}", *strays, *(f"snapshots/{commit}/{name}" for name in pin["files"])}
    return found + [
        f"{folder}/{rel} cannot be verified because a symlink on its path is broken or points "
        "through /proc. Delete that link"
        for rel in sorted(looked_for)
        if weights_folder.can_change(f"{top}/{rel}")
    ]


def newer_snapshot(hf_home: str, repo: str) -> Optional[str]:
    """Return the snapshot folder for `repo` if its config.json uses the esm 3.4+ format."""
    try:
        with open(os.path.join(repo_dir(hf_home, repo), "refs", REF_NAME), encoding="utf-8") as fh:
            there = os.path.join(repo_dir(hf_home, repo), "snapshots", fh.read())
        with open(os.path.join(there, "config.json"), "rb") as fh:
            text = fh.read()
    except (OSError, ValueError):
        return None
    return (
        there
        if b'"EsmcForMaskedLM"' in text or (b'"pairwise_hidden_size"' in text and b'"d_pair"' not in text)
        else None
    )


def _plain(text) -> str:
    """Replace unprintable characters with "?" before printing."""
    return "".join(c if c.isprintable() else "?" for c in str(text))


def install_weights(
    hf_home: str, fetch: Optional[Callable[[str, str, str], str]] = None, pins: Optional[dict] = None, log=print
) -> int:
    from . import stack

    pins = stack.pins() if pins is None else pins
    from opt_core import weights_folder

    hf_home = weights_folder.for_install(
        PREFIX, hf_home, [rel for _repo, rel, _size in stack.pinned_weight_files(pins, None)], hub=True
    )
    files = pinned_files(pins)
    total = sum(size for *_, size in files)
    log(
        f"{PREFIX} weights: installing {len(files)} files from {len(pins['weights'])} repositories ({total / 1e9:.1f} "
        f"GB) into HF_HOME={hf_home}, checked against stock/PINS.json"
    )
    fetch = fetch or upstream_fetch(hf_home)
    failed: List[str] = []
    for repo, commit, name, size in files:
        dest = os.path.join(repo_dir(hf_home, repo), "snapshots", commit, name)
        if os.path.isfile(dest):
            log(f"{PREFIX}   present  {repo}@{commit[:12]} {name}")
            continue
        log(f"{PREFIX}   fetching {repo}@{commit[:12]} {name} ({size / 1e6:.0f} MB)")
        try:
            fetch(repo, commit, name)
        except Exception as e:
            failed.append(f"{repo} {name}: download failed ({type(e).__name__}: {e})")
            log(f"{PREFIX}   FAILED   {repo} {name}: {type(e).__name__}: {_plain(e)}")
    for repo in sorted(pins["weights"]):
        commit = pins["weights"][repo]["snapshot_commit"]
        prev = point_ref(hf_home, repo, commit)
        if prev != commit:
            log(
                f"{PREFIX}   set refs/{REF_NAME} of {repo} to {commit[:12]}"
                + (f" (was {prev[:12].encode('unicode_escape').decode()})" if prev else "")
            )
    absent, unknown = stack.weight_files_check(hf_home, pins, None, afresh=True)
    for line in failed + [f"not found: {a}" for a in absent] + [f"failed verification: {u}" for u in unknown]:
        log(f"{PREFIX} WEIGHTS {_plain(line)}")
    if failed or absent or unknown:
        log(
            f"{PREFIX} WEIGHTS FAILED: {len(absent)} not found, {len(unknown)} failed verification, out "
            f"of {len(files)} files under {hf_home}. {len(failed)} download(s) failed. No files were "
            f"deleted (exit {EXIT_FAIL})"
        )
        return EXIT_FAIL
    log(
        f"{PREFIX} WEIGHTS OK: {len(files)}/{len(files)} files under {hf_home} match the sha256 checksums in "
        f"stock/PINS.json. Before pred, check or warm, run: export HF_HOME={shlex.quote(hf_home)} "
        "HF_TOKEN_PATH=~/.cache/huggingface/token"
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m esmfold2_opt.weights DIR   (run.sh install --weights DIR; DIR: the HF_HOME "
            "directory to install into)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return install_weights(argv[0])


if __name__ == "__main__":
    sys.exit(main())
