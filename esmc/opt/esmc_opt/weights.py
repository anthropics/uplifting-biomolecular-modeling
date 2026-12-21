"""Download ESM C weights and verify their pinned sha256 hashes.

Usage:
    python -m esmc_opt.weights DIR VARIANT
"""

from __future__ import annotations

import hashlib
import os
import shlex
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .kits import failure_mark

PREFIX = "[esmc-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
HF_SUBDIR = "hf"  # Hugging Face cache under the weights root, as check_pins.py expects.


def hf_home_of(root: str) -> str:
    return os.path.join(os.path.abspath(root), HF_SUBDIR)


def snapshot_path(root: str, repo: str, commit: str) -> str:
    """Return the hub cache's snapshot directory for `repo` at `commit`."""
    return os.path.join(hf_home_of(root), "hub", "models--" + repo.replace("/", "--"), "snapshots", commit)


def is_expected(file, pin: dict) -> bool:
    size = os.fstat(file.fileno()).st_size
    return size == pin["size_bytes"] and (
        not file.name.endswith(".json")
        or hashlib.sha1(b"blob %d\0" % size + os.pread(file.fileno(), size, 0)).hexdigest() == pin["blob_oid"]
    )


def download_into(snapshot: Path, repo_id: str, name: str, pin: dict) -> Path:
    """Download the file `name` if it is missing from `snapshot`."""
    from huggingface_hub import hf_hub_download  # Import after setting HF_HOME, which is read at import.

    if not (file := snapshot / name).exists():
        hf_hub_download(repo_id, name, revision=snapshot.name, cache_dir=snapshot.parents[2])
        with open(file, "rb") as fetched:
            expected = is_expected(fetched, pin)
        if not expected:
            stored = os.path.realpath(file)
            file.unlink()
            raise OSError(f"{name} is not the expected file. Move {stored!a} elsewhere")
    return snapshot


def guard_login(hf_home: str, say) -> None:
    """Ignore the stored Hugging Face token unless HF_TOKEN_PATH is set."""
    token = os.path.join(hf_home, "token")
    if "HF_TOKEN_PATH" not in os.environ:
        os.environ["HF_TOKEN_PATH"] = os.devnull
        if os.path.lexists(token):
            say(
                f"WARNING: ignoring the Hugging Face token in {token!a}. To log in, set HF_TOKEN. "
                "If you did not put that file there, use this HF_HOME only offline."
            )


def fetch(
    root: str,
    variant: str,
    pins: Optional[dict] = None,
    route: Optional[Callable[[str], str]] = None,
    checker: Optional[Callable[[dict, str, str], Tuple[List[str], int]]] = None,
    out=None,
) -> int:
    """Fetch missing weight files for `variant`, check hashes and return an exit code."""
    out = out or sys.stdout
    say = lambda s: print(f"{PREFIX} {s}", file=out, flush=True)
    if pins is None:
        from . import stack

        pins = stack.pins()
    variants = {k: v for k, v in pins.get("variants", {}).items() if isinstance(v, dict) and "hf_repo" in v}
    if variant not in variants:
        say(f"Unknown variant '{variant}'. Choose one of {'|'.join(variants)}.")
        return EXIT_USAGE
    repo = variants[variant]["hf_repo"]
    w = pins["weights"][repo]
    commit, files, total = w["snapshot_commit"], list(w["weights_files"]), int(w.get("total_weights_bytes", 0))
    root = os.path.abspath(root)
    hf_home = hf_home_of(root)
    snap = snapshot_path(root, repo, commit)
    os.makedirs(hf_home, exist_ok=True)
    guard_login(hf_home, say)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    present = [f for f in files if os.path.isfile(os.path.join(snap, f))]
    say(
        f"{repo} @ {commit[:12]} ({variant}): {len(present)}/{len(files)} weight files present under {snap}"
        + ("" if len(present) == len(files) else f". Downloading to {hf_home} ({total / 1e9:.1f} GB in total).")
    )
    if len(present) < len(files):
        want = os.path.realpath(os.path.join(hf_home, "hub"))
        cache = os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE"))
        if (
            route is None
            and cache is not None
            and (cache := os.path.realpath(os.path.expandvars(os.path.expanduser(cache)))) != want
        ):
            say(
                f"FAILED: the Hugging Face cache is {cache}, but should be {want}. "
                "Unset HF_HUB_CACHE and HUGGINGFACE_HUB_CACHE, both here and wherever you load the model."
            )
            return EXIT_FAIL
        os.environ["HF_HOME"] = hf_home
        names = [name for name in w["files"] if name.endswith((".json", ".safetensors"))]
        # Download weight files last, since their presence marks the download as complete.
        names.sort(key=lambda name: name in files)
        route = route or (lambda repo: [download_into(Path(snap), repo, name, w["files"][name]) for name in names][-1])
        t0 = time.time()
        try:
            got = route(repo)
        except Exception as e:
            say(
                f"FAILED to download {repo}: {type(e).__name__}: {e}. Complete files were kept in {hf_home}/hub. Run "
                "this command again to get the rest."
            )
            return EXIT_FAIL
        say(f"The downloader returned {got} ({time.time() - t0:.0f} s)")
        if os.path.realpath(str(got)) != os.path.realpath(snap):
            say(
                f"FAILED: {repo} resolved to {os.path.basename(str(got))}, not the expected snapshot {commit}. "
                "The downloaded files were kept, but they are not the tested weights."
            )
            return EXIT_FAIL
    if checker is None:
        from . import stack

        checker = stack._check_pins_module().weights
    t0 = time.time()
    bad, n = checker(pins, root, variant)
    secs = time.time() - t0
    for line in bad:
        say(line)
    for name in files:
        with suppress(OSError):
            mark = failure_mark(os.path.join(snap, name))
            if any(line.startswith(f"{repo}/{name}: sha256") for line in bad):
                say(f"To download {name} again, move {os.path.realpath(os.path.join(snap, name))!a} elsewhere.")
                mark.mkdir(parents=True, exist_ok=True)
            else:
                mark.rmdir()
    if bad or n != len(files):
        say(
            f"REFUSED: found {len(bad)} problem(s) while checking the {len(files)} weight files of {repo} under "
            f"{root}. Nothing was deleted. Move the files listed above elsewhere, then run this command again."
        )
        return EXIT_FAIL
    ref = Path(snap).parents[1] / "refs" / "main"
    was = ref.read_text() if ref.is_file() else None
    if was not in (None, commit) and len(present) == len(files):  # Overwrite refs/main only after a download.
        say(
            f"FAILED: {ref} does not point to the expected snapshot, so those weights would not be loaded offline. To "
            "update it for everyone who uses this cache, delete that file and run this command again."
        )
        return EXIT_FAIL
    if was != commit:
        try:
            name_main(ref.parents[1], commit)
        except OSError as e:
            say(
                f"FAILED: could not write {commit} to {ref}: {e}. This file is needed to load the model offline. Make "
                "it and its directory writable, then run this command again."
            )
            return EXIT_FAIL
        say(f"{ref} now points to the expected snapshot" + (f" (was {was[:12]!a})" if was else ""))
    say(
        f"WEIGHTS OK: {n}/{len(files)} weight files of {repo} @ {commit[:12]} under {root} match their checksums "
        f"({secs:.0f} s). To use them, run: export HF_HOME={shlex.quote(hf_home)} HF_HUB_OFFLINE=1"
    )
    from . import stack

    for line in stack._check_pins_module().other_cache(root):
        say(f"WARNING: {line}")
    return EXIT_OK


def name_main(repo: Path, commit: str) -> None:
    """Atomically write `commit` to refs/main under `repo`."""
    ref = repo / "refs" / "main"
    if ref.exists() and not os.access(ref, os.W_OK):
        raise PermissionError("it is read-only")
    ref.parent.mkdir(exist_ok=True)
    part = ref.with_name(f"{uuid.uuid4().hex}.tmp")
    try:
        with open(part, "wb") as file:
            file.write(commit.encode())
            with suppress(OSError):  # Keep refs/main readable.
                os.fchmod(file.fileno(), (ref if ref.exists() else part).stat().st_mode & 0o666 | 0o444)
        os.replace(part, ref)
    finally:
        with suppress(OSError):
            part.unlink()


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0].startswith("-") or argv[1].startswith("-"):
        print(
            "usage: python -m esmc_opt.weights DIR VARIANT\n"
            "Download the weights for VARIANT (300m, 600m or 6b) to DIR/hf and verify their checksums.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return fetch(argv[0], argv[1])


if __name__ == "__main__":
    sys.exit(main())
