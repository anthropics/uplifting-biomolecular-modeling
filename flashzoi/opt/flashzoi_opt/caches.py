# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check that Hugging Face caches hold the same weights as FLASHZOI_WEIGHTS."""

import contextlib
import filecmp
import hashlib
import os
import sys
from pathlib import Path

from . import report, stack, weights

VARIABLES = "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"
# In order of preference.
CHECKPOINTS = "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"


def _readable(path: Path) -> bool:
    return os.path.isfile(path) and os.access(path, os.R_OK)


def _snapshots(cache: str, repo: str, revision: str) -> tuple:
    pinned = Path(weights.snapshot_file(os.path.expandvars(os.path.expanduser(cache)), repo, revision, ""))
    ref = pinned.parents[1] / "refs" / "main"
    main = pinned.parent / (os.fsdecode(ref.read_bytes()) if _readable(ref) else "main")
    return pinned, main if os.path.isdir(main) else pinned


def _same(theirs: Path, ours: Path) -> bool:
    """Compare file bytes, caching a match as an empty marker directory.

    Compare bytes, not names, because an overwritten blob keeps its name.
    """
    if not _readable(ours) or theirs.samefile(ours):
        return _readable(ours)
    files = [
        (os.path.realpath(path), (s := path.stat()).st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        for path in (theirs, ours)
    ]
    mark = Path(
        os.getenv("XDG_CACHE_HOME") or Path(os.getenv("HOME") or os.devnull, ".cache"),
        "flashzoi_opt",
        hashlib.sha256(ascii(files).encode()).hexdigest(),
    )
    if same := os.path.isdir(mark) or filecmp.cmp(theirs, ours, shallow=False):
        with contextlib.suppress(OSError):
            mark.mkdir(parents=True)
    return same


def _differs(theirs: Path, ours: Path) -> bool:
    found = [name for name in CHECKPOINTS if _readable(theirs / name)]
    return bool(found) and not all(
        _same(theirs / name, ours / name) for name in (weights.CONFIG_FILE, found[0]) if _readable(theirs / name)
    )


def _other_model(theirs: str, ours: str) -> str | None:
    for repo, pin in stack.read_pins()["weights"].items():
        if any(map(_differs, _snapshots(theirs, repo, pin["revision"]), _snapshots(ours, repo, pin["revision"]))):
            return repo
    return None


def main(home_cache: str | None = None) -> None:
    ours = os.environ["FLASHZOI_WEIGHTS"]
    if home_cache is None:
        for variable in filter(os.environ.get, VARIABLES):
            if repo := _other_model(os.environ[variable], ours):
                sys.exit(
                    f"{report.PREFIX} NOT ACTIVE: FLASHZOI_WEIGHTS ({ours}) and {variable} ({os.environ[variable]}) "
                    f"don't hold the same {repo}. Point both at the weights that you want."
                )
    elif repo := _other_model(home_cache, ours):
        report.emit(
            f"{report.PREFIX} WARNING: the weights load from FLASHZOI_WEIGHTS ({ours}), not from your "
            f"Hugging Face cache ({home_cache}), which holds a different {repo}. To use that cache "
            "instead, point FLASHZOI_WEIGHTS at it."
        )


def warn_without_config(ours: str) -> None:
    with contextlib.suppress(Exception):  # Ignore errors, since file errors are reported elsewhere.
        if (preset := os.getenv("HF_HUB_CACHE")) is not None:
            if repo := _other_model(preset, ours):
                report.emit(
                    f"{report.PREFIX} WARNING: the weights load from HF_HUB_CACHE ({preset}), not from "
                    f"FLASHZOI_WEIGHTS ({ours}), which doesn't hold the same {repo}. To use FLASHZOI_WEIGHTS "
                    "instead, unset HF_HUB_CACHE."
                )
        elif (
            home_cache := os.getenv("HUGGINGFACE_HUB_CACHE")
            or os.getenv("HF_HOME")
            and os.path.join(os.environ["HF_HOME"], "hub")
        ):
            main(home_cache)


if __name__ == "__main__":
    main(*sys.argv[1:])
