"""Locate the Protenix checkpoint and check its hash against the pinned one."""

from __future__ import annotations

import os

from . import _core  # noqa: F401
from . import digest_memo

CHECKPOINT_NAME = "protenix-v2"  # Name of the pinned Protenix checkpoint.
CHECKPOINT_RELPATH = os.path.join("checkpoint", f"{CHECKPOINT_NAME}.pt")


from ._autoload import ENV_CACHE_DIR as CACHE_DIR_ENV


def cache_dir() -> str:
    return os.environ.get(CACHE_DIR_ENV) or os.path.join(os.path.expanduser("~"), ".cache", "protenix_opt")


def checkpoint_info(
    root_dir: str | None = None, hash_it: bool = True, refresh: bool = False, memo_dir: str | None = None
) -> dict:
    """Return the checkpoint's path, size and SHA-256, caching the hash on disk."""
    root = root_dir if root_dir is not None else os.environ.get("PROTENIX_ROOT_DIR")
    if not root:
        return {"path": None, "present": False, "reason": "PROTENIX_ROOT_DIR is not set"}
    path = os.path.join(root, CHECKPOINT_RELPATH)
    if not os.path.isfile(path):
        return {"path": path, "present": False, "reason": "file not found"}
    info: dict = {"path": path, "present": True, "bytes": os.path.getsize(path)}
    if hash_it:
        mdir = memo_dir or cache_dir()
        try:
            info["sha256"], info["digest_cached_utc"] = digest_memo.digest(path, mdir, refresh=refresh)
        except OSError as e:
            try:
                # If the cache is unusable, hash directly and note why.
                info["sha256"], info["digest_cached_utc"] = digest_memo.sha256_file(digest_memo.real_path(path)), None
                info["memo_note"] = (
                    f"cannot write the checksum cache in {mdir} ({type(e).__name__}: {e.strerror or e}), so "
                    "the checksum was recomputed"
                )
            except OSError as e2:
                info["error"] = f"sha256 failed: {e2!r}"
    return info


def weights_status(
    pins_sha256: str | None, root_dir: str | None = None, refresh: bool = False, memo_dir: str | None = None
) -> dict:
    """Compare the checkpoint's hash with the pinned one and format the WEIGHTS line."""
    info = checkpoint_info(root_dir, refresh=refresh, memo_dir=memo_dir)
    sha = info.get("sha256")
    cached = info.get("digest_cached_utc")
    if not info.get("present"):
        info["digest"] = "absent"
        info["line"] = f"WEIGHTS missing ({info.get('reason')}: {info.get('path') or CHECKPOINT_RELPATH})"
    elif sha is not None and pins_sha256 is not None and sha == pins_sha256:
        info["digest"] = "pinned"
        info["line"] = (
            f"WEIGHTS {digest_memo.word('pinned', cached)} sha256={sha[:16]}… ({CHECKPOINT_RELPATH} matches the "
            "checkpoint in stock/PINS.json)"
        )
    else:
        info["digest"] = "unknown"
        info["line"] = (
            f"WEIGHTS {digest_memo.word('unknown', cached)} sha256={(sha or '?')[:16]}… (expected "
            f"{(pins_sha256 or '?')[:16]}…). With this checkpoint, exact mode may not match the output of the "
            "original Protenix. Fast and big modes can be less accurate with other weights, so compare a few "
            "results with --mode off. Continuing."
        )
    if info.get("memo_note"):
        info["line"] += f" [{info['memo_note']}]"
    return info
