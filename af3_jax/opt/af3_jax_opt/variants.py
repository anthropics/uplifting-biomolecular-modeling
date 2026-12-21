"""Locate the converted weights for each variant and check them against pinned hashes."""

from __future__ import annotations

import os
import re
from typing import Optional

VARIANTS = ("p2",)
PARAMS_FILE = "of3_ported_weights.bin.zst"


def pins() -> dict:
    from .stack import pins as _pins

    return _pins()


def info(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; variants: {' | '.join(VARIANTS)}")
    return pins()["variants"][variant]


def params_dir(variant: str, root: Optional[str] = None, model_dir: Optional[str] = None) -> Optional[str]:
    """Return the weights directory, preferring the caller's `model_dir`."""
    if model_dir:
        from .stack import absolute

        return model_dir if model_dir.startswith("gs://") else absolute(model_dir)
    from .stack import params_root

    root = root or params_root()
    if not root:
        return None
    return os.path.join(root, variant)


MODEL_DIR_FLAG = "--model_dir"


def params_root_unset_reason(variant: str) -> str:
    from .stack import ENV_PARAMS_ROOT

    return (
        f"{ENV_PARAMS_ROOT} is not set. Set it to the directory that contains "
        f"{variant}/{PARAMS_FILE}, or pass {MODEL_DIR_FLAG}"
    )


def model_flags(variant: str, root: Optional[str] = None, model_dir: Optional[str] = None) -> list:
    d = params_dir(variant, root, model_dir)
    if not d:
        raise ValueError(params_root_unset_reason(variant))
    return ["--of3_weights", f"{MODEL_DIR_FLAG}={d}"]


def split_model_dir(user_args: list) -> tuple:
    """Split the last `--model_dir` value from the remaining args."""
    value, rest, i = None, [], 0
    args = list(user_args or [])
    while i < len(args):
        a = args[i]
        if a == MODEL_DIR_FLAG and i + 1 < len(args):
            value = args[i + 1]
            i += 2
            continue
        if a.startswith(MODEL_DIR_FLAG + "="):
            value = a.split("=", 1)[1]
            i += 1
            continue
        rest.append(a)
        i += 1
    return value, rest


_DIGESTS: dict = {}
_hasher = None


def memo_dir() -> str:
    from .stack import cache_root

    return cache_root()


def _digest(path: str, refresh: bool = False):
    """Hash the parameters file, using the on-disk memo unless `refresh`."""
    from . import digest_memo

    key = digest_memo.stat_key(path)
    if not refresh and key in _DIGESTS:
        return _DIGESTS[key]
    hasher = _hasher or digest_memo.sha256_file
    try:
        sha, cached = digest_memo.digest(path, memo_dir(), refresh=refresh, hasher=hasher)
        unwritable = None
    except OSError as error:
        sha, cached = hasher(os.path.realpath(path, strict=True)), None
        unwritable = f"{type(error).__name__}: {error}"
    _DIGESTS[key] = (sha, cached, unwritable)
    return sha, cached, unwritable


NOT_PINNED_WORDS = "NOT PINNED (speed and accuracy were only tested with the default weights)"


def _through_proc(path: str) -> bool:
    """Return whether the path resolves through /proc.

    Links under /proc can differ per process, so the hashed file may not be the loaded one.
    """
    at = "/" if os.path.isabs(path) else os.getcwd()
    for part in path.split("/"):
        if os.path.islink(step := os.path.join(at, part)) and _through_proc(os.path.join(at, os.readlink(step))):
            return True
        if (at := os.path.realpath(step, strict=True)) == "/proc":
            return True
    return False


def check_params(
    variant: str,
    root: Optional[str] = None,
    digest: bool = True,
    model_dir: Optional[str] = None,
    refresh: bool = False,
) -> dict:
    """Report whether the weights are present and whether their sha256 matches the pin."""
    d = params_dir(variant, root, model_dir)
    res = {
        "variant": variant,
        "dir": d,
        "source": "model_dir" if model_dir else "variant",
        "present": False,
        "reason": None,
        "sha256": None,
        "pinned": None,
        "matches_pin": None,
    }
    if not d:
        res["reason"] = params_root_unset_reason(variant)
        return res
    if d.startswith("gs://"):  # Only the model process can reach a bucket.
        return {**res, "present": True}
    w = os.path.join(d, PARAMS_FILE)
    if not os.path.isfile(w):
        res["reason"] = (
            (
                f"{PARAMS_FILE} not found in {d}. Run 'bash run.sh install --variant {variant}' to "
                "download and convert the weights"
            )
            if not model_dir
            else f"{PARAMS_FILE} not found in {MODEL_DIR_FLAG} {d}. That directory must contain the converted weights"
        )
        return res
    if parts := sorted(
        f.path
        for f in os.scandir(d)
        if re.search(r"\.\d+\.bin(\.zst)?$|\.bin(\.zst|\])\.\d+$", f.name) and not f.is_dir(follow_symlinks=False)
    ):
        w = parts[0]  # Upstream prefers numbered weight files, so hash the first one.
        if not os.path.isfile(w):
            raise SystemExit(
                f"[af3-jax-opt] ERROR {w!r} is named like a weights file, but isn't a file. Move it out of that folder."
            )
    res["present"] = True
    res["file"] = w
    res["bytes"] = os.path.getsize(w)
    exp = info(variant).get("converted") or {}
    res["pinned_sha256"] = exp.get("sha256")
    if digest:
        res["sha256"], res["digest_cached_utc"], res["digest_memo_unwritable"] = _digest(w, refresh=refresh)
        # Use listdir() because isfile() ignores case on some file systems.
        loaded = not parts and not _through_proc(w) and PARAMS_FILE in os.listdir(d)
        res["pinned"] = res["matches_pin"] = loaded and res["sha256"] == exp.get("sha256")
    return res


def weights_line(pc: dict) -> Optional[str]:
    """Return the log line reporting the weights hash, or None."""
    from .report import PREFIX

    if pc and (pc.get("dir") or "").startswith("gs://"):
        return f"{PREFIX} WEIGHTS NOT PINNED: weights in a bucket aren't checked, and may be missing"
    if not pc or not pc.get("present") or not pc.get("sha256"):
        return None
    from . import digest_memo

    short = pc["sha256"][:12]
    cached = pc.get("digest_cached_utc")
    if pc.get("pinned"):
        line = f"{PREFIX} WEIGHTS weights={pc['variant']} sha256={short} {digest_memo.word('(pinned)', cached)}"
    else:
        line = f"{PREFIX} WEIGHTS weights sha256={short} {digest_memo.word(NOT_PINNED_WORDS, cached)}"
    if os.path.basename(pc.get("file", PARAMS_FILE)) != PARAMS_FILE:
        line += (
            "\n"
            f"{PREFIX} NOTE run_alphafold.py loads numbered files such as {pc['file']!r} instead of {PARAMS_FILE}. If "
            "you don't want that, move them out of the folder."
        )
    if pc.get("digest_memo_unwritable"):
        line += (
            "\n"
            f"{PREFIX} NOTE the weights' checksum can't be cached, so each run computes it "
            f"({pc['digest_memo_unwritable']})"
        )
    return line
