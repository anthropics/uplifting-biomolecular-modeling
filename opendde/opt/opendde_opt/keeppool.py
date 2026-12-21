"""Skip `torch.cuda.empty_cache` calls made from OpenDDE model code.

Freed blocks stay cached for later allocations. Other callers still run the original function.
"""

from __future__ import annotations

import os
import sys

RELAY_FILES = ("opendde/utils/torch_utils.py",)  # Upstream cleanup helpers to skip when finding the real caller.
MODEL_MARK = "/opendde/model/"
SKIPPED_SITES = (
    "opendde/model/opendde.py:580",
    "opendde/model/opendde.py:1598",
    "opendde/model/modules/confidence.py:298",
    "opendde/model/modules/confidence.py:553",
    "opendde/model/modules/confidence.py:813",
)
PASSED_SITES = (
    "runner/inference.py:188",
    "runner/inference.py:775",
    "runner/inference.py:1653",
    "runner/inference.py:1870",
)
WRAPPER_CODES = set()
STATS = {"installed": False, "skipped": {}, "passed": {}, "skipped_total": 0, "passed_total": 0, "errors": 0}
_ST = {"orig": None}


class ActivationError(RuntimeError):
    """Raised when torch or torch.cuda.empty_cache is unavailable."""


def register_wrapper(fn) -> None:
    """Register `fn` as an empty_cache wrapper to skip when finding the caller."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        WRAPPER_CODES.add(code)


def _norm(path: str) -> str:
    return (path or "").replace("\\", "/")


def _site(path: str, lineno: int) -> str:
    p = _norm(path)
    i = max(p.rfind("/opendde/"), p.rfind("/runner/"))
    if i >= 0:
        return f"{p[i + 1 :]}:{lineno}"
    return f"{os.path.basename(p)}:{lineno}"


def classify(frame) -> tuple:
    """Return `(skip, site)` for the first frame outside cleanup helpers and registered wrappers."""
    f = frame
    while f is not None and (f.f_code in WRAPPER_CODES or _norm(f.f_code.co_filename).endswith(RELAY_FILES)):
        f = f.f_back
    if f is None:
        return False, "?"
    fn = _norm(f.f_code.co_filename)
    return (MODEL_MARK in fn), _site(fn, f.f_lineno)


def empty_cache() -> None:
    try:
        skip, site = classify(sys._getframe(1))
    except Exception:  # If the caller can't be identified, still empty the cache.
        STATS["errors"] += 1
        skip, site = False, "?"
    if skip:
        STATS["skipped"][site] = STATS["skipped"].get(site, 0) + 1
        STATS["skipped_total"] += 1
        return None
    STATS["passed"][site] = STATS["passed"].get(site, 0) + 1
    STATS["passed_total"] += 1
    return _ST["orig"]()


empty_cache._keep_pool = True


def install() -> None:
    if STATS["installed"]:
        return
    try:
        import torch

        cur = torch.cuda.empty_cache
    except Exception as e:  # noqa: BLE001
        raise ActivationError(f"keep_pool: torch.cuda.empty_cache is not importable ({e!r})") from None
    if getattr(cur, "_keep_pool", False):
        STATS["installed"] = True
        return
    _ST["orig"] = cur
    torch.cuda.empty_cache = empty_cache
    try:
        import torch.cuda.memory as _m

        if not getattr(_m.empty_cache, "_keep_pool", False):
            _m.empty_cache = empty_cache
    except Exception:  # noqa: BLE001
        pass
    STATS["installed"] = True


def uninstall() -> None:
    if not STATS["installed"]:
        return
    try:
        import torch

        if torch.cuda.empty_cache is empty_cache and _ST["orig"] is not None:
            torch.cuda.empty_cache = _ST["orig"]
        import torch.cuda.memory as _m

        if _m.empty_cache is empty_cache and _ST["orig"] is not None:
            _m.empty_cache = _ST["orig"]
    except Exception:  # noqa: BLE001
        pass
    STATS["installed"] = False


def _reset() -> None:
    uninstall()
    STATS["skipped"].clear()
    STATS["passed"].clear()
    STATS["skipped_total"] = STATS["passed_total"] = STATS["errors"] = 0


def kit_stats() -> dict:
    return {
        "installed": STATS["installed"],
        "skipped": sum(STATS["skipped"].values()),
        "passed": sum(STATS["passed"].values()),
        "errors": STATS["errors"],
        "skipped_sites": dict(STATS["skipped"]),
        "passed_sites": dict(STATS["passed"]),
    }


def fallbacks(planned) -> list:
    if "keep_pool" not in (planned or ()):
        return []
    out = []
    t = sys.modules.get("torch")
    if t is not None and STATS["installed"] and not getattr(getattr(t.cuda, "empty_cache", None), "_keep_pool", False):
        out.append("keep_pool: torch.cuda.empty_cache was later replaced by code that bypasses this optimization")
    if STATS["errors"]:
        out.append(
            f"keep_pool: failed to classify the caller of {STATS['errors']} calls, which were passed "
            "to torch.cuda.empty_cache"
        )
    return out
