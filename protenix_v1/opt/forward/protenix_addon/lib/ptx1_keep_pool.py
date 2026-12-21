"""Skip torch.cuda.empty_cache() calls made by upstream's `protenix` package.

The confidence head then reuses memory cached during diffusion sampling. Calls from `runner` and
other code pass through.
"""

from __future__ import annotations

import os
import sys

STOCK_TOPLEVEL = ("protenix", "runner")
SKIP_TOPLEVEL = ("protenix",)
STOCK_SITES = (
    "protenix/model/modules/confidence.py:204",
    "protenix/model/modules/confidence.py:233",
    "protenix/model/modules/confidence.py:347",
    "runner/inference.py:497",
    "runner/inference.py:510",
)
SKIPPED_SITES = tuple(x for x in STOCK_SITES if x.startswith("protenix/"))
RELAY_FRAMES = {("graphed.py", "__call__")}
WRAPPER_CODES = set()
_STATE = {"installed": False, "orig": None, "skipped": {}, "passed": {}, "file_class": {}, "errors": 0}


def register_wrapper(fn) -> None:
    """Ignore the wrapper `fn` when identifying the caller of empty_cache."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        WRAPPER_CODES.add(code)


def _classify(code) -> tuple:
    """Decide from the caller's file path whether to skip the call."""
    key = id(code)
    hit = _STATE["file_class"].get(key)
    if hit is not None and hit[2] is code:
        return hit[0], hit[1]
    fn = (code.co_filename or "").replace("\\", "/")
    parts = fn.split("/")
    skip = False
    site = os.path.basename(fn)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in STOCK_TOPLEVEL and (
            i == 0
            or parts[i - 1] in ("site-packages", "src", "dist-packages")
            or parts[i - 1].endswith((".egg", "stock"))
            or parts[i + 1 : i + 2] == ["model"]
        ):
            skip = parts[i] in SKIP_TOPLEVEL
            site = "/".join(parts[i:])
            break
    _STATE["file_class"][key] = (skip, site, code)
    return skip, site


def _caller_frame():
    f = sys._getframe(2)  # 0 = _caller_frame, 1 = empty_cache, 2 = the caller.
    while f is not None and (
        f.f_code in WRAPPER_CODES or (os.path.basename(f.f_code.co_filename), f.f_code.co_name) in RELAY_FRAMES
    ):
        f = f.f_back
    return f


def empty_cache() -> None:
    try:
        f = _caller_frame()
        is_stock, site = _classify(f.f_code) if f is not None else (False, "?")
        if f is not None:
            site = f"{site}:{f.f_lineno}"
    except Exception:  # If classification fails, pass the call through.
        _STATE["errors"] += 1
        is_stock, site = False, "?"
    if is_stock:
        _STATE["skipped"][site] = _STATE["skipped"].get(site, 0) + 1
        return None
    _STATE["passed"][site] = _STATE["passed"].get(site, 0) + 1
    return _STATE["orig"]()


empty_cache._ptx_keep_pool = True


def install() -> dict:
    import torch

    if _STATE["installed"]:
        return report()
    cur = torch.cuda.empty_cache
    if getattr(cur, "_ptx_keep_pool", False):
        _STATE["installed"] = True
        return report()
    _STATE["orig"] = cur
    _STATE["over"] = getattr(cur, "__qualname__", type(cur).__name__)
    torch.cuda.empty_cache = empty_cache
    try:
        import torch.cuda.memory as _m

        if _m.empty_cache is cur or not getattr(_m.empty_cache, "_ptx_keep_pool", False):
            _m.empty_cache = empty_cache
    except Exception:
        pass
    _STATE["installed"] = True
    return report()


def uninstall() -> None:
    import torch

    if not _STATE["installed"]:
        return
    if torch.cuda.empty_cache is empty_cache:
        torch.cuda.empty_cache = _STATE["orig"]
        try:
            import torch.cuda.memory as _m

            if _m.empty_cache is empty_cache:
                _m.empty_cache = _STATE["orig"]
        except Exception:
            pass
    _STATE["installed"] = False


def report() -> dict:
    return {
        "lever": "keep_pool",
        "installed": _STATE["installed"],
        "over": _STATE.get("over"),
        "skipped": dict(_STATE["skipped"]),
        "passed": dict(_STATE["passed"]),
        "skipped_total": sum(_STATE["skipped"].values()),
        "passed_total": sum(_STATE["passed"].values()),
        "errors": _STATE["errors"],
    }
