"""Skip upstream torch.cuda.empty_cache calls made from the protenix package.

Cached blocks freed by the sampler stay available to the confidence head. Other callers, including
the runner between items, pass through.
"""

from __future__ import annotations

import atexit
import json
import os
import sys

ENV = "PTX_KEEP_POOL"
STOCK_TOPLEVEL = ("protenix", "runner")
SKIP_TOPLEVEL = ("protenix",)
STOCK_SITES = (
    "protenix/model/modules/confidence.py:204",
    "protenix/model/modules/confidence.py:233",
    "protenix/model/modules/confidence.py:347",
    "runner/inference.py:505",
    "runner/inference.py:518",
)
SKIPPED_SITES = tuple(x for x in STOCK_SITES if x.startswith("protenix/"))
RELAY_FRAMES = {("graphed.py", "__call__")}  # Wrapper frames to skip when finding the real caller of empty_cache.
WRAPPER_CODES = set()
_STATE = {"installed": False, "orig": None, "skipped": {}, "passed": {}, "file_class": {}, "errors": 0}


def register_wrapper(fn) -> None:
    """Ignore the wrapper `fn` when finding the caller of empty_cache."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        WRAPPER_CODES.add(code)


def enabled(environ=None) -> bool:
    v = (environ if environ is not None else os.environ).get(ENV, "")
    if v in ("", "0"):
        return False
    if v != "1":
        raise ValueError(
            f"{ENV}={v!r} is invalid, expected 1 (keep cached GPU memory when the model calls empty_cache), 0 or unset"
        )
    return True


def _classify(code) -> tuple:
    """Return whether to skip calls from `code`, and its source file."""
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
        ):
            skip = parts[i] in SKIP_TOPLEVEL
            site = "/".join(parts[i:])
            break
    _STATE["file_class"][key] = (skip, site, code)
    return skip, site


def _caller_frame():
    f = sys._getframe(2)  # Frame 2 is the caller of empty_cache.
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


MARK = "KEEP_POOL"


def install() -> str:
    """Replace torch.cuda.empty_cache with the filtering version and return a status string."""
    import torch

    if _STATE["installed"]:
        return "on(already)"
    cur = torch.cuda.empty_cache
    if getattr(cur, "_ptx_keep_pool", False):
        _STATE["installed"] = True
        return "on(already)"
    _STATE["orig"] = cur
    torch.cuda.empty_cache = empty_cache
    try:
        import torch.cuda.memory as _m

        if _m.empty_cache is cur or not getattr(_m.empty_cache, "_ptx_keep_pool", False):
            _m.empty_cache = empty_cache
    except Exception:
        pass
    _STATE["installed"] = True
    if not _STATE.get("atexit"):
        atexit.register(_atexit)
        _STATE["atexit"] = True
    return f"on(skip={len(SKIPPED_SITES)}of{len(STOCK_SITES)},over={getattr(cur, '__qualname__', type(cur).__name__)})"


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
        "skipped": dict(_STATE["skipped"]),
        "passed": dict(_STATE["passed"]),
        "skipped_total": sum(_STATE["skipped"].values()),
        "passed_total": sum(_STATE["passed"].values()),
        "errors": _STATE["errors"],
    }


def _atexit() -> None:
    r = report()
    try:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[ptx_keep_pool] SUMMARY skipped={r['skipped_total']} passed={r['passed_total']} "
                f"errors={r['errors']} skipped_sites={json.dumps(r['skipped'], sort_keys=True)} "
                f"passed_sites={json.dumps(r['passed'], sort_keys=True)}",
                flush=True,
            )
    except Exception:
        pass
    p = os.environ.get("PTX_LEVER_REPORT")
    if p:
        try:
            with open(p, "a") as fh:
                fh.write(json.dumps({"ptx_keep_pool": r, "pid": os.getpid()}) + "\n")
        except Exception:
            pass


def apply():
    return install()
