"""Apply glibc malloc tunables via mallopt and export them for exec'd children."""

import os, sys

TUNABLES = {"MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": "-1", "MALLOC_TOP_PAD_": "536870912"}
# glibc mallopt parameter codes.
_MALLOPT = {"MALLOC_MMAP_MAX_": (-4, 0), "MALLOC_TRIM_THRESHOLD_": (-1, -1), "MALLOC_TOP_PAD_": (-2, 536870912)}


def plan():
    present = {k: os.environ.get(k) for k in TUNABLES}
    if all(present[k] == v for k, v in TUNABLES.items()):
        return {"active": True, "present": present, "source": "already set in the environment"}
    return {"active": True, "present": present, "source": "set with mallopt and exported to child processes"}


def ensure():
    """Apply the malloc tunables and export them, exiting if mallopt fails."""
    p = plan()
    if not p["active"]:
        return {"tunables": p["present"], "active": False, "source": p["source"], "mallopt": None}
    import ctypes, ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    libc.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.mallopt.restype = ctypes.c_int
    rets = {}
    for k, (param, val) in _MALLOPT.items():
        rets[k] = int(libc.mallopt(param, val))
        if rets[k] != 1:
            raise SystemExit(
                f"[pred_bw_fast] ERROR: this C library does not support the memory settings (mallopt({param}, {val}) "
                f"returned {rets[k]}). Use --mode off."
            )
    for k, v in TUNABLES.items():
        os.environ[k] = v
    return {"tunables": dict(TUNABLES), "active": True, "source": p["source"], "mallopt": rets}


def stamp():
    p = plan()
    return {"tunables": p["present"], "active": p["active"], "source": p["source"]}
