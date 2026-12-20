"""Set glibc malloc tunables for this process and its children."""

from __future__ import annotations

import os
from typing import Dict, Mapping, MutableMapping, Optional

__all__ = [
    "HOST_MALLOC_TUNABLES",
    "HostMallocRefused",
    "plan_host_malloc",
    "ensure_host_malloc",
    "stamp_host_malloc",
    "host_malloc_line",
    "line_fields",
]

# MALLOC_TOP_PAD_ is 512 MiB.
HOST_MALLOC_TUNABLES = {"MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": "-1", "MALLOC_TOP_PAD_": "536870912"}
# mallopt parameter numbers, as in glibc malloc.h.
_MALLOPT = {"MALLOC_MMAP_MAX_": (-4, 0), "MALLOC_TRIM_THRESHOLD_": (-1, -1), "MALLOC_TOP_PAD_": (-2, 536870912)}


class HostMallocRefused(RuntimeError):
    """Raised when mallopt is missing or rejects a tunable."""


def plan_host_malloc(opt_out_var: str, environ: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    """Return whether the tunables apply, why, and their current environment values."""
    environ = os.environ if environ is None else environ
    present = {k: environ.get(k) for k in HOST_MALLOC_TUNABLES}
    if (environ.get(opt_out_var, "1") or "1") == "0":
        return {
            "active": False,
            "present": present,
            "source": f"{opt_out_var}=0 (using the original allocator settings)",
        }
    if all(present[k] == v for k, v in HOST_MALLOC_TUNABLES.items()):
        return {
            "active": True,
            "present": present,
            "source": "environment variables set at startup, reapplied by the launcher with mallopt",
        }
    return {
        "active": True,
        "present": present,
        "source": "launcher: settings applied with mallopt and exported to child processes",
    }


def ensure_host_malloc(opt_out_var: str, environ: Optional[MutableMapping[str, str]] = None) -> Dict[str, object]:
    """Apply the tunables with mallopt and export them for child processes."""
    environ = os.environ if environ is None else environ
    p = plan_host_malloc(opt_out_var, environ)
    if not p["active"]:
        return {"tunables": p["present"], "active": False, "source": p["source"], "mallopt": None}
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    if not hasattr(libc, "mallopt"):
        raise HostMallocRefused(
            f"Cannot enable the host-malloc optimization: mallopt not found in this libc. Set {opt_out_var}=0 to "
            "use the default allocator."
        )
    libc.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.mallopt.restype = ctypes.c_int
    rets = {}  # type: Dict[str, int]
    for k, (param, val) in _MALLOPT.items():
        rets[k] = int(libc.mallopt(param, val))
        if rets[k] != 1:
            raise HostMallocRefused(
                f"Cannot enable the host-malloc optimization on this libc: mallopt({param}, {val}) returned "
                f"{rets[k]}. Set {opt_out_var}=0 to use the default allocator."
            )
    for k, v in HOST_MALLOC_TUNABLES.items():
        environ[k] = v
    return {"tunables": dict(HOST_MALLOC_TUNABLES), "active": True, "source": p["source"], "mallopt": rets}


def stamp_host_malloc(opt_out_var: str, environ: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    p = plan_host_malloc(opt_out_var, environ)
    return {"tunables": p["present"], "active": p["active"], "source": p["source"]}


def line_fields(host_malloc: Mapping[str, object]) -> Dict[str, str]:
    return {"host_malloc": f"{'on' if host_malloc.get('active') else 'off'} ({host_malloc.get('source')})"}


def host_malloc_line(stamp: Mapping[str, object]) -> str:
    return "host_malloc=" + line_fields(stamp)["host_malloc"]
