"""Preload the TriMul modules that `fpf_smalln` imports lazily."""

import importlib
import os
from typing import Optional

ENABLE_ENV = "FPF_SMALLN"
SPEC_ENVS = ("FPF_SMALLN_TRIMUL_EXACT_FN", "FPF_SMALLN_TRIMUL_FAST_FN")
ROUTE_MODULE = "ptx_trimul_routes"


def specs(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    return {k: (environ.get(k) or "").strip() for k in SPEC_ENVS}


def enabled(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get(ENABLE_ENV, "0") or "0").strip() not in ("", "0")


def preload(environ=None) -> dict:
    """Import the configured TriMul modules if `fpf_smalln` is enabled, recording failures."""
    environ = os.environ if environ is None else environ
    out = {"enabled": enabled(environ), "modules": {}, "errors": {}}
    if not out["enabled"]:
        return out
    for key, spec in specs(environ).items():
        if not spec:
            out["errors"][key] = "unset(the package default would be consulted)"
            continue
        mod = spec.split(":", 1)[0].strip()
        try:
            importlib.import_module(mod)
            out["modules"][key] = mod
        except Exception as e:  # noqa: BLE001
            out["errors"][key] = f"{mod}:{type(e).__name__}:{e}"[:300]
    return out


def resolved_callees() -> Optional[dict]:
    """Return the names of `fpf_smalln`'s TriMul callees, or None if it isn't loaded."""
    import sys

    m = sys.modules.get("fpf_smalln")
    if m is None:
        return None
    c = getattr(m, "COUNTS", {}) or {}
    return {"exact_fn": c.get("exact_fn"), "fast_fn": c.get("fast_fn")}
