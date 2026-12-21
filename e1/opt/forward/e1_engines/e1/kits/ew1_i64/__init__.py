"""Variant of ew1's Triton kernels with int64 offsets for tensors over 2^31 elements."""

from __future__ import annotations

import os

KIT = "ew1_i64"
_HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY_POINTS = ("clamp_rope_qkv", "silu_mul", "silu_bf16", "gelu_bf16", "add_rmsnorm", "embed_add")
_S = {"installed": False, "orig": {}}


class ComponentRefused(RuntimeError):
    pass


def install() -> dict:
    """Patch ew1.kernels to use this kit's int64 kernels."""
    if _S["installed"]:
        return {"installed": True, "already": True}
    from ..ew1 import kernels as K_frozen
    from . import kernels as K_i64

    for name in ENTRY_POINTS:
        if not hasattr(K_frozen, name) or not hasattr(K_i64, name):
            raise ComponentRefused(
                f"Function {name} is missing from {'ew1.kernels' if not hasattr(K_frozen, name) else 'ew1_i64.kernels'}"
            )
    for name in ENTRY_POINTS:
        _S["orig"][name] = getattr(K_frozen, name)
        setattr(K_frozen, name, getattr(K_i64, name))
    _S["installed"] = True
    return {"installed": True, "entry_points": list(ENTRY_POINTS)}


def uninstall() -> None:
    if not _S["installed"]:
        return
    from ..ew1 import kernels as K_frozen

    for name, fn in _S["orig"].items():
        setattr(K_frozen, name, fn)
    _S.update({"installed": False, "orig": {}})


def in_force() -> bool:
    """Return True if ew1.kernels uses all of this kit's int64 kernels."""
    if not _S["installed"]:
        return False
    from ..ew1 import kernels as K_frozen
    from . import kernels as K_i64

    return all(getattr(K_frozen, n) is getattr(K_i64, n) for n in ENTRY_POINTS)
