"""Reuse compiled Triton kernels to skip JIT dispatch on repeat launches.

Constexpr parameters must come after all runtime parameters. The default cache key mirrors Triton's
argument specialization.
"""

from __future__ import annotations

import torch

_CONSTEXPR_NAMES = {}


def _constexpr_names(fn):
    names = _CONSTEXPR_NAMES.get(fn)
    if names is None:
        names = [p.name for p in fn.params if p.is_constexpr]
        _CONSTEXPR_NAMES[fn] = names
    return names


def _spec(a):
    if isinstance(a, bool):
        return ("b", a)
    if isinstance(a, int):
        return ("i", a == 1, a % 16 == 0)
    if isinstance(a, float):
        return "f"
    if isinstance(a, torch.Tensor):
        return ("t", a.dtype, a.data_ptr() % 16 == 0)
    if a is None:
        return None
    base = getattr(a, "base", None)
    return (
        "d",
        getattr(base, "dtype", None),
        tuple(getattr(a, "block_shape", ()) or ()),
        repr(getattr(a, "layout", None)),
    )


def call_key(*tensors, extra=()):
    """Build a cache key from tensor shapes, strides, dtypes and alignment.

    Use only when the tensor shapes, strides and `extra` determine every integer argument.
    """
    return tuple(
        (tuple(t.shape), tuple(t.stride()), t.dtype, t.data_ptr() % 16 == 0) if t is not None else None for t in tensors
    ) + tuple(extra)


def launch(cache: dict, fn, grid, args: tuple, meta: dict, key=None, **opts):
    if key is None:
        key = tuple(_spec(a) for a in args)
    key = (key, tuple(sorted(meta.items())), tuple(sorted(opts.items())))
    ck = cache.get(key)
    if ck is None:
        ck = fn[grid](*args, **meta, **opts)
        cache[key] = ck
        return ck
    g3 = tuple(grid) + (1,) * (3 - len(grid))
    ck[g3](*args, *[meta[n] for n in _constexpr_names(fn)])
    return ck
