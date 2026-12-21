# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect changes to model weights and to PyTorch or upstream functions."""

from __future__ import annotations

import contextlib
import functools
import inspect
import linecache
import re
import sys
import types

WIDTH = 4093  # Prime, so permuting a tensor's rows or columns changes the checksum in `sums`.
# Omits reshaping and indexing, which libraries like torch_geometric and tensordict wrap on import.
ARITHMETIC = """__matmul__ matmul mm bmm addmm baddbmm einsum cdist norm layer_norm softmax sigmoid relu tanh exp log sin cos sqrt rsqrt clamp clip add sub mul div sum mean
dropout rand rand_like randn randn_like randint randperm normal normal_ bernoulli multinomial""".split()
_HOLDERS = {staticmethod: "__func__", classmethod: "__func__", property: "fget", functools.cached_property: "func"}


def sums(tensors) -> bytes:
    import torch

    groups, size, found = {}, 0, []
    for x in tensors:
        size += x.nbytes
        # Bucket by running size so each flattened copy is about 128 MiB.
        groups.setdefault((x.device, x.dtype, size >> 27), []).append(x)
    with torch.no_grad():
        for some in groups.values():
            some.append(some[0].new_zeros(-sum(x.numel() for x in some) % (8 * WIDTH)))
            found.append(torch._utils._flatten_dense_tensors(some).view(torch.int64).view(-1, WIDTH).sum(0))
    return b"".join(x.cpu().numpy().tobytes() for x in found)


def custom_op(x, *packages: str) -> bool:
    x = x.__func__ if type(x) is staticmethod else x
    home = (
        x.__module__
        if inspect.isbuiltin(x)
        else inspect.ismethod(x) and hasattr(x.__self__, "_backward_cls") and x.__self__.__module__
    )
    if home:
        return home.partition(".")[0] not in ("torch", "opt_core", *packages, *sys.stdlib_module_names)
    return type(x).__module__ in ("torch._ops", "torch._library.custom_ops")


@functools.lru_cache(maxsize=None)
def _written_defaults(function) -> tuple:
    lines = linecache.getlines(function.__code__.co_filename)[function.__code__.co_firstlineno - 1 :]
    with contextlib.suppress(SyntaxError, NameError):
        exec("def " + "".join(inspect.getblock(lines)).partition("def ")[2], function.__globals__, made := {})  # noqa: S102
        function = made.popitem()[1]
    return function.__defaults__ or ()


def other_defaults(function) -> bool:
    """Return whether a function's defaults differ from those in its source.

    Types are compared first because comparing an array default with a number raises.
    """
    return bool(now := function.__defaults__) and [*map(type, now), *now] != [
        *map(type, written := _written_defaults(function)),
        *written,
    ]


def foreign(x, *packages: str) -> bool:
    x = x.__func__ if inspect.ismethod(x) else getattr(x, _HOLDERS[type(x)]) if type(x) in _HOLDERS else x
    if (partial := isinstance(x, (functools.partial, functools.partialmethod))) or not callable(x):
        return partial
    home = str(
        x.__globals__.get("__name__") if inspect.isfunction(x) else (x if isinstance(x, type) else type(x)).__module__
    ).partition(".")[0]
    usual = home in ("torch", "typing_extensions", "opt_core", *packages) or (
        home in sys.stdlib_module_names and home != "unittest"
    )
    from_text = (
        home in packages
        and inspect.isfunction(x)
        and x.__code__.co_filename == "<string>"
        and not x.__name__.startswith("__")
    )
    return not usual or from_text or foreign(getattr(x, "__wrapped__", None), *packages)


def _swapped(x, name: str) -> bool:
    import torch

    own = str(getattr(x, "__name__", name))
    return own != name and not own.startswith("_") and (own in ARITHMETIC or hasattr(torch.nn.functional, own))


@functools.lru_cache(maxsize=None)
def _operations(packages: tuple) -> list:
    import torch

    places = [(owner, name) for owner in (torch, torch.Tensor) for name in ARITHMETIC] + [
        (torch.nn.functional, name) for name in vars(torch.nn.functional) if name[0].islower()
    ]
    places += [(torch.nn.Module, "__call__")] + [
        (layer, "forward") for layer in vars(torch.nn).values() if isinstance(layer, type)
    ]
    return [
        (owner, name, None if foreign(x, *packages) or _swapped(x, name) else x)
        for owner, name in places
        if callable(x := getattr(owner, name, None))
    ]


def patched_torch(*packages: str) -> str | None:
    """Return the name of a monkeypatched PyTorch function or layer, or None.

    Call this at startup to record the originals, and pass the same `packages` on later calls.
    """
    for owner, name, first in _operations(packages):
        if (now := getattr(owner, name, None)) is not first and (
            foreign(now, *packages)
            or _swapped(now, name)
            or (first and inspect.unwrap(now) is not inspect.unwrap(first))
        ):
            return f"{owner.__name__}.{name}"
    return None


@functools.lru_cache(maxsize=None)
def _all_operations() -> list:
    torch, in_python = sys.modules["torch"], ("__abs__", "__neg__", "__pow__", "__rpow__", "__rsub__", "__rtruediv__")
    listed = {
        torch: torch._C._VariableFunctions,
        torch.Tensor: torch._C.TensorBase,
        torch.linalg: torch.linalg,
        torch.nn.functional: torch.nn.functional,
    }
    return [
        (owner.__name__, vars(owner), {*dir(of), *in_python} - {*dir(object), "pin_memory"})
        for owner, of in listed.items()
    ]


def patched_anywhere(*packages: str) -> str | None:
    import torch

    replaced = lambda x: (type(x) is not types.BuiltinFunctionType or x.__module__ != "torch") and (
        custom_op(x) or foreign(x, *packages, "torch_geometric", "tensordict")
    )
    if found := patched_torch(*packages) or next(
        (
            f"{owner}.{name}"
            for owner, table, names in _all_operations()
            for name in names & table.keys()
            if replaced(table[name])
        ),
        None,
    ):
        return found
    for _, name, key in [
        x.split("/") for x in [*torch.library._impls] if x.endswith(("CUDA", "Autograd", "/")) and x.startswith("aten/")
    ]:
        if re.search(
            rf"\n{key}\S*: registered at (?!{re.escape(torch.__path__[0])}/\w+/)",
            torch._C._dispatch_dump(f"aten::{name}"),
        ):
            return f"aten::{name}"
    return None
