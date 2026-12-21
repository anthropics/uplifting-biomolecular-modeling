# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Find replaced functions that the optimizations would skip."""

import inspect
import itertools
import re
import sys

import torch
from torch import nn

# Modules whose code is searched for calls, and those trusted as unmodified.
SEARCHED = "torch.nn.modules.", "torch.nn.functional.", "transformers.", "gpn."
RELEASED = *SEARCHED, "torch.", "triton.", "builtins.", "contextlib.", "typing_extensions.", "warnings.", "gpnstar_opt."
# Tensor methods that the searched code calls through an operator.
UNNAMED = [
    f"__{side}{name}__" for name in "add sub mul truediv pow matmul neg getitem".split() for side in ("", "r", "i")
]
_known, _first_seen = {}, {}
changes = 0  # Also counts swaps of one library function for another, so that cached values are rebuilt.


def _has(owner, name: str) -> bool:
    """Return whether `owner` or a base class defines a callable `name`.

    Checks `vars()` first because `getattr` alone also finds metaclass attributes and can trigger
    an import.
    """
    return any(name in vars(x) for x in (owner.__mro__ if isinstance(owner, type) else [owner])) and callable(
        getattr(owner, name, None)
    )


def _names(code) -> set:
    return {*code.co_names}.union(*map(_names, filter(inspect.iscode, code.co_consts))) - {"cuda"}


class _Code:
    """Find which functions reachable from the given layer classes were replaced."""

    def __init__(self, kinds):
        self.places, self.functions = [], []
        self.add(kinds, ("__call__", "_call_impl", "__getattr__", "forward")), self.add([torch.Tensor], UNNAMED)
        # `released` appends to `self.places` during this loop, so iterate over the list itself, not a copy.
        self.replaced = [f"{owner.__name__}.{name}" for owner, name in self.places if not self.released(owner, name)]
        operators = "|".join(["addmm", "bmm", "div", "mm", *(name.strip("_") for _, name in self.places)])
        overridden = filter(
            None,
            map(
                re.compile(rf"aten/((_|native_)?({operators})(\.\w+)?)/(CUDA|AutogradCUDA|Composite\w+)?").fullmatch,
                [*torch.library._impls],
            ),
        )
        self.replaced += [
            name for key in overridden if "torch/_native/" not in torch._C._dispatch_dump(name := "aten::" + key[1])
        ]
        self.then = self.now()

    def add(self, owners, names):
        self.places += {place for place in itertools.product(owners, names) if _has(*place)}.difference(self.places)

    def released(self, owner, name: str) -> bool:
        called, holder = (
            getattr(f := getattr(owner, name), "__name__", "?"),
            getattr(f, "__qualname__", "").split(".")[:-1],
        )
        if isinstance(kind := getattr(f, "__self__", f) if called == "apply" else f, type):
            self.add([kind], ["forward"])
            return True
        if called != name and "_" not in (called[0], name[0]) and owner.__name__ != "transformers.activations":
            # Treat a renamed function as replaced, as after `F.gelu = F.relu`. Private names often
            # differ, and transformers.activations stores layers under function names.
            return False
        if isinstance(owner, type) and len(holder) == 1 and holder[0] not in [base.__name__ for base in owner.__mro__]:
            return False
        while f is not None:
            if type(f) is not f.__class__:
                return False  # Reject proxies, such as wrapt's, which report the wrapped function's class as their own.
            home = type(f := getattr(f, "__func__", f)).__module__
            # Trust the code's file, not `__module__`: wrappers can copy `__module__` and exec can
            # borrow a module's globals.
            if inspect.isfunction(f):
                home = f.__code__.co_filename == f.__globals__.get("__file__") and f.__globals__.get("__name__")
                self.functions.append(f)
            if not f"{home}.".startswith(RELEASED):
                return False
            if inspect.isfunction(f) and f"{home}.".startswith(SEARCHED):
                version, names = (f.__code__, f.__defaults__), _names(f.__code__)
                # The function's file was edited and reloaded.
                if _first_seen.setdefault((home, f.__qualname__, f.__code__.co_name), version) != version:
                    return False
                (
                    self.add([sys.modules.get(home, torch), torch, torch._C._nn, nn.functional, torch.Tensor], names),
                    self.add([owner], names - vars(nn.Module).keys()),
                )
            f = getattr(f, "__dict__", {}).get("__wrapped__")
        return True

    def now(self):
        found = [getattr(owner, name, None) for owner, name in self.places]
        return (
            found,
            [*map(type, found)],
            [(f.__code__, f.__defaults__) for f in self.functions],
            len(torch.library._impls),
        )


def why_not(kinds: frozenset):
    """Return why layers of these classes would not run their original code, or None."""
    global changes
    kinds = frozenset(kind for kind in kinds if kind.__module__.startswith(SEARCHED))
    try:
        if not (code := _known.get(kinds)) or code.now() != code.then:
            changes += bool(code) and code.now()[0] != code.then[0]
            code = _known[kinds] = _Code(kinds)
    except Exception as error:  # A replacement can be any object.
        return f"the check for replaced functions failed ({type(error).__name__})"
    return f"{min(code.replaced)} has been replaced" if code.replaced else None
