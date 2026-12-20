# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Find network functions that a user has edited or replaced.

Custom kernels would ignore such edits, and CUDA graphs run Python only during capture.
"""

import ast
import contextlib
import functools
import hashlib
import inspect
import linecache
import sys
import tokenize
from types import BuiltinFunctionType, CodeType, FunctionType, ModuleType

MODEL = ("rfd3.", "foundry.model.")
LIBRARIES = {"rfd3", "foundry", "rfdiffusion3_opt", "opt_core", "torch", "apex", "einops", "opt_einsum"}
_AS_ENABLED = {}
# Source hashes of the network's functions as shipped.
SHIPPED = set(
    """
01988b 033a99 037a08 0388c9 06178a 07438f 07a7fd 0ce16e 0e2f77 1db452 203d22 259e3d 28604c 29f52a 2c3072 2f7b3b 315fc2
33450a 3385e9 34a1d4 398969 3a391a 3c34e1 3e918c 3f6368 3fa516 417d66 426885 43cf7e 48fb9a 742d3f 4eb993 519440 56c1a8
5c2a9c 5cd643 5f646c 5fa8a9 5fe5bd 609a53 61b4b9 638dc8 63a683 684b95 6a07d6 6a73db 6a9253 6f8e37 7019c2 723a86 749941
75068f 784698 78a593 79228d 806ebf 85efa1 9427d7 8e3b91 8ecdeb 9060c8 920621 9358e9 960395 991682 9db024 9e7200 a1ca17
a2445c a3d136 a5739c a65888 9cace4 a7cd94 a88a26 acddd1 b3b3ea b486d7 b49b07 b57f55 b87197 b90915 b98e06 bd69f0 bf8619
c02bd5 c2ccb1 c32233 c531c2 c5ce5e c62b27 c92f50 cb52b6 6fb3ce d46fd8 e9c212 e3fb32 e565dd e5c5fc e92d30 f0fc3d f22cc9
f4fcc2 beb98a f8e0bd ffce22
""".split()
)


def _syntax(node):
    """Return a function's syntax tree without docstrings, for hashing.

    Empty fields and f-string parts are dropped because they differ between Python versions.
    """
    if isinstance(node, ast.JoinedStr):
        return "f-string"
    if isinstance(node, list):
        return [_syntax(x) for x in node if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
    if isinstance(node, ast.AST):
        return type(node).__name__, [(name, _syntax(x)) for name, x in ast.iter_fields(node) if x not in (None, [])]
    return node


@functools.cache
def digest(code: CodeType):
    """Hash a function's source, ignoring comments, docstrings and layout."""
    linecache.checkcache(code.co_filename)
    with contextlib.suppress(SyntaxError, tokenize.TokenError):
        source = "".join(inspect.getblock(linecache.getlines(code.co_filename)[code.co_firstlineno - 1 :]))
        tree = ast.parse(f"if 1:\n{source}" if source[:1].isspace() else source)
        return hashlib.sha256(repr(_syntax(tree)).encode()).hexdigest()[:6]


@functools.cache
def _names(code: CodeType) -> set:
    return set(code.co_names).union(*(_names(inner) for inner in code.co_consts if isinstance(inner, CodeType)))


def _home(f) -> str:
    """Return the module that defines a callable.

    Use __globals__ because functools.wraps copies the wrapped function's __module__.
    """
    if isinstance(f, FunctionType):
        return f.__globals__.get("__name__", "")
    return (f if isinstance(f, (type, BuiltinFunctionType)) else type(f)).__module__ or "builtins"


def _own(f) -> bool:
    return not (
        _home(f).partition(".")[0] in LIBRARIES
        or isinstance(f, (type, BuiltinFunctionType))
        and _home(f) in sys.stdlib_module_names
    )


def _swapped(name: str, value) -> bool:
    if name in ("torch", "F"):
        return not isinstance(value, ModuleType)
    if not callable(value) or isinstance(value, type) or not _home(value).startswith(("torch", "rfd3.", "foundry.")):
        return False
    return not isinstance(value, (FunctionType, BuiltinFunctionType)) or name[0] != "_" and value.__name__ != name


def entry_points(network) -> list:
    """List the (name, function) pairs that the network's layers call directly."""
    layers = list(network.modules())
    classes = {base for cls in set(map(type, layers)) for base in cls.__mro__ if base.__module__.startswith(MODEL)}
    waiting = [
        (name, f)
        for cls in classes
        for name, f in vars(cls).items()
        # Replaced methods are left out, since the sampler runs those without a CUDA graph.
        if isinstance(f, FunctionType) and not name.startswith("__annotate") and not _own(f)
    ]
    waiting += [
        (name, getattr(f, "func", f))
        for m in layers
        if type(m) in classes
        for name, f in vars(m).items()
        if name[0] != "_" and callable(f) and not hasattr(type(m), name)
    ]
    waiting += [
        (f"{cls.__name__}.forward", getattr(cls, "forward", None))
        for cls in set(map(type, layers)) - classes
        if not _own(cls)
    ]
    return waiting


def bypass_kernels(denoiser) -> None:
    """Turn off each kernel that stands in for a modified function."""
    from rfd3.model import cudagraph_sampler, hoist
    from rfd3.model.layers import attention, layer_utils

    from . import gather

    cells, token_sdpa = _AS_ENABLED.setdefault("switches", (layer_utils.FZT_CELLS, hoist.TOKEN_SDPA))
    layer_utils.FZT_CELLS = () if reached([("", layer_utils._transition_forward_stock)]) else cells
    gather.BYPASSED = bool(
        set(reached([("", attention.dense_sdpa_pairbias_attention), ("", attention.sparse_pairbias_attention)]))
        - set(reached([]))
    )
    hoist.TOKEN_SDPA = token_sdpa and not gather.BYPASSED
    # A replacement may keep state or edit its inputs, so it also gets no CUDA graph or cache.
    reached(visited := entry_points(denoiser))
    cudagraph_sampler.REPLACED = gather.BYPASSED or any(callable(f) and _own(f) for _, f in visited)
    parts = _AS_ENABLED.setdefault("parts", hoist.PARTS)
    hoist.PARTS = frozenset() if cudagraph_sampler.REPLACED else parts


def reached(waiting: list) -> list:
    """List user-modified functions among these (name, function) pairs, and those that they call.

    Everything visited is appended to `waiting`.
    """
    import torch

    F, seen, edits = torch.nn.functional, set(), set()
    waiting.append(("linear", F.linear))
    for name, f in waiting:
        if id(f) in seen or not callable(f):
            continue
        seen.add(id(f))
        if _own(f):
            edits.add(f"{name} from {_home(f)}")
        elif isinstance(f, FunctionType):
            waiting.append((name, getattr(f, "__wrapped__", None)))
            if _home(f) == "foundry.training.checkpoint":  # The checkpoint decorator sets no __wrapped__.
                waiting += [(name, cell.cell_contents) for cell in f.__closure__ or ()]
            elif _home(f).startswith(MODEL) and digest(f.__code__) not in SHIPPED:
                edits.add(f"{f.__qualname__} in {_home(f)}")
            elif _home(f).startswith(MODEL) and name != "__init__":
                # Skip `cueq_attention_pair_bias`, an optional function upstream never calls.
                names = _names(f.__code__) - {"cueq_attention_pair_bias"}
                waiting += [
                    (n, space[n]) for space in (f.__globals__, vars(torch), vars(F)) for n in names if n in space
                ]
                edits.update(
                    f"{n} in {_home(f)}" for n in names if n in f.__globals__ and _swapped(n, f.__globals__[n])
                )
    return sorted(edits)
