# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect user changes to chai_lab so the kit can defer to them."""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.machinery
import importlib.metadata
import inspect
import os
import re
import sys
import zipfile
import zlib
from pathlib import Path

RUN_AS_THEY_ARE = "main", "colabfold", "rcsb", "kalign"  # Files in chai_lab that the kit never replaces.
USUAL = {
    *"chai_lab chai1_opt torch jaxtyping beartype einops numba rdkit Boost ihm modelcif tqdm typing_extensions".split(),
    *sys.stdlib_module_names,
} - {"unittest"}
# Known code_sum values of Chai-1's weight files.
ORIGINAL_CODE = """590145f8262039257369b9a2ba5b5c5f 65ddd50fad684a6434f6f3a1a9e0b283 884b051d49c830ed85295be09d55dcc9 1d78d56d3a79520699c4667abbac8dbc
b9071939337480450c000826d8200f19 9c3bfec5d5a35338ca9a1c4d26c565c9 750105594af58c61936a84281173c3cf
f94549bfa4517a194cf3b126296e3f5e ef7819a351aa69bd73a44048db1c3543 bd5354be37a336e76f9aaf473c370573 cd92e77aab49c579bbedd44d7105274a""".split()
_WATCHED = {}
_BODIES = {}


def code_sum(path, keep=lambda members: None) -> str | None:
    """Return a hash of a TorchScript file's code and constants, or None."""
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile):
        return None
    try:
        with archive:
            keep(
                members := [
                    (name, archive.read(name))
                    for name in archive.namelist()
                    if re.search(r"(?s)/code/.*\.py$|/constants/.", name)
                ]
            )
    except (zipfile.BadZipFile, zlib.error) as error:
        raise OSError(f"{path} is damaged. Delete that file and fetch it again.") from error
    members = sorted((name.partition("/")[2], hashlib.sha256(data).digest()) for name, data in members)
    return hashlib.sha256(repr(members).encode()).hexdigest()[:32] if members else None


@functools.cache
def _installed() -> Path:
    return Path(importlib.metadata.distribution("chai_lab").locate_file("chai_lab"))


def edited(for_pred: bool) -> list:
    """Return changed files in a chai_lab copy shadowing the installed one."""
    paths = (
        [os.path.abspath(path) for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path]
        if for_pred
        else sys.path
    )
    copy = (
        not for_pred and getattr(sys.modules.get("chai_lab"), "__spec__", None)
    ) or importlib.machinery.PathFinder.find_spec("chai_lab", paths)
    if not (copy and copy.origin) or (top := Path(copy.origin).parent) == _installed():
        return []
    pairs = (
        (file, _installed() / file.relative_to(top))
        for file in top.rglob("*.py")
        if file.stem.isidentifier() and file.stem not in RUN_AS_THEY_ARE
    )
    return [file for file, pinned in pairs if not pinned.is_file() or file.read_text() != pinned.read_text()]


def foreign(x) -> bool:
    """Return whether x is or wraps user code.

    This reads the function's globals, not __module__, because functools.wraps copies __module__.
    """
    x = (
        x.fget
        if isinstance(x, property)
        else x.__func__
        if isinstance(x, (staticmethod, classmethod)) or inspect.ismethod(x)
        else x
    )
    if inspect.isfunction(x):
        home, file = (
            x.__globals__.get("__name__", hasattr(x, "__wrapped__") and "beartype"),
            x.__globals__.get("__file__"),
        )
        if (
            str(home).startswith("chai_lab.")
            and file not in (None, x.__code__.co_filename)
            and not x.__name__.startswith("__")
        ):
            # Treat functions created by exec as user code, except dunder methods like those of dataclasses.
            return True
    else:
        home = (x if isinstance(x, type) else type(x)).__module__
    return (
        isinstance(x, functools.partial)
        or str(home).partition(".")[0] not in USUAL
        or (callable(x) and hasattr(x, "__wrapped__") and foreign(x.__wrapped__))
    )


def patched_in_torch() -> list:
    """Return which of the main PyTorch functions that the kit's model calls have been replaced.

    The original model runs as TorchScript, which ignores such patches.
    """
    return [
        f"{module}.{name}"
        for module, names in (
            ("torch", "add div einsum layer_norm matmul mul relu sigmoid softmax sum"),
            ("torch.nn.functional", "layer_norm linear scaled_dot_product_attention silu"),
        )
        for name in names.split()
        # Comparing names catches a swap within PyTorch, such as F.silu = F.gelu.
        if foreign(x := getattr(sys.modules[module], name, None)) or getattr(x, "__name__", None) != name
    ]


def released(x) -> bool:
    return str(getattr(x, "__module__", "")).startswith("chai_lab.") and not foreign(x)


@functools.cache
def _written(file: str) -> dict:
    functions = (f for f in ast.walk(ast.parse(Path(file).read_bytes())) if isinstance(f, ast.FunctionDef))
    return {(*f.decorator_list, f)[0].lineno: f.args.defaults for f in functions}


def _other_defaults(x) -> bool:
    code = x.__code__
    written = (
        x.__defaults__
        and released(x)
        and os.path.isfile(code.co_filename)
        and _written(code.co_filename).get(code.co_firstlineno)
    )
    return bool(written) and any(
        isinstance(node, ast.Constant) and repr(node.value) != repr(value)
        for node, value in zip(written[::-1], x.__defaults__[::-1])
    )


def watch(chai1) -> None:
    spaces = {name: vars(module) for name, module in list(sys.modules.items()) if name.startswith("chai_lab.")}
    spaces |= {
        f"{name}.{key}": vars(x)
        for name, space in spaces.items()
        for key, x in space.items()
        if isinstance(x, type) and x.__module__ == name
    }
    if generators := getattr(getattr(chai1, "feature_factory", None), "generators", None):
        spaces |= {"chai1.feature_factory": vars(chai1.feature_factory), "chai1.feature_factory.generators": generators}
        spaces |= {
            f"chai1.feature_factory.generators.{key}": getattr(x, "__dict__", {}) for key, x in generators.items()
        }
    _WATCHED.update(
        {name: (space, {key: None if foreign(x) else x for key, x in space.items()}) for name, space in spaces.items()}
    )
    functions = {
        f"{name}.{key}": inspect.unwrap(x)
        for name, space in spaces.items()
        for key, x in space.items()
        if inspect.isfunction(x) or isinstance(x, (staticmethod, classmethod))
    }
    _BODIES.update(
        {
            name: (
                x,
                x.__code__,
                () if _other_defaults(x) else x.__defaults__,
                x.__kwdefaults__ and dict(x.__kwdefaults__),
            )
            for name, x in functions.items()
            if inspect.isfunction(x)
        }
    )


def among(pattern: str) -> list:
    """Return the watched names that match `pattern` and have been patched."""
    found = (
        f"{name}.{key}"
        for name, (space, then) in _WATCHED.items()
        for key, x in list(space.items())
        if then.get(key) is not x
        and key != "typecheck"
        and (callable(x) or (key in then and not key.startswith(("_", "logger"))))
    )
    rewritten = (
        name
        for name, (x, code, placed, named) in _BODIES.items()
        if x.__code__ is not code or x.__defaults__ is not placed or x.__kwdefaults__ != named
    )
    return [name for name in (*found, *rewritten) if re.search(pattern, name)]
