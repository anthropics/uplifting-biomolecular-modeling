# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check baskerville's sources against a pinned copy.

Optimizations that reimplement, replace or trace its code apply only to unedited code.
"""

import ast
import contextlib
import functools
import hashlib
import importlib
import linecache
import pathlib
import tarfile
import types

ARCHIVE = pathlib.Path(__file__).resolve().parent / "../../../../../stock/baskerville-544073b.tar.gz"
SHA256 = {
    "adapters": "75623577a5ea04671bf2b9a44945ae381be7411283e26d022e6485cad33f5544",
    "layers": "9c6301687d3e4a93920fa0eef330499946b2b9db0ec8df0f1e620b7150cf35bf",
}
FUNCTIONS = {  # Line count and SHA-256 of each function's source.
    "__call__": (16, "17be2ffe08bf5ae4fe58ac5b801797af7f1471ec079ff105223239d5fdacae96"),
    "dna_1hot": (53, "82b188a4e3398300432f12da80f6dfc86ef06d43ca646fd086bac7fccb8de724"),
    "untransform_preds": (26, "434f5fb16a932411aa014ae6bc342d6b1ee515b2a5c67956a9240723b3ed9e51"),
    "untransform_preds1": (29, "582cc9425b7b83409a58f79d1f160edbc8bbdec62c224f2f72fe063cba4f32c8"),
}
LIBRARIES = ("keras", "tf_keras", "tensorflow", "kitlib", "builtins", "contextlib", "typing")


def has_source(function) -> bool:
    """Return whether `function` is in FUNCTIONS with unedited source.

    A wrapped function counts as edited.
    """
    if type(function) is not types.FunctionType or function.__code__.co_name not in FUNCTIONS:
        return False
    code = function.__code__
    count, digest = FUNCTIONS[code.co_name]
    return (
        hashlib.sha256(
            "".join(linecache.getlines(code.co_filename)[code.co_firstlineno - 1 :][:count]).encode()
        ).hexdigest()
        == digest
    )


@functools.lru_cache
def _unchanged(name: str, source: bytes):
    """Return line ranges of unchanged definitions, or None if the file matches the pinned copy."""
    if hashlib.sha256(source).hexdigest() == SHA256[name]:
        return None
    with contextlib.suppress(OSError, SyntaxError, StopIteration, tarfile.TarError), tarfile.open(ARCHIVE) as archive:
        stock = archive.extractfile(
            next(member for member in archive if member.name.endswith(f"src/baskerville/{name}.py"))
        ).read()
        known = set(map(ast.dump, ast.parse(stock).body))
        return {
            node.name: range(node.lineno, node.end_lineno + 1)
            for node in ast.parse(source).body
            if hasattr(node, "name") and ast.dump(node) in known
        }
    return {}


def _edited(name: str, values) -> bool:
    file = pathlib.Path(importlib.import_module(f"baskerville.{name}").__file__)
    same = _unchanged(name, file.read_bytes() if file.is_file() else b"")
    return same is not None and not all(
        any(value.__code__.co_firstlineno in lines for lines in same.values())
        if type(value) is types.FunctionType
        else isinstance(value, type) or type(value).__name__ in same
        for value in values
    )


def _modules(value):
    if type(value) is types.MethodType:
        yield from _modules(value.__func__)
    elif type(value) is functools.partial:
        for part in value.func, *value.args, *value.keywords.values():
            yield from _modules(part)
    elif callable(value):
        # Wrappers can copy `__module__` and code run by `exec` can reuse baskerville's globals, so
        # identify functions by globals and filename.
        if type(value) is types.FunctionType:
            module, file = value.__globals__.get("__name__", "exec"), value.__code__.co_filename
            yield (
                value,
                file if module.startswith("baskerville.") and file != value.__globals__.get("__file__") else module,
            )
        elif value.__class__ is not type(value):
            # Proxies report the wrapped object's `__class__`.
            yield value, f"a {type(value).__name__}"
        else:
            yield value, (value if isinstance(value, type) else type(value)).__module__
        yield from _modules(getattr(value, "__dict__", {}).get("__wrapped__"))


def other_code(objects) -> str:
    """Describe any custom or edited code in `objects`, or return an empty string."""
    found = {}
    for value, module in (pair for value in filter(callable, objects) for pair in _modules(value)):
        found.setdefault(module, []).append(value)
    for module in sorted(found):
        if module in ("baskerville.adapters", "baskerville.layers"):
            if _edited(name := module.split(".")[1], found[module]):
                return f"a class or function of baskerville's {name}.py differs from the pinned version"
        elif module.split(".")[0] not in LIBRARIES:
            return f"the model contains custom code from {module}, which has to run at every call"
    return ""
