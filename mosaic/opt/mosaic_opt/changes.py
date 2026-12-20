# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Disable only the per-step optimizations that may ignore user code's changes to joltz."""

import ast
import functools
import hashlib
import io
import sys
import tokenize
from pathlib import Path

from . import levers

FILE_SUMS = {"joltz": "c28a6a258765c7c0", "joltz.backend": "50b23930c4e23fe5"}
CLASSES = {  # Class name: (source hash, IDs of optimizations that replace it).
    "Attention": ("4b55a73627c0b229", "K1"),
    "TriangleAttention": ("8814fa9581901b9c", "K1"),
    "TriangleMultiplicationOutgoing": ("6bd44c7c441f7689", "F6 F8"),
    "TriangleMultiplicationIncoming": ("42b3d6bb1dc019ab", "F6 F8"),
    "Transition": ("802a7523b3f775ea", "F9"),
    "Linear": ("29ca61c2500fbd84", "E1 F6 F8 F9"),
    "LayerNorm": ("81ed7937f9705419", "F6 F8 F9"),
    "PairformerLayer2": ("a6321c25cedd9ae2", "F9 P7"),
    "PairformerNoSeqLayer": ("19229ce253ac4398", "F9 P7"),
    "Pairformer2": ("aea212648fc91004", "P5"),
    "DiffusionTransformer2": ("e305ed7f41ae4106", "E10"),
    "TemplateV2Module": ("be4d0e15a39c225d", "E1"),
}
FUNCTIONS = {  # Functions of JAX: the IDs of the optimizations that replace calls to them.
    "jax.nn.softmax": "K1",
    "jax.nn.sigmoid": "F6 F8 F9",
    "jax.nn.silu": "F9",
    "jax.lax.rsqrt": "F6 F8 F9",
    "jax.numpy.einsum": "K1 F6 F8 F9",
}
# Rechecked whenever the trunk is traced, as later patches to other classes are still called.
BYPASSED = "Attention", "Transition", "Linear", "LayerNorm"
LIBRARIES = {"boltz", "equinox", "jax", "jaxlib", "jaxtyping", "joltz", "mosaic_opt", *sys.stdlib_module_names}


def _code_sum(text):
    """Hash source code, ignoring comments and blank lines."""
    comments = dict(x.start for x in tokenize.generate_tokens(io.StringIO(text).readline) if x.type == tokenize.COMMENT)
    lines = (line[: comments.get(n)].rstrip() for n, line in enumerate(text.split("\n"), 1))
    return hashlib.sha256("\n".join(filter(None, lines)).encode()).hexdigest()[:16]


def _is_users_function(x):
    # After functools.wraps, `__module__` names the wrapped function's module, so also check `__globals__`.
    homes = getattr(x, "__globals__", {}).get("__name__"), getattr(x, "__module__", None)
    return (
        isinstance(x, (functools.partial, functools.partialmethod))
        or callable(x)
        and any(
            home and home.partition(".")[0] not in LIBRARIES and not home.startswith("mosaic.fast.") for home in homes
        )
    )


@functools.cache
def _sums(path):
    text = Path(path).read_text("utf-8", "replace")
    return _code_sum(text), {
        node.name: _code_sum(ast.get_source_segment(text, node))
        for node in ast.parse(text).body
        if getattr(node, "name", "") in CLASSES
    }


def _is_patched(owner):
    return any(map(_is_users_function, vars(owner).values()))


def any_change():
    if (nn := sys.modules.get("jax.nn")) and _is_patched(nn):
        return True
    return any(
        _sums(module.__file__)[0] != FILE_SUMS[module.__name__]
        or _is_patched(module)
        or any(_is_patched(x) for x in vars(module).values() if isinstance(x, type) and x.__module__ == module.__name__)
        for module in filter(None, map(sys.modules.get, FILE_SUMS))
    )


def changed_code(names=CLASSES):
    """Yield (message, optimization IDs) for each changed class in `names` or function in FUNCTIONS."""
    for name, ids in FUNCTIONS.items():
        module, _, function = name.rpartition(".")
        found = getattr(sys.modules.get(module), function, None)
        if _is_users_function(found) or getattr(found, "__name__", function) != function:
            yield f"{name} has been changed", ids
    for name in names:
        module = sys.modules.get("joltz.backend" if name in ("Linear", "LayerNorm") else "joltz")
        if module and (_sums(module.__file__)[1].get(name) != CLASSES[name][0] or _is_patched(getattr(module, name))):
            yield f"joltz's {name} has been changed", CLASSES[name][1]


def changed_layer(model):
    import equinox as eqx
    import jax
    import joltz
    from joltz.backend import LayerNorm, Linear

    def differs(x):
        if type(x) in (Linear, LayerNorm):
            return x.bias is not None if type(x) is Linear else x.eps not in (1e-5, None)
        return isinstance(x, eqx.Module) or _is_users_function(x)

    def inside(tree, wanted):
        return filter(wanted, jax.tree.leaves(tree, is_leaf=wanted))

    replaced = (
        joltz.TriangleAttention,
        joltz.TriangleMultiplicationIncoming,
        joltz.TriangleMultiplicationOutgoing,
        joltz.Transition,
    )
    for block in inside(model, lambda x: hasattr(x, "tri_mul_out")):
        for name, ids in dict(
            tri_mul_out="F6 F8", tri_mul_in="F6 F8", tri_att_start="K1", tri_att_end="K1", transition_z="F9"
        ).items():
            for layer in inside(getattr(block, name, None), lambda x: isinstance(x, replaced)):
                if (
                    type(layer.mha) is not joltz.Attention
                    if isinstance(layer, joltz.TriangleAttention)
                    else any(map(differs, vars(layer).values()))
                ):
                    yield f"{type(block).__name__}.{name} differs from the original in more than its weights", ids


@functools.cache
def _warn_of_other_changes():
    print(
        "[mosaic-opt] WARNING: joltz or jax.nn has been changed. This mode follows most changes, but not all, such "
        "as a pair mask of your own. Compare a result with mode exact.",
        file=sys.stderr,
        flush=True,
    )


def _checking(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        for change in *changed_code(BYPASSED), *changed_layer(self):
            levers.give_way(*change)
        if any_change():
            _warn_of_other_changes()
        return method(self, *args, **kwargs)

    return wrapper


def install(mode):
    """Install `mode` without the optimizations that would ignore changes to joltz."""
    was_imported = "joltz" in sys.modules
    for change in changed_code():
        levers.give_way(*change, mode)
    if any_change():
        _warn_of_other_changes()
    state = levers.install(mode)
    if not was_imported and any(changed_code()):
        levers.uninstall()
        return install(mode)
    if joltz := sys.modules.get("joltz"):
        joltz.Joltz1.recycling_iteration = _checking(joltz.Joltz1.recycling_iteration)
        joltz.Joltz2.trunk_iteration = _checking(joltz.Joltz2.trunk_iteration)
        joltz.Joltz2.embed_inputs = _checking(joltz.Joltz2.embed_inputs)
        if "K1" in state["levers"] and "E1" not in state["levers"]:
            levers._module("E1").install()  # E1 stays off, but its wrappers check for masks.
    return state
