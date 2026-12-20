# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Support user scripts that change OpenFold3's layers or call them directly.

Optimized methods skip sublayers, cache weights and replay CUDA graphs, so calls to modules in PARTS
are first checked for user code, enabled gradients and active dropout, unless an enclosing call
already passed those checks.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import re
import site
import sys
import threading
import types

from . import of3_guard
from .gates import part_in_turn
from .of3_users_code import (
    CODES,
    _hidden,
    altered,
    changed,
    function_of,
    in_scores,
    in_torch,
    layers_of,
    note,
    own,
    remembered,
    steered,
    tell,
)

LAYERS = "openfold3.core.model."
PARTS = {
    "InputEmbedderAllAtom", "TemplateEmbedderAllAtom", "TemplatePairStack", "TemplatePairBlock", "MSAModuleEmbedder",
    "MSAStack", "MSAModuleBlock", "PairFormerStack", "PairFormerBlock", "PairBlock", "SampleDiffusion",
    "DiffusionModule", "DiffusionConditioning", "DiffusionTransformer", "AtomAttentionEncoder", "AtomAttentionDecoder",
    "AuxiliaryHeadsAllAtom", "PairformerEmbedding",
}
ALWAYS = {"Linear", "SampleDiffusion", "DiffusionModule", "NoisyPositionEmbedder"}
AROUND = {"__init__", "forward", "run_trunk", "_rollout"}
AFTER_THE_TRUNK = {"diffusion_module", "sample_diffusion", "aux_heads"}
_UPSTREAM = {}
_CURRENT = {}
release = _CURRENT.clear
# True if upstream was imported while `site` was initializing, by code that may change it.
_HOOKED = "openfold3" in sys.modules and getattr(site.__spec__, "_initializing", False)


class _Call(threading.local):
    fused = True
    passed = folding = False


CALL = _Call()


@contextlib.contextmanager
def marked(**values):
    before = {name: getattr(CALL, name) for name in values}
    vars(CALL).update(values)
    try:
        yield
    finally:
        vars(CALL).update(before)


def in_a_script() -> bool:
    """Return False only if started by upstream's or the kit's command and `_HOOKED` is false."""
    started = next((word for word in sys.orig_argv[1:] if not word.startswith("-")), "")
    return _HOOKED or not re.fullmatch(
        r"(.*/|openfold3\.)?run_openfold|(.*/)?openfold3\w*[-_]opt(\.__main__)?", started
    )


def before_levers() -> None:
    """Record upstream's methods before the optimizations replace them."""
    if not in_a_script():
        return
    with contextlib.suppress(ModuleNotFoundError):
        for name in (
            "feature_embedders.input_embedders",
            "heads.head_modules",
            "latent.msa_module",
            "latent.template_module",
            "structure.diffusion_module",
        ):
            importlib.import_module(LAYERS + name)
        for module in [x for name, x in sys.modules.copy().items() if name.startswith(LAYERS)]:
            kinds = [x for x in vars(module).values() if isinstance(x, type) and x.__module__ == module.__name__]
            _UPSTREAM.update({owner: dict(vars(owner)) for owner in (module, *kinds)})


def renew(layers: list) -> None:
    """Drop cached weights and CUDA graphs if any layer's weights or sublayers changed."""
    import torch

    part, (versions, sums) = layers[0], of3_guard._stamps(layers)
    # Key on inference mode, since buffers made in that mode can't be filled outside it.
    inference = type(part).__name__ == "SampleDiffusion" and torch.is_inference_mode_enabled()
    if _CURRENT.get(key := (id(part), len(layers))) == (
        whole := hash((*map(id, layers), *versions, sums, inference))
    ) and "_of3opt_stamp" in vars(part):
        return
    # Modules in PARTS share sublayers, so each layer stores its own `_of3opt_stamp`.
    each = [w.detach().flatten().view(torch.uint8).cumsum(0).sum() for w in of3_guard._weights(layers)]
    stamps = zip(versions, each and torch.stack(each).tolist())
    now = {
        layer: hash(
            (*map(id, layer._modules.values()), *[next(stamps) for w in layer._parameters.values() if w is not None])
        )
        for layer in dict.fromkeys(layers)
    }
    new = CALL.folding and "_of3opt_stamp" not in vars(part)
    if _CURRENT.get(key, whole) != whole or any(
        vars(layer).get("_of3opt_stamp", new and x) != x for layer, x in now.items()
    ):
        of3_guard._forget(part)
    _CURRENT[key] = whole
    for layer, x in now.items():
        vars(layer)["_of3opt_stamp"] = x


def _checked(kind, name: str):
    import torch

    method = getattr(kind, name)

    def users_code(part, below: list) -> bool:
        # Use the same check as the sampler's caches, which need the optimized methods.
        if kind.__name__ == "SampleDiffusion":
            return steered()
        # User-modified scoring runs upstream code, which can't read `big` mode's logits, so run the heads upstream too.
        if altered([part]) or (
            kind.__name__ == "AuxiliaryHeadsAllAtom" and "of3_offload" in sys.modules and in_scores()
        ):
            return True
        found = [
            x
            for owner in (part, *type(part).__mro__[:-2], sys.modules[kind.__module__])
            for key, x in vars(owner).items()
            if key not in AROUND
        ]
        return changed(*below, seen=(seen := set())) or not all(own(x, seen) for x in (method, *found))

    @functools.wraps(method)
    def call(part, /, *args, **keywords):
        # Always check `SampleDiffusion.forward`, which records inference mode and failures in case
        # user code later calls it directly.
        if CALL.passed and (kind.__name__, name) != ("SampleDiffusion", "forward"):
            return method(part, *args, **keywords)
        below = [x for key, x in part.named_children() if name != "run_trunk" or key not in AFTER_THE_TRUNK]
        layers = [part, *(layer for x in below for layer in layers_of(x))]
        in_a_step = steered() and kind.__name__ != "SampleDiffusion"
        passed = not (
            torch.is_grad_enabled()
            or any(isinstance(x, torch.nn.Dropout) for x in layers if x.training)
            or (remembered(users_code, layers, part, below) if in_a_step else users_code(part, below))
        )
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            of3_guard.USERS_GRAPH = True
        elif passed:
            renew(layers)
        try:
            with marked(fused=passed, passed=passed):
                return method(part, *args, **keywords)
        except BaseException:
            part._of3opt_stamp = "failed"  # A failure can leave a CUDA graph without its buffers.
            release()
            raise

    locked = part_in_turn(call)
    # Wrap again, since the kits' `_code_file` only unwraps functions defined in this module.
    return functools.wraps(call)(lambda *args, **keywords: locked(*args, **keywords))


def _warn() -> None:
    tell(
        "optimized kernels for some layers",
        "your code changes those layers, calls them on their own or has gradients or dropout on, so "
        "they run the original code",
    )


def _either(owner, name: str, upstream):
    fused, upstream = (
        vars(owner)[name],
        upstream or (lambda layer, /, *args, **keywords: getattr(super(owner, layer), name)(*args, **keywords)),
    )

    @functools.wraps(fused)
    def call(*args, **keywords):
        if CALL.fused:
            return fused(*args, **keywords)
        if owner.__name__ != "LayerNorm":  # Don't warn for LayerNorm, which user code also uses outside the model.
            _warn()
        if call.__defaults__:  # Defaults can be assigned to this wrapper later, so apply them to the upstream method.
            return types.FunctionType(
                upstream.__code__, upstream.__globals__, None, call.__defaults__, upstream.__closure__
            )(*args, **keywords)
        return upstream(*args, **keywords)

    return call


def _noting(build):
    @functools.wraps(build)
    def call(model, /, *args, **keywords):
        build(model, *args, **keywords)
        note(model)

    return call


def install(model_class) -> None:
    """Wrap layer methods.

    Call after the optimizations have replaced them.
    """
    if _UPSTREAM:
        in_torch()
        _Call.fused, model_class.run_trunk, model_class.__init__ = (
            False,
            _checked(model_class, "run_trunk"),
            _noting(model_class.__init__),
        )
    while _UPSTREAM:
        owner, before = _UPSTREAM.popitem()
        CODES.update((x, x.__code__) for x in map(function_of, before.values()) if x)
        for name, x in vars(owner).copy().items():
            if (
                type(x) is types.FunctionType
                and x is not before.get(name)
                and name != "__init__"
                and owner.__name__ not in ALWAYS
            ):
                # Leave custom ops and similar callables unwrapped so the user-code checks can see them.
                setattr(
                    owner, name, before[name] if _hidden(before.get(name)) else _either(owner, name, before.get(name))
                )
            if owner.__name__ in PARTS and name in ("forward", "_sample_rollout"):
                setattr(owner, name, _checked(owner, name))
