# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run on a GPU older than Ampere, such as the T4, without the kernels that need a newer one."""

import contextlib
import functools
import importlib
import sys

MODEL = "openfold3.projects.of3_all_atom.model"


def without_unsupported(res, environ, cc: str) -> dict:
    from opt_core import lost

    from . import report, restart

    names = [name for name in res.levers if name in restart.GRAPHS + restart.KERNELS + restart.CACHES]
    cost = ". Without them, accuracy can be lower on a few sensitive targets" * ("trimul_v4" in names)
    cause = f"they need compute capability 8.0 or newer, and this GPU has {cc}{cost}"
    lost.go_on(report.PREFIX, res.mode, dict.fromkeys(names, cause))
    return restart.without(names, environ)


def _use_plain_layers(model, always: bool) -> None:
    """Turn off OpenFold3's own kernels. Unless `always`, keep settings that already run on these GPUs."""
    memory = model.settings.memory.eval
    if not always:
        if not (memory.use_deepspeed_evo_attention or memory.use_cueq_triangle_kernels):
            return
        print(
            "[openfold3-opt] WARNING: OpenFold3's DeepSpeed and cuEquivariance kernels can't run on this GPU, so "
            "this run uses its plain layers.",
            file=sys.stderr,
        )
    memory.update(
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        chunk_size=min(memory["chunk_size"] or 128, 128),  # Smaller chunks save memory.
    )
    # With plain layers, larger inputs run out of memory unless the confidence heads take one sample at a time.
    if cutoff := getattr(model.aux_heads, "per_sample_token_cutoff", None):
        # In mode `off`, which `exact` must match, a run fails if it has inputs on both sides of the cutoff.
        model.aux_heads.per_sample_token_cutoff = min(cutoff, 400) if always else 0


def install(tag: str, exact: bool) -> None:
    from opt_core import autoload

    def wrap(build):
        @functools.wraps(build)
        def __init__(model, *args, **keywords):
            build(model, *args, **keywords)
            _use_plain_layers(model, always=not exact)

        return __init__

    autoload.patch_attr_at_import(MODEL, "OpenFold3.__init__", wrap, tag=tag)


def install_in_stock() -> None:
    """Patch the model directly, since mode `off` allows no import hook."""
    with contextlib.suppress(ModuleNotFoundError):
        kind = importlib.import_module(MODEL).OpenFold3
        stock = kind.forward

        @functools.wraps(stock)
        def forward(model, *args, **keywords):
            import torch

            weight = next(model.parameters())
            if weight.is_cuda and torch.cuda.get_device_capability(weight.device) < (8, 0):
                _use_plain_layers(model, always=False)
            return stock(model, *args, **keywords)

        kind.forward = forward
