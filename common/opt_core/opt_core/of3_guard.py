# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Guards around each OpenFold3 fold, used in every mode except `off`."""

from __future__ import annotations

import functools
import sys
import types
import weakref

from . import changes, of3_users_code
from ._pystack import padded_call
from .gates import in_turn

KEPT = {
    "_opt_core_trimul", "_apb_lnproj", "_of3opt_cast16", "_of3opt_adaln_w", "_of3opt_cond_w", "_of3opt_dit_glue_w",
    "_of3opt_templ_embed_w", "_of3v2_trans_w", "_of3v2_triatt_w", "_of3v2_trimul_w", "_of3opt_stamp", "_graphed_step",
}
USERS_GRAPH = False  # Whether a script has captured part of the model in a CUDA graph of its own.
OF_SAMPLER = ("of3_graphs", "of3t_paircache", "opt_core.of3_sampler.rollout_memo", "opt_core.of3_sampler.atom_window")
GRAPHS = (*OF_SAMPLER, "opt_core.of3_trunk.trunk_graph")
KEEPERS = (*GRAPHS, "openfold3_opt.of3_transition", "openfold3_ob0_opt.of3_transition", "opt_core.of3_scripts")
ONLY_PREDICTS = (
    "This kit doesn't support training, or gradients of weights in mode big. Call model.eval() and use "
    "torch.no_grad(), or use mode off."
)


@functools.lru_cache(None)
def _note_once() -> None:
    print(
        "[opt_core] NOTE no weight or input requires a gradient, so this prediction runs without gradients. "
        "For gradients of other tensors, use mode off.",
        file=sys.stderr,
    )


@functools.lru_cache(None)
def _warn_of_steering() -> None:
    print(
        "[opt_core] WARNING: if your code steers the model, it can magnify this mode's rounding, so structures can "
        "differ from mode off's.",
        file=sys.stderr,
    )


def _layers(model) -> list:
    from .of3_scripts import in_a_script

    return of3_users_code.layers_of(model) if in_a_script() else []


def _weights(layers: list) -> list:
    return [w for layer in dict.fromkeys(layers) for w in layer._parameters.values() if w is not None]


def _stamps(layers: list) -> tuple:
    """Return each weight's address and version, plus a checksum of all weights.

    The checksum catches writes through .data, which change neither address nor version.
    """
    weights = _weights(layers)
    return [(w.data_ptr(), w.is_inference() or w._version) for w in weights], changes.sums(weights)


def _identity(model, gradients: bool) -> list:
    import torch

    from .of3_scripts import in_a_script

    of_weights = gradients and "of3_offload" in sys.modules and any(w.requires_grad for w in model.parameters())
    if model.training or of_weights or gradients and not in_a_script():
        raise RuntimeError(ONLY_PREDICTS)
    if torch.is_grad_enabled() and not gradients:
        _note_once()
    # Track the storage, since Lightning may move weights off the GPU and back to the same address.
    storage = weakref.ref(next(model.parameters()).untyped_storage())
    # Track inference mode, since buffers made in inference mode can't be filled outside it.
    return [weakref.ref(model), storage, torch.is_inference_mode_enabled()]


def _release(*keepers: str) -> None:
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    for name in keepers:
        if name in sys.modules:
            sys.modules[name].release()


def _drop_graphs_with_workspaces() -> None:
    """Drop CUDA graphs when cuBLAS workspaces are freed, since the graphs still write there."""
    import torch

    def clear():
        _release(*GRAPHS)
        stock_clear()

    if stock_clear := getattr(torch._C, "_cuda_clearCublasWorkspaces", None):
        torch._C._cuda_clearCublasWorkspaces = clear


@functools.lru_cache(None)
def _hold_random_state(device):
    """Create the shared CUDA graph RNG state outside inference mode and keep it alive.

    Before torch 2.12, a state created in inference mode breaks later graphs run outside it.
    """
    import torch

    if (
        device.type == "cuda"
        and torch.__version__ < "2.12"
        and hasattr(graph := torch.cuda.CUDAGraph(), "register_generator_state")
    ):
        with torch.inference_mode(False):
            graph.register_generator_state(torch.cuda.default_generators[device.index])
        return graph


def _forget(model) -> None:
    _release(*KEEPERS)
    if native := sys.modules.get("opt_core.kernels.trimul.native"):
        with native._LOCK:
            for final in [f for cache in native._SHARED.values() for f in list(cache.finals.values())]:
                final.detach()  # Detach so the finalizer doesn't keep its cache alive until the weights are freed.
            native._SHARED.clear()
            if not USERS_GRAPH:  # Our own graphs, which also read these, were released above.
                native._CAPTURED_WEIGHTS.clear()
    for layer in model.modules():
        for name in KEPT & vars(layer).keys():
            delattr(layer, name)


def install(model_class, exact: bool) -> None:
    """Patch the model to reject training and drop caches when weights change."""
    from . import of3_scripts

    # `most` is the tensor size above which confidence heads run per sample. PyTorch's layer_norm is
    # wrong above 2**32 elements, and kernels outside `exact` mode use 32-bit offsets.
    most, last, inside = 2**32 if exact else 2**31 - 1, None, False

    def guarded(method):
        @functools.wraps(method)
        def call(model, batch, *args, **keywords):
            import torch

            nonlocal last, inside
            if inside:
                return method(model, batch, *args, **keywords)
            if fractional := any(
                x.ne(x.bool()).any() for name, x in batch.items() if name in ("token_mask", "atom_mask")
            ):
                more = (
                    " The kit treats every layer as changed by your code, which takes more time and memory."
                    * of3_scripts.in_a_script()
                )
                print(
                    "[opt_core] WARNING: token_mask or atom_mask has values other than 0 and 1, so the result can be "
                    f"far from mode off's.{more}",
                    file=sys.stderr,
                    flush=True,
                )
            gradients = torch.is_grad_enabled() and any(
                getattr(x, "requires_grad", False)
                for x in (*model.parameters(), *batch.values(), *args, *keywords.values())
            )
            of3_users_code.FRACTIONAL = (fractional or gradients) and of3_scripts.in_a_script()
            # If user code hasn't changed the model, most submodules can skip checks.
            passed = of3_scripts.in_a_script() and not (of3_users_code.changed(model) or of3_users_code.in_scores())
            # Disable fusion if user code may call layers between model stages, except in `big`
            # mode's predictions, which need the fused methods.
            between = (
                of3_scripts.in_a_script()
                and not passed
                and (gradients or "of3_offload" not in sys.modules)
                and of3_users_code.changed(model, *model.children(), deep=False)
            )
            with torch.cuda.device_of(weight := next(model.parameters())), of3_scripts.marked(
                fused=not between, passed=passed, folding=True
            ):
                if layers := _layers(model):
                    _hold_random_state(weight.device)
                now = _identity(model, gradients)
                of3_users_code.GRADIENTS |= gradients
                # User code may have wrapped or replaced the confidence heads.
                found = (x for x in model.aux_heads.modules() if hasattr(x, "per_sample_token_cutoff"))
                heads = next(found, types.SimpleNamespace(per_sample_token_cutoff=0))
                if last not in (None, now):
                    _forget(model)
                if layers:
                    of3_scripts.renew(layers)
                elements = (
                    model.shared.diffusion.no_full_rollout_samples
                    * batch["token_mask"].shape[-1] ** 2
                    * model.shared.c_z
                )
                # A failed fold may leave CUDA graphs without buffers, so the next call clears caches.
                cutoff, last, inside = heads.per_sample_token_cutoff, "failed", True
                try:
                    heads.per_sample_token_cutoff = 0 if elements > most else cutoff
                    # Fractional masks can magnify bfloat16 rounding.
                    wide = fractional and of3_users_code.FRACTIONAL and not exact
                    wide = wide and torch.get_autocast_dtype("cuda") == torch.bfloat16
                    run = torch.autocast("cuda", enabled=False)(method) if wide else method
                    run = run if gradients else torch.no_grad()(run)
                    if not of3_scripts.in_a_script():
                        # Pad Python's call stack, since these wrappers can leave the model's layers
                        # at a depth where calls are slow.
                        run = functools.partial(padded_call, run)
                    made, last = run(model, batch, *args, **keywords), now
                    if of3_scripts.in_a_script() and not (passed or exact or of3_users_code.FRACTIONAL):
                        _warn_of_steering()
                    return made
                finally:
                    heads.per_sample_token_cutoff, inside = cutoff, False

        return call

    of3_scripts.install(model_class)
    for name in ("forward", "run_trunk", "_rollout"):
        setattr(model_class, name, in_turn(guarded(getattr(model_class, name))))
    of3_users_code.watch(sys.modules[model_class.__module__].SampleDiffusion)
    if of3_scripts.in_a_script():
        from .of3_sampler import users_steps

        upstream = sys.modules[model_class.__module__]
        users_steps.install(upstream.SampleDiffusion, upstream.DiffusionModule)
        _drop_graphs_with_workspaces()
