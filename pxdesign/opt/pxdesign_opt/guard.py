# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fall back to upstream's sampler and denoiser for calls the optimizations can't handle.

Calls are serialized by a lock because the optimizations keep state in globals.

The optimizations reimplement parts of upstream's denoiser.
"""

import contextlib
import functools
import gc
import inspect
import sys
import threading
import traceback

from opt_core.gates import wait_for

from .host import _ALONE, _rebind, went_without
from .registry import LEVER_MODULE
from .rowpipe import RELPE_FEATURES

NAME = "guard"
CUSTOMISED = "customised: the sampler or denoiser has hooks or code that is not from PXDesign"
UPSTREAMS = "the original code, with its original speed and memory use"
KIT = ("pxdesign_opt.", "pxd_hoisting.")
KNOWN = ("protenix.", "pxdesign.", "torch.", *KIT)
SOURCES = (
    "pxdesign.model.generator",
    "protenix.model.utils",
    *(f"protenix.model.modules.{name}" for name in ("diffusion", "embedders", "primitives", "transformer")),
)
HARMLESS = ("_init_params", "reset_parameters", "trunc_normal_init_", "print")
MOST_NORMED = 1 << 32  # Maximum number of elements the pinned torch's layer_norm handles correctly in one call.
_TURN = threading.RLock()


def _foreign(code) -> bool:
    module = str(getattr(code, "__module__", None))
    # Its __code__ may have been swapped.
    if inspect.isfunction(code) and module.startswith(("protenix.", "pxdesign.")):
        name = getattr(code.__code__, "co_qualname", code.__qualname__)
        return (code.__code__.co_filename, name) != (code.__globals__.get("__file__"), code.__qualname__)
    return not module.startswith(KNOWN)


def wrapped(code) -> bool:
    """Return whether `code` or anything it wraps comes from an unexpected module.

    Check a wrapper's __globals__, since functools.wraps copies __module__.
    """
    if not hasattr(code, "__wrapped__"):
        return _foreign(code)
    return wrapped(code.__wrapped__) or not getattr(code, "__globals__", {}).get("__name__", "").startswith(KIT)


def changed(modules, whole=None) -> bool:
    from torch.nn.modules import module

    if (
        module._global_forward_hooks
        or module._global_forward_pre_hooks
        or any((m._forward_hooks and m is not whole) or m._forward_pre_hooks for m in modules)
    ):
        return True
    if any(hasattr(type(m), name) for m in modules for name, x in vars(m).items() if callable(x)):
        return True
    named = (item for owner in {*map(type, modules), *map(sys.modules.get, SOURCES)} for item in vars(owner).items())
    named = ((name, x) for name, x in named if name.islower() and not isinstance(x, type))
    return any(
        wrapped(x)
        for name, x in named
        if name not in HARMLESS and (callable(x) or isinstance(x, functools.partialmethod))
    )


def plain(name, m) -> bool:
    from torch import nn

    kinds = (nn.Identity,) if name.endswith(".drop_path") else (nn.ModuleList, nn.Sequential, nn.ReLU, nn.Sigmoid)
    return type(m) in kinds or type(m).__module__.startswith("protenix.")


def _default(function, name: str):
    return getattr(inspect.signature(function).parameters.get(name), "default", None)


def needs_upstream(sampler, net, inputs):
    import torch
    from torch import nn

    modules = dict(net.named_modules()) if isinstance(net, nn.Module) else {"": net}
    if (
        _foreign(sampler)
        or hasattr(sampler, "__wrapped__")
        or not all(plain(*named) for named in modules.items())
        or changed(modules.values(), net)
    ):
        return CUSTOMISED
    # The optimizations assume `use_conditioning` defaults to True.
    if _default(net.forward, "use_conditioning") is not True:
        return CUSTOMISED
    if torch.is_grad_enabled() and (
        net._forward_hooks  # A forward hook can introduce a tensor that requires a gradient.
        or torch.utils._pytree.tree_any_only(
            torch.Tensor, lambda x: x.requires_grad, [inputs, *map(vars, modules.values())]
        )
    ):
        return "autograd: gradients are enabled. If you do not need them, call the model under torch.no_grad()"
    return None


def finite(x):
    from . import report

    if not (sound := x.isfinite().reshape(len(x), -1).all(1)).any():
        raise FloatingPointError(
            "every design has NaN or infinite coordinates, so this task's designs weren't written. Check "
            "the weights and the options"
        )
    if not sound.all():
        report.log(
            f"WARNING: this task's samples {(~sound).nonzero().flatten().tolist()} have NaN or infinite "
            "coordinates. Discard them."
        )
    return x


@functools.cache
def _warn_of_hooks() -> None:
    from . import report

    report.log(
        "WARNING: Changes made in a forward hook to the denoiser, its conditioning or gradient mode may not "
        "be detected. Use a forward pre-hook instead, which runs the slower original code."
    )


def _watch(net, arguments):
    """Return a function that tells whether the weights or conditioning may have changed since its last call.

    It misses in-place edits made through `.data`, or to tensors created in inference mode.
    """
    import torch

    features = "ref_pos", "ref_charge", "ref_space_uid", "atom_to_token_idx", *net.atom_attention_encoder.input_feature
    places = [(arguments["input_feature_dict"], name) for name in (*features, *RELPE_FEATURES)]
    places += [(arguments, name) for name in ("s_inputs", "s_trunk", "z_trunk")]
    for path, m in net.named_modules():
        # Skip most of the weights that the sampler's cache doesn't use.
        if path.endswith("_z") or not (path.startswith("diffusion_transformer.") or ".attention." in path):
            places += [(m._parameters, name) for name in m._parameters]
    first, copies = {}, {}

    def edited() -> bool:
        found = False
        for i, (owner, name) in enumerate(places):
            if torch.is_tensor(x := owner.get(name)):
                stamp = x.data_ptr(), x.is_inference() or x._version
                if i not in first:
                    first[i] = stamp, x.detach()  # Keep the tensor, so that its address isn't reused.
                # A hook may edit and restore a tensor on every step, so after its first edit, compare values.
                if not (torch.equal(x, copies[i]) if i in copies else stamp == first[i][0]):
                    found, copies[i] = True, x.detach().clone()
        return found

    edited()
    return edited


@contextlib.contextmanager
def _paused_in_hooks(net, hoist, arguments):
    """Run the denoiser's forward hooks with the user's precision settings and upstream's code."""
    from unittest import mock

    import torch
    from opt_core.precision import policy
    from .precision import _as_now

    own, paused, edited = _as_now(), [], _watch(net, arguments)
    # A hook that reads or sets the precision may mean to control it, so later steps keep its settings.
    names = [f"_{verb}_{what}" for verb in ("get", "set") for what in ("cublas_allow_tf32", "float32_matmul_precision")]
    watched = {name: mock.Mock(wraps=getattr(torch._C, name)) for name in names}

    def uses():
        return sum(function.call_count for function in watched.values())

    def pause(*_):
        if not paused:
            for function in watched.values():
                function.reset_mock()  # Clear recorded calls, which would otherwise accumulate.
        if (ours := own if paused else _as_now()) != own:
            policy.apply(own)
        paused.append((hoist._STATE["cache"], ours, uses()))
        hoist._STATE["cache"] = None

    def resume(*_):
        nonlocal own
        hoist._STATE["cache"], ours, before = paused.pop()
        if paused:  # A hook has called the denoiser and is still running.
            return
        if hoist._STATE["cache"] and edited():
            hoist._STATE["cache"]["_by_ns"].clear(), hoist._STATE.update(cache_active=None)
        if uses() != before or _as_now() != own:
            own = _as_now()
            if own.matmul == "highest" != ours.matmul:
                went_without("tf32", "full precision", "a forward hook read or set the matmul precision")
        elif ours != own:
            policy.apply(ours)

    _warn_of_hooks()
    with mock.patch.multiple(torch._C, **watched), net.register_forward_hook(
        pause, prepend=True
    ), net.register_forward_hook(resume):
        yield


def _retry_with_upstream(levers, stock, net, arguments):
    import numpy as np
    import torch
    from opt_core import gates, lost
    from opt_core.oom import is_oom_text
    from . import stack

    device = arguments["s_inputs"].device
    # A retry can't restore state that user code inside the sampler may hold.
    if device.type != "cuda" or net._forward_hooks or gates.torch_mode() or not inspect.isbuiltin(torch.randn):
        return levers(**arguments)
    generators = np.random.get_state(), torch.cuda.get_rng_state(device)
    try:
        return levers(**arguments)
    except Exception as e:  # noqa: BLE001
        cause = f"{type(e).__name__}: {e}".splitlines()[0].rstrip(".")
        oom = is_oom_text(cause)
        # In a script, other errors may be its own, such as a timeout. Mode big needs less memory than upstream.
        if (stack.status().get("mode") == "big") if oom else (not _ALONE or lost.from_a_signal(e)):
            raise
        traceback.clear_frames(e.__traceback__), gc.collect(), torch.cuda.empty_cache()
        np.random.set_state(generators[0]), torch.cuda.set_rng_state(generators[1], device)
        used = "each such task restarts with the original, slower code"
        if oom:
            went_without("sampler", f"{used}. Mode big uses less memory", "a task did not fit in GPU memory")
            return stock(**arguments)
        with contextlib.suppress(torch.cuda.OutOfMemoryError):  # If upstream doesn't fit, raise the first error.
            x = stock(**arguments)
            went_without("sampler", f"{used}, which can use more memory", cause)
            return x
        raise


def _sample_diffusion(levers, *args, **kwargs):
    from . import stack

    hoist = sys.modules[LEVER_MODULE]
    stock, net = hoist._STATE["stock_sample_diffusion_P"], args[0] if args else kwargs.get("denoise_net")
    with wait_for(_TURN):
        if why := needs_upstream(stock, net, (args, kwargs)):
            went_without("sampler", UPSTREAMS, why)
            return stock(*args, **kwargs)
        hoist.install(net)  # Reinstall on every call, since user code may have reordered the model's blocks.
        call = inspect.signature(stock).bind(*args, **kwargs)
        call.apply_defaults()
        with _paused_in_hooks(net, hoist, call.arguments) if net._forward_hooks else contextlib.nullcontext():
            x = _retry_with_upstream(levers, stock, net, call.arguments)
        return x if stack.status().get("mode") == "exact" else finite(x)


def _in_turn(stock, *args, **kwargs):
    with wait_for(_TURN):
        return stock(*args, **kwargs)


def _layer_norm(stock, norm, x):
    if x.numel() <= MOST_NORMED:
        return stock(norm, x)
    from opt_core.mem.torch_hostpair import ln_rowsplit

    return ln_rowsplit(lambda some: _layer_norm(stock, norm, some), x, MOST_NORMED // 2)


def _only_checked(stock, *args, **kwargs):
    from . import stack

    prediction = stock(*args, **kwargs)
    if stack.status().get("applications"):  # _sample_diffusion() already checks outputs of optimized models.
        return prediction
    if isinstance(prediction, dict) and "coordinate" in prediction and stack.status().get("mode") != "exact":
        finite(prediction["coordinate"])
    return prediction


def fix_layer_norm(_module=None) -> None:
    from protenix.openfold_local.model.primitives import OpenFoldLayerNorm

    _rebind(OpenFoldLayerNorm, "forward", NAME, _layer_norm)


def apply(levers: bool = True) -> None:
    import pxdesign.model.pxdesign as P

    fix_layer_norm()
    if levers:
        _rebind(P, "sample_diffusion", NAME, _sample_diffusion)
        _rebind(P.ProtenixDesign, "main_inference_loop", NAME, _in_turn)
    else:
        from pxdesign.runner.inference import InferenceRunner

        _rebind(InferenceRunner, "predict", NAME, _only_checked)
