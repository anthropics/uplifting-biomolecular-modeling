# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Undo optimizations so a run can continue with upstream's layers."""

from __future__ import annotations

import os
import random
import sys
import traceback

from opt_core.oom import is_oom

_MISSING = object()


def recorder(model):
    """Return a function listing patches made since this call."""
    import torch

    layers, empty_cache = list(model.modules()), torch.cuda.empty_cache
    kinds = {base for kind in set(map(type, layers)) for base in kind.__mro__} - {torch.nn.Module, object}
    modules = [module for name, module in list(sys.modules.items()) if name.startswith("protenix.model.")]
    before = [(owner, dict(vars(owner))) for owner in (*layers, *kinds, *modules)]
    return lambda: [(torch.cuda, "empty_cache", empty_cache)] + [
        (owner, name, was.get(name, _MISSING))
        for owner, was in before
        for name, now in vars(owner).items()
        if now is not was.get(name, _MISSING) and (name in was or callable(now))
    ]


def switcher(patches: list):
    """Return a function that takes `patches` off or puts them back, except any that user code has since replaced."""
    places = [(owner, name, was, vars(owner).get(name, _MISSING)) for owner, name, was in patches]

    def switch(on: bool) -> None:
        for owner, name, theirs, ours in places:
            old, new = (theirs, ours) if on else (ours, theirs)
            if vars(owner).get(name, _MISSING) is old is not new:
                delattr(owner, name) if new is _MISSING else setattr(owner, name, new)

    return switch


def on_default_stream() -> bool:
    import torch

    return torch.cuda.current_stream() == torch.cuda.default_stream()


def upstream_norm_works() -> bool:
    """Return whether upstream's fused LayerNorm gives correct results here.

    It works only on the default stream and does not report failed launches.
    """
    import torch

    if not on_default_stream():
        return False
    norm = sys.modules["protenix.model.triangular.layers"].LayerNorm(128).cuda()
    x = torch.randn(256, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(0)) * 3 + 1
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        found = [norm(x.to(dtype)).float() for dtype in (torch.float32, torch.bfloat16)]
        return all(torch.allclose(y, torch.nn.functional.layer_norm(x, (128,)), atol=0.1) for y in found)


def kernel_failed(error: BaseException | None) -> bool:
    """Return whether Triton failed to build or launch one of our kernels."""
    if error is None or is_oom(error) or isinstance(error, TimeoutError):
        return False
    modules = [frame.f_globals.get("__name__", "") for frame, _ in traceback.walk_tb(error.__traceback__)]
    callers = [caller for caller, called in zip(modules, modules[1:]) if called.startswith("triton.")]
    return not callers[0].startswith(("cuequivariance", "protenix.")) if callers else kernel_failed(error.__cause__)


def raised_in(error: Exception, folder: str) -> bool:
    """Return whether `error` came from code in `folder`, or from a library that it called."""
    frames = [frame for frame, _ in traceback.walk_tb(error.__traceback__)]
    inside = [os.path.realpath(f.f_code.co_filename).startswith(os.path.realpath(folder) + os.sep) for f in frames]
    last = frames[-1].f_globals.get("__name__", "")
    # Another thread can raise a timeout in any frame.
    if not isinstance(error, (RuntimeError, ValueError, TypeError, LookupError, AssertionError, AttributeError)):
        return False
    return inside[-1] or any(inside) and last.startswith(("opt_core", "fpf_", "torch", "triton", "protenix."))


def rewinder():
    import numpy as np
    import torch

    states = random.getstate(), np.random.get_state(legacy=False), torch.get_rng_state(), torch.cuda.get_rng_state()
    restores = random.setstate, np.random.set_state, torch.set_rng_state, torch.cuda.set_rng_state
    return lambda: [restore(state) for restore, state in zip(restores, states)]
