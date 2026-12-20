# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Retry predictions that run out of GPU memory, or fail inside the kit's model."""

import functools
import gc
import re
import traceback

from . import hoist
from .report import warn

RETRIED = False
STILL_SHORT = 0  # Predictions that ran out of memory in the original code too.
# Modules that the kit's model runs. Its generated code has no module name, so an empty name matches too.
_OURS = re.compile(r"(chai1_(opt|eager|fastln|exactln_serve)|opt_core|torch(?!\.utils\.data)|triton|builtins|)(\.|$)")


def _in_our_model(error) -> bool:
    """Return whether the kit's model raised `error` while running, as opposed to loading its weights."""
    calls = [(f.f_globals.get("__name__", ""), f.f_code.co_name) for f, _ in traceback.walk_tb(error.__traceback__)]
    # A script can interrupt the model with its own exception, for example to enforce a time limit.
    if isinstance(error, TimeoutError) or not (_OURS.match(calls[-1][0]) and _OURS.match(type(error).__module__)):
        return False
    return any(module.startswith("chai1_") and function == "forward" for module, function in calls)


def with_room(fold, stock_fold, esm):
    import torch
    from opt_core.lost import raise_if_from_a_signal
    from opt_core.oom import is_oom

    @functools.wraps(fold)
    def run(*args, **settings):
        global RETRIED, STILL_SHORT
        # Without a seed, save RNG state so a retry starts from the same random state.
        states = (
            [(one, one.get_state()) for one in (torch.default_generator, *torch.cuda.default_generators)]
            if settings.get("seed") is None
            else []
        )
        precomputes = {denoiser: denoiser.n_precompute for denoiser in hoist._LIVE}
        while True:
            try:
                return fold(*args, **settings)
            except Exception as error:
                if broken := not (isinstance(error, RuntimeError) and is_oom(error)):
                    if not _in_our_model(error):
                        raise
                    raise_if_from_a_signal(error)  # A script's time limit may be wrapped in another error.
                    warn(f"the kit failed ({error!r:.300}), retrying with the original chai-lab code, which is slower")
            RETRIED = True
            unloaded = [model.to("cpu") for model in esm._esm_model if next(model.parameters()).is_cuda]
            hoist.release_all(), gc.collect(), torch.cuda.empty_cache()
            for generator, state in states:
                generator.set_state(state)
            for denoiser, before in precomputes.items():
                denoiser.n_precompute = before  # Don't count the failed attempt.
            if broken:
                return stock_fold(*args, **settings)
            if not unloaded:
                warn("out of GPU memory, retrying this prediction with the original chai-lab code, which is slower")
                try:
                    return stock_fold(*args, **settings)
                except RuntimeError as error:
                    STILL_SHORT += is_oom(error)
                    raise
            warn("out of GPU memory, so ESM-2 was unloaded to try again. It will be reloaded for the next new protein")

    return run


def as_stock(fold, chai1, stock_loader):
    """Wrap `fold` to use chai-lab's original modules and full FP32 matmul precision.

    TF32 would round the atom coordinates, so keep it disabled here.
    """
    import torch

    def run(*args, **settings):
        loader, precision = chai1.load_exported, torch.get_float32_matmul_precision()
        try:
            chai1.load_exported = stock_loader
            torch.set_float32_matmul_precision("highest")
            result = fold(*args, **settings)
        finally:
            chai1.load_exported = loader
            torch.set_float32_matmul_precision(precision)
        for denoiser in hoist._LIVE:
            denoiser.n_precompute += 1  # hoist.verdict expects one for each completed prediction.
        return result

    return run
