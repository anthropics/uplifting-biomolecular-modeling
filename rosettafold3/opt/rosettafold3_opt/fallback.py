# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""On single-GPU runs, fall back to upstream's code when an optimization fails."""

from __future__ import annotations

import contextlib
import gc
import os
import re
import sys
import traceback
from pathlib import Path

from . import changes, confhoist, prefetch
from .scripts import COMMAND, as_stock
from .swaps import Swaps, replaced

RESCUE = Swaps()
STATE = {"mode": None}


def cost(mode: str, on_gpu: bool) -> str:
    """Say what the user loses when upstream's code runs."""
    lost = (
        "It lacks this mode's memory savings, so a large input may run out of memory."
        if mode == "big"
        else "This is slower."
    )
    if mode == "exact":
        return lost
    if on_gpu:
        return f"{lost} This mode's bug fixes still apply to an unmodified model."
    return f"{lost} It also rounds atom positions, so bond lengths are less accurate."


def cause(error: BaseException) -> str:
    from . import _core

    return " ".join(_core.load("lost").hide_secrets(f"{type(error).__name__}: {error}").split())[:300]


def give_up(why: str, on_gpu: bool = True) -> None:
    changes.FAILED.append(why)
    as_stock(f"{why}, so the original code runs from here on", cost(STATE["mode"], on_gpu))


def undo() -> None:
    """Turn the optimizations back on, as upstream's code failed too."""
    changes.FAILED.clear()
    as_stock.cache_clear()
    print(
        "[rosettafold3-opt] NOTE the original code failed too, so later predictions use the optimizations again",
        file=sys.stderr,
        flush=True,
    )


def in_kernel(error: BaseException) -> bool:
    return bool(re.search("/opt_core/(kernels|ops|attn)/|/opt/forward/|/rowpair/tri|/dtk.py", _source(error)))


def _source(error: BaseException) -> str:
    """Return the file of the optimization that raised `error`, or "" if none did."""
    import opt_core
    from opt_core.lost import from_a_signal

    here = Path(__file__).resolve().parent
    ours = here, here.parent / "forward", Path(opt_core.__file__).resolve().parent
    frames = [frame for frame, _ in traceback.walk_tb(error.__traceback__)]
    if isinstance(error, TimeoutError) or from_a_signal(error):
        return ""
    for frame in reversed(frames):
        name, file = str(frame.f_globals.get("__name__")), Path(frame.f_code.co_filename).resolve()
        graphs = name == "torch.cuda.graphs" or frame.f_code.co_name == "_sample_diffusion_predrawn"
        if graphs or any(map(file.is_relative_to, ours)):
            return str(file)
        # The error came from a layer or hook deeper in the stack than our code.
        if name.startswith(("rf3.", "foundry.", "torch.nn.modules.module")):
            break
    return ""


def rewinder():
    """Return a function that restores the present random state and CUDA stream."""
    import torch

    on_host, on_gpu, stream = prefetch.rng_get(), torch.cuda.get_rng_state(), torch.cuda.current_stream()

    def rewind():
        torch.cuda.set_stream(stream)  # A failed CUDA graph capture can leave its own stream current.
        prefetch.rng_set(on_host)
        torch.cuda.set_rng_state(on_gpu)

    return rewind


def recovers(error: Exception, layer) -> bool:
    """Where the whole prediction can't be repeated, switch to upstream's code if `layer` alone can be."""
    import torch
    from opt_core.lost import raise_if_from_a_signal
    from opt_core.oom import is_oom

    try:
        raise_if_from_a_signal(error)
    except BaseException as limit:
        # Break cycles that would keep the interrupted fold's tensors alive.
        error = limit.__context__ = None
        traceback.clear_frames(limit.__traceback__)
        raise
    if changes.CALL.repeatable or is_oom(error) or not _source(error) or changes.has_user_code(layer):
        return False
    if not torch.cuda.is_initialized() or torch.cuda.is_current_stream_capturing():
        return False
    torch.cuda.synchronize()  # Raises if the GPU has faulted.
    give_up(f"an optimization failed ({cause(error)})")
    changes.CALL.fast = frozenset()
    changes.drop_caches(layer)
    return True


@RESCUE(changes.MODEL, "RF3.forward")
@RESCUE(changes.MODEL, "RF3WithConfidence.forward")
def forward(stock, self, *args, **kwargs):
    import torch
    from opt_core.oom import is_oom

    if changes.first_look(self):
        changes.install_once()
        with changes.checked(self, self.inference_sampler):
            return forward(stock, self, *args, **kwargs)
    if not changes.FAILED:
        # A retry would call a script's hooks twice, so `recovers` repeats only the failed layer.
        if changes.CALL.wary or changes.CALL.custom and not COMMAND or not torch.cuda.is_initialized():
            return stock(self, *args, **kwargs)
        rewind, changes.CALL.repeatable = rewinder(), True
        try:
            return stock(self, *args, **kwargs)
        except Exception as error:
            full = is_oom(error)
            # Re-raise OOM in `big` mode, since upstream's code needs even more memory.
            if not (STATE["mode"] != "big" if full else _source(error)):
                raise
            torch.cuda.synchronize()  # Raises if the GPU has faulted.
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                traceback.print_exc()
            give_up(
                "the GPU ran out of memory with the optimizations on"
                if full
                else f"an optimization failed ({cause(error)})"
            )
        rewind()
        changes.drop_caches(self)
        gc.collect()
        torch.cuda.empty_cache()
    changes.install_once()
    with changes.checked(self), replaced(changes.CALL, "wary", True), contextlib.ExitStack() as stack:
        stack.callback(confhoist.STATE.update, fastln=confhoist.STATE["fastln"])
        confhoist.STATE["fastln"] = False
        return stock(self, *args, **kwargs)


def tell_pred(error: Exception) -> None:
    """On several GPUs, log the line that makes pred start again without the kernels."""
    if "ROWPAIR_RANK" in os.environ:
        print(f"[rosettafold3-opt] KERNEL FAILED {cause(error)}", file=sys.stderr, flush=True)


def arm(rep: dict, install_watch) -> None:
    STATE["mode"] = rep["row"]
    if rep["n_gpu"] == 1:
        RESCUE.watch(rep, install_watch)
