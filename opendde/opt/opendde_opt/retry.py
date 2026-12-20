# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Repeat a prediction that failed in the kit's code, this time with OpenDDE's own."""

import contextlib
import functools
import gc
import random
import re
import sys
import traceback

from opt_core import autoload, lost
from opt_core.oom import is_oom

TAG = "opendde-opt"
LIBRARIES = ("torch", "triton", "numpy", "cuequivariance")
# A GPU fault, or a dead worker, whose error can surface at any line.
NO_RETRY = re.compile("illegal|misaligned address|assert triggered|launch failure|DataLoader worker")
# All of the kit's modules outside opt_core and opendde_opt count as kernels too.
KERNEL_MODULE = re.compile(r"opt_core\.(kernels|attn|mem\.rowpair\.trimul_fused)\b|(?!opt_core\b|opendde_opt\b)")
RETRIED = {}  # Job name -> why it was repeated.
FINISHED, SHORT_OF_MEMORY = set(), set()  # Job names.


def _out_of_memory(error: BaseException) -> bool:
    """Like `is_oom`, but also for Triton's and cuBLAS's errors."""
    return is_oom(error) or bool(re.search("out of memory|ALLOC_FAILED", str(error)))


def _raised_by_kit(error: BaseException) -> str | None:
    """Return the kit's module that raised `error`, itself or through a library, or None if it isn't ours to retry."""
    from . import carryon, ownprogram

    if hasattr(error, "_raised_by_kit"):
        return error._raised_by_kit
    if _out_of_memory(error) or isinstance(error, TimeoutError) or NO_RETRY.search(str(error)):
        return None
    for frame, _ in reversed([*traceback.walk_tb(error.__traceback__)]):
        module = str(frame.f_globals.get("__name__"))
        if module.partition(".")[0] in sys.stdlib_module_names or module.startswith(LIBRARIES):
            continue
        if ownprogram._is_in_kit(frame.f_code.co_filename):
            return module
        # Any other code is a library's, unless a user's script is running.
        if module.startswith(("opendde.", "runner.")) or not (carryon._COMMAND or sys.argv[0].endswith("/opendde")):
            return None
    return None


def _judged_first(detach):
    """OpenDDE drops the traceback of any error in its sampler, so note first where it came from."""

    @functools.wraps(detach)
    def detach_traceback(error):
        error._raised_by_kit = _raised_by_kit(error)
        return detach(error)

    return detach_traceback


def _original_code(model):
    """Return a context that runs OpenDDE's own code, or None if the model can't."""
    from . import ownprogram, tp

    layers = list(model.modules())
    if tp.in_rank_process() or ownprogram._HIDDEN | ownprogram._replaced(model, layers):
        return None
    return ownprogram._original_code(layers)


def _saved_random_state(device):
    """Return a function that puts every random generator back as it is now."""
    import numpy
    import torch

    saved = [(random.setstate, random.getstate()), (numpy.random.set_state, numpy.random.get_state())]
    saved.append((torch.set_rng_state, torch.get_rng_state()))
    if getattr(device, "type", None) == "cuda":
        saved.append((functools.partial(torch.cuda.set_rng_state, device=device), torch.cuda.get_rng_state(device)))
    return lambda: [restore(state) for restore, state in saved]


@contextlib.contextmanager
def _closing_pair_stacks():
    """On any error, reset the pair stacks' counters and autocast, as PyTorch skips their hooks on an interrupt."""
    import torch

    enabled, dtype = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    try:
        yield
    except BaseException:
        if kernels := sys.modules.get("odde_arm_t"):
            kernels.STATE.update(in_scope=0, in_conf=0)
            for layer in (layer for model in kernels._MODELS for layer in model.modules()):
                for autocast, _ in vars(layer).pop("_odde_arm_u_ctx", ()):
                    autocast.__exit__(None, None, None)
            torch.set_autocast_enabled("cuda", enabled)
            torch.set_autocast_dtype("cuda", dtype)
        raise


@contextlib.contextmanager
def _caught(errors: list):
    try:
        with _closing_pair_stacks():
            yield
    except StopIteration:  # `_attempt` would turn it into a RuntimeError.
        raise
    except Exception as error:
        if lost.from_a_signal(error):  # A time limit can skip OpenDDE's cleanup, so free the attempt's tensors.
            traceback.clear_frames(error.__traceback__)
            raise  # Never retry after a time limit.
        # Drop this frame from the traceback, or a reference cycle could keep the attempt's tensors alive.
        errors.append(error.with_traceback(error.__traceback__.tb_next))


def _attempt():
    """Yield the context for one attempt, and then raise that attempt's error, if it failed."""
    yield _caught(errors := [])
    if errors:
        raise errors.pop()


def _with_retry(runner, name: str):
    from . import carryon, chunklift, tp

    rewind, lifts = _saved_random_state(getattr(runner, "device", None)), chunklift.STATS["admitted"]
    try:
        return (yield from _attempt())
    except Exception as error:
        # OpenDDE raises an IndexError while it reports an error that has no message.
        if isinstance(error, IndexError) and error.__context__ and not str(error.__context__):
            error = error.__context__
        cause, ours = f"{type(error).__name__}: {error}", _raised_by_kit(error)
        if ours:
            carryon.restart_if_unbuildable(f"{cause}\n{traceback.format_exc()}")
        if ours and tp.in_rank_process() and not FINISHED:
            # Restart only for an error that a kernel raised, or that names the setting to turn one off.
            if KERNEL_MODULE.match(ours) or re.search(r"ROWPAIR_\w+=torch", cause):
                carryon.restart_without_our_kernels("big", tp.LINE_NAME, error, ours=True)
        if ours and (fallback := _original_code(runner.model)):
            why = f"failed in the kit's code ({' '.join(cause.split())[:300]})"
            how = "the original OpenDDE code, which is slower and can use more GPU memory"
        elif _out_of_memory(error) and chunklift.STATS["admitted"] > lifts:
            fallback, why = chunklift.clamped(), "ran out of GPU memory with the kit's larger chunks"
            how = "OpenDDE's own chunks, which are slower"
        else:
            raise
    # Retry outside the handler, whose traceback keeps the first attempt's tensors alive.
    print(f"[{TAG}] WARNING: {name!r} {why}, so it is running again with {how}", file=sys.stderr, flush=True)
    RETRIED[name] = why
    gc.collect()
    sys.modules["torch"].cuda.empty_cache()
    rewind()
    try:
        with fallback:
            return (yield from _attempt())
    except Exception as error:
        if not (ours and _out_of_memory(error)):
            raise
    raise RuntimeError(f"the original code didn't fit on this GPU, and the kit's code failed with\n{cause}")


def _attempts(runner, data):
    """Yield a context in which to call `predict`, and a second one if that call should be repeated."""
    name = data.get("sample_name") if isinstance(data, dict) else None
    try:
        yield from _with_retry(runner, name)
    except Exception as error:
        if _out_of_memory(error) and not isinstance(error, MemoryError):
            SHORT_OF_MEMORY.add(name)
        raise
    FINISHED.add(name)


def _retried(orig):
    @functools.wraps(orig)
    def predict(runner, data, *args, **kwargs):
        for attempt in _attempts(runner, data):
            with attempt:
                result = lost.interruptible(orig)(runner, data, *args, **kwargs)
        return result

    return predict


def install() -> None:
    from . import phase

    patch = functools.partial(autoload.patch_attr_at_import, tag=TAG, name="retry", optional=True)
    patch("opendde.model.opendde", "detach_rank_local_error_traceback", _judged_first)
    # Share the timing wrapper around `predict`, which is missing only if a script imported the runner first.
    if phase._STATE["installed"]:
        phase.attempts = _attempts
    else:
        patch("runner.inference", "InferenceRunner.predict", _retried)
