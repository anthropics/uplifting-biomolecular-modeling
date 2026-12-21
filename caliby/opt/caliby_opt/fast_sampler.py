"""Decide whether a Potts sampler call can use the fast sampler."""

import contextlib
import contextvars
import gc
import os
import sys
import threading
from typing import Optional

from opt_core.oom import is_oom

from . import report

SWITCH = "CALIBY_FAST_SAMPLER"
OTHER_SAMPLER = "other_sampler"
CONSTRAINED = contextvars.ContextVar("constrained", default=False)
_GPU_LOCKS = {}
_RECORDING = threading.RLock()  # PyTorch can record only one graph at a time, and can't empty its cache meanwhile.
_graph_failed = False


class GraphError(RuntimeError):
    """A CUDA graph couldn't be recorded."""


def refusal(
    proposal: str, rejection_step: bool, differentiable_penalty: bool, is_cuda: bool, return_trajectory: bool = False
) -> Optional[str]:
    """Return None if the fast sampler can run, else the fallback reason."""
    if proposal != "dlmc" or rejection_step or not differentiable_penalty or return_trajectory:
        return OTHER_SAMPLER
    if not is_cuda:
        return "the model is on the CPU"
    return None


def note_stock(reason: str) -> None:
    """Report that this call falls back to the upstream sampler."""
    if reason == OTHER_SAMPLER:
        from .script_patches import gated

        gated(SWITCH, "other_sampler")
        return
    report.lose(reason, SWITCH)


def gpu_lock(device):
    """Return the lock by which threads take turns on a GPU, since we rewind and record its random generator."""
    return _GPU_LOCKS.setdefault(sys.modules["torch"].cuda.current_stream(device).device, threading.RLock())


def own_stream(device):
    """Return a stream to record on. PyTorch reuses the streams of each priority, so avoid those that scripts use."""
    return sys.modules["torch"].cuda.Stream(device=device, priority=-2)


def empty_cache() -> None:
    with _RECORDING:
        sys.modules["torch"].cuda.empty_cache()


def repeat_without(switches: tuple, device, call):
    """Return `call()`. If it runs out of GPU memory or can't record a graph, repeat it without these optimizations."""
    import torch

    if torch.device(device).type != "cuda":
        return call()
    with gpu_lock(device):
        levels = {name: os.environ[name] for name in switches if os.environ.get(name, "0") != "0"}
        if not levels:
            return call()
        draws = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        try:
            return call()
        except RuntimeError as error:
            if not (isinstance(error, GraphError) or is_oom(error)):
                raise
            why = str(error) if isinstance(error, GraphError) else "the GPU ran out of memory"
        report.lose(f"{why}, so this step is being repeated as the original does it", *levels)
        getattr(sys.modules.get("caliby.api"), "_X_PP_MODELS", {}).clear()  # Upstream keeps no Protpardelle model.
        torch.cuda.synchronize(device)
        gc.collect()
        empty_cache()
        torch.set_rng_state(draws[0])
        torch.cuda.set_rng_state(draws[1], device)
        os.environ.update(dict.fromkeys(levels, "0"))
        try:
            return call()
        finally:
            os.environ.update(levels)


def with_fallback(call, batch: dict, sampling_inputs: dict):
    """Run `call` on a batch, with upstream's sampler if ours can't finish."""
    entries = dict(batch), dict(sampling_inputs)

    def attempt():
        # An attempt replaces entries of both dicts, but changes none of their tensors.
        for now, before in zip((batch, sampling_inputs), entries):
            now.clear()
            now.update(before)
        return call(batch, sampling_inputs=sampling_inputs)

    # For these batches upstream builds two dense J tensors, first on the host. Don't try that if they can't fit.
    device, (count, length) = batch["restype"].device, batch["restype"].shape[:2]
    gaussian = (sampling_inputs.get("gaussian_conformers_cfg") or {}).get("noise_std")
    constrained = sampling_inputs.get("symmetry_pos") is not None
    dense = 1 if "tied_sampling_ids" in batch else count * bool(gaussian or constrained)
    if dense and device.type == "cuda" and 2 * dense * (22 * length) ** 2 * 4 > free_memory(device):
        return repeat_without((), device, attempt)
    return repeat_without((SWITCH, "CALIBY_FAST_POTTS_PARAMS", "CALIBY_X_MULTISEQ"), device, attempt)


@contextlib.contextmanager
def capture(graph, stream):
    global _graph_failed
    import torch

    gpu, pool = stream.device.index, torch.cuda.graph_pool_handle()
    with _RECORDING:
        try:
            with torch.cuda.stream(stream), torch.cuda.graph(graph, pool, stream, capture_error_mode="thread_local"):
                yield
        except RuntimeError as error:
            # After an interrupted capture, PyTorch's allocator and generator still act as if it were going on.
            with contextlib.suppress(AttributeError, RuntimeError):
                torch._C._cuda_endAllocateCurrentStreamToPool(gpu, pool)
                torch._C._cuda_releasePool(gpu, pool)
            generator = torch.cuda.default_generators[gpu]
            generator.graphsafe_set_state(generator.clone_state())
            first = error.__context__ or error  # This may be an interrupt, or an error of the user's own.
            if is_oom(error) or not (isinstance(first, RuntimeError) and "CUDA" in str(first)):
                raise
            _graph_failed = True
            raise GraphError(f"a CUDA graph couldn't be recorded ({error})") from error
        finally:
            stream.synchronize()


def is_patched(switch: str = SWITCH) -> bool:
    from .script_patches import calls_a_torch_patch, gated, is_shipped

    potts = sys.modules.get("caliby.model.seq_denoiser.denoisers.seq_design.potts")
    # Detect user patches that the fast sampler could bypass.
    for name in ("_potts_proposal_dlmc", "_compute_potts_energy_reduced"):
        if (function := getattr(potts, name, None)) and not (is_shipped(function) and function.__name__ == name):
            return gated(switch, "other_sampler")
    return gated(
        switch, "other_sampler" if potts and calls_a_torch_patch(potts.__name__, "chroma.layers.complexity") else None
    )


def may_capture(penalty) -> bool:
    """Return whether a CUDA graph may capture this penalty function.

    Custom penalties are not captured because they may change between sweeps.
    """
    from .script_patches import gated, is_shipped, replaced

    if _graph_failed:
        return False
    # Capturing this graph needs PyTorch's native allocator.
    if gated(SWITCH, None if sys.modules["torch"].cuda.get_allocator_backend() == "native" else "other_allocator"):
        return False
    return not gated(
        SWITCH,
        "own_penalty"
        if penalty is not None and (not is_shipped(penalty) or replaced("chroma.layers.complexity"))
        else None,
    )


def is_exact() -> bool:
    from .activate import status

    return status().get("mode") == "exact"


def by_neighbor() -> bool:
    """Return whether to sum a sparse J by neighbor, as upstream does without a constraints file."""
    return not CONSTRAINED.get() and is_exact()


def free_memory(gpu) -> int:
    cuda = sys.modules["torch"].cuda
    free, total = cuda.mem_get_info(gpu)
    if cuda.get_allocator_backend() != "native":  # Other allocators may not report what they have cached.
        return total
    return free + cuda.memory_reserved(gpu) - cuda.memory_allocated(gpu)


def _sequences_that_fit(J, memory: int) -> int:
    """Return how many sequences fit in `memory` bytes."""
    _, length, neighbors, states, _ = J.shape
    field = J.nbytes // (neighbors * states)
    # Each sequence gets a copy of J or an N x N buffer, and its temporaries.
    each = (J.nbytes if neighbors == length or by_neighbor() else length * field) + (2 * neighbors + 400) * field
    return int(0.8 * memory - 3 * J.nbytes) // each


def too_large(switch: str, J) -> bool:
    from .script_patches import gated

    total = sys.modules["torch"].cuda.get_device_properties(J.device).total_memory
    return gated(switch, "large_batch" if _sequences_that_fit(J, total) < 1 else None)


def groups_that_fit(J, n_seqs: int):
    """Yield near-equal batch sizes that fit in memory."""
    groups = -(-n_seqs // max(1, _sequences_that_fit(J, free_memory(J.device) + J.nbytes)))
    for i in range(groups):
        yield (n_seqs + i) // groups
        if groups > 1:
            empty_cache()
