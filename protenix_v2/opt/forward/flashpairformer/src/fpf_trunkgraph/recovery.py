"""Recover CUDA allocator and RNG state after a failed CUDA graph capture.

Callers should pass the same `pool` they gave capture_begin, since graph.pool() is unavailable after
a failed capture.
"""

from __future__ import annotations
import sys
import torch

__all__ = [
    "recover_after_failed_capture",
    "release_failed_capture_pool",
    "end_dangling_capture",
    "reset_generator_capture_state",
    "rng_health_probe",
    "allocator_health_probe",
    "clear_pending_cuda_error",
]


def clear_pending_cuda_error() -> str:
    """Clear a pending capture error so the next runtime call succeeds."""
    msgs = []
    for i in range(3):
        try:
            torch.cuda.synchronize()
            break
        except Exception as e:  # noqa
            msgs.append(str(e).splitlines()[0][:80])
    try:
        torch.cuda.current_stream().query()
    except Exception as e:  # noqa
        msgs.append("query:" + str(e)[:60])
    return "clean" if not msgs else ("cleared:" + " | ".join(msgs))


def end_dangling_capture() -> bool:
    try:
        if torch.cuda.is_current_stream_capturing():
            g = torch.cuda.CUDAGraph()
            try:
                g.capture_end()
            except Exception:
                pass
            del g
            return True
    except Exception:
        pass
    return False


def reset_generator_capture_state() -> bool:
    """Clear the CUDA generator's capturing flag with a trivial RNG-free capture."""
    try:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.cuda.synchronize()
            g.capture_begin()
            x = torch.zeros(1, device="cuda")
            x.add_(1)
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        del g
        return True
    except Exception:  # noqa
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return False


LAST_PROBE_ERRORS = {}


def rng_health_probe() -> bool:
    """Check that eager CUDA RNG works, without advancing the generator state."""
    try:
        dev = torch.cuda.current_device()
        cpu_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(dev)
        try:
            torch.rand(1, device="cuda")
            torch.cuda.synchronize()
        finally:
            torch.cuda.set_rng_state(cuda_state, dev)
            torch.random.set_rng_state(cpu_state)
        return True
    except Exception as e:  # noqa
        LAST_PROBE_ERRORS["rng"] = f"{type(e).__name__}: {str(e)[:200]}"
        return False


def _private(name_candidates):
    for n in name_candidates:
        f = getattr(torch._C, n, None)
        if f is not None:
            return f
    return None


def release_failed_capture_pool(graph=None, pool=None, device=None, capture_began=None, capture_ended=False) -> dict:
    """Release the allocator pool of a graph capture that did not complete.

    Call once per failed capture, with `capture_ended=True` if capture_end succeeded. A second
    release can free a shared pool that other graphs still use.
    """
    rep = {"pool_id": None, "end_allocate_to_pool": None, "release_pool": None}
    if capture_ended:
        rep["skipped"] = "capture_end completed: graph owns the pool bookkeeping"
        return rep
    pid = None
    if pool is not None:
        try:
            pid = tuple(pool)
        except TypeError:  # Some torch versions return an opaque pool handle instead of a tuple.
            pid = pool
    elif graph is not None:
        try:
            pid = tuple(graph.pool())
        except Exception as e:  # noqa
            rep["pool_err"] = repr(e)[:120]
    if pid is None or (isinstance(pid, tuple) and len(pid) == 2 and pid[0] == 0 and pid[1] == 0):
        rep["skipped"] = (
            "no pool id (pass pool= the handle given to capture_begin; graph.pool() is "
            "unavailable after a failed capture)"
        )
        return rep
    rep["pool_id"] = str(pid)
    dev = torch.cuda.current_device() if device is None else int(device)
    f_end = _private(("_cuda_endAllocateCurrentStreamToPool", "_cuda_endAllocateToPool"))
    f_rel = _private(("_cuda_releasePool",))
    was_underway = False
    if f_end is not None:
        try:
            f_end(dev, pid)
            was_underway = True
            rep["end_allocate_to_pool"] = "done"
        except Exception as e:  # noqa
            rep["end_allocate_to_pool"] = f"not underway ({str(e)[:80]})"
    else:
        rep["end_allocate_to_pool"] = "unavailable in this torch"
    # Release only if beginAllocateToPool ran and incremented the pool's use count.
    do_release = bool(capture_began) or was_underway
    if f_rel is not None and do_release:
        try:
            f_rel(dev, pid)
            rep["release_pool"] = "done"
        except Exception as e:  # noqa
            rep["release_pool"] = f"error ({str(e)[:80]})"
    elif f_rel is None:
        rep["release_pool"] = "unavailable in this torch"
    else:
        rep["release_pool"] = "skipped (capture never began allocating to the pool)"
    return rep


def allocator_health_probe() -> bool:
    try:
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        x = torch.empty(1024, device="cuda")
        del x
        torch.cuda.empty_cache()
        return True
    except Exception as e:  # noqa
        LAST_PROBE_ERRORS["allocator"] = f"{type(e).__name__}: {str(e)[:200]}"
        return False


def recover_after_failed_capture(
    graph=None,
    pool=None,
    device=None,
    capture_began=None,
    capture_ended=False,
    raise_if_unhealthy: bool = True,
    log=sys.stderr,
) -> dict:
    rep = {"dangling_capture_ended": end_dangling_capture()}
    rep["cuda_error_state"] = clear_pending_cuda_error()
    rep["pool"] = release_failed_capture_pool(
        graph=graph, pool=pool, device=device, capture_began=capture_began, capture_ended=capture_ended
    )
    rep["generator_recovered"] = reset_generator_capture_state()
    rep["allocator_healthy"] = allocator_health_probe()
    rep["rng_healthy"] = rng_health_probe()
    if not (rep["rng_healthy"] and rep["allocator_healthy"]):
        rep["generator_recovered"] = reset_generator_capture_state() or rep["generator_recovered"]
        rep["allocator_healthy"] = allocator_health_probe()
        rep["rng_healthy"] = rng_health_probe()
    rep["healthy"] = bool(rep["rng_healthy"] and rep["allocator_healthy"])
    if not rep["healthy"]:
        rep["probe_errors"] = dict(LAST_PROBE_ERRORS)
    if log is not None:
        print(f"[fpf recovery] after failed capture: {rep}", file=log, flush=True)
    if raise_if_unhealthy and not rep["healthy"]:
        raise RuntimeError(
            f"The CUDA random number generator or memory allocator is unusable after a failed graph capture ({rep}). "
            "Cannot continue because outputs would not match the original Protenix."
        )
    return rep
