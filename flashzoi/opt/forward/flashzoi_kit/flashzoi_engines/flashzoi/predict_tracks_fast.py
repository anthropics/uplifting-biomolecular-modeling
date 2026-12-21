"""Drop-in for `borzoi_pytorch.pytorch_borzoi_helpers.predict_tracks` (borzoi-pytorch 0.5.1 @
8a05eb15, pytorch_borzoi_helpers.py:4-13) that returns the same array.

Upstream copies each model's full output to pageable host memory, then slices:

    yh = models[k](seq[None, ...])[:, None, ...].numpy(force=True)[:, :, slices] # helpers.py:8

This version slices on the GPU where possible and copies to page-locked memory on a side stream
while the next model runs.
"""

from __future__ import annotations

import contextlib
import functools
import sys

import numpy as np
import torch

__all__ = ["predict_tracks_fast"]


def _device_index(slices, n: int):
    """Return ("slice" | "gather", index) to select tracks on the GPU, or ("host", None)."""
    if isinstance(slices, slice):
        if slices.step is None or slices.step > 0:
            return "slice", slices
        return "host", None
    if isinstance(slices, (int, np.integer)):
        return "host", None
    try:
        idx = np.asarray(slices)
    except Exception:  # noqa: BLE001
        return "host", None
    if idx.ndim == 1 and idx.size and np.issubdtype(idx.dtype, np.integer):
        idx = idx.astype(np.int64)
        if (idx >= n).any() or (idx < -n).any():
            raise IndexError(f"track index out of range for axis of length {n}")
        return "gather", np.where(idx < 0, idx + n, idx)
    return "host", None


_RESULT_POOLS = {}
_PINNING_FAILED = []
DIRECT_POOL_KIND = "registered"


LAST_CALL = {}


def _result_pool(kind: str):
    if kind not in _RESULT_POOLS:
        from .result_pool import ResultPool

        _RESULT_POOLS[kind] = ResultPool(kind=kind, cap=4)
    return _RESULT_POOLS[kind]


HOST_ORDERS = ("stock", "C")


def _again_without_graphs(call):
    """Retry once without CUDA graphs if the GPU runs out of memory.

    The models' CUDA graphs may fit but leave no room to copy the results.
    """

    @functools.wraps(call)
    def twice(models, *args, **kw):
        try:
            return call(models, *args, **kw)
        except torch.cuda.OutOfMemoryError:
            runners = [r for m in models if (r := getattr(m, "_flashzoi_kit_runner", None)) and r.graphs]
            if not runners:
                raise
            from .kits.v1_25._changes import LOCK

            with LOCK:
                torch.cuda.synchronize()
                for r in runners:
                    r.graphs, r.graph, r._graph_pool = {}, None, torch.cuda.graph_pool_handle()
                    r.capture_refused[1] = "the GPU's memory ran out"
        print(
            "[flashzoi-opt] WARNING: the GPU's memory ran out, so predict_tracks now runs without CUDA graphs.",
            file=sys.stderr,
            flush=True,
        )
        with LOCK:
            torch.cuda.empty_cache()
        return call(models, *args, **kw)

    return twice


@_again_without_graphs
def predict_tracks_fast(models, sequence_one_hot, slices, *, copy_threads: int = 4, host_order: str = "stock"):
    """Return the same array as `pytorch_borzoi_helpers.predict_tracks`.

    `host_order="C"` requests a C-contiguous array instead of a transposed view.
    """
    if host_order not in HOST_ORDERS:
        raise ValueError(f"host_order={host_order!r} must be one of {HOST_ORDERS}")
    c_order = host_order == "C"
    keeps_the_axes = isinstance(slices, slice) or slices is ... or np.ndim(slices) == 1
    if not (sequence_one_hot.is_cuda and keeps_the_axes) or _PINNING_FAILED:
        from borzoi_pytorch import pytorch_borzoi_helpers as helpers

        predict_tracks = getattr(helpers, "_flashzoi_kit_stock_predict_tracks", helpers.predict_tracks)
        LAST_CALL.update(landing_requested="direct", landing_ran="stock (cpu)", kind=None, overlap=False)
        return predict_tracks(models, sequence_one_hot, slices)
    from concurrent.futures import ThreadPoolExecutor

    main = torch.cuda.current_stream(sequence_one_hot.device)
    # Avoid priority-0 streams, which another thread may be capturing.
    side = torch.cuda.Stream(device=sequence_one_hot.device, priority=-1)
    from .kits.v1_25._wrap import is_one_hot

    window = sequence_one_hot[None, ...]
    window._flashzoi_one_hot = is_one_hot(window)  # Check the one-hot encoding once for all folds.
    n_folds = len(models)
    pend, futures, out = [], [], None
    out_entry, direct_events = None, []
    LAST_CALL.clear()
    LAST_CALL.update(landing_requested="direct", landing_ran=None, kind=None, overlap=True, host_order=host_order)
    direct_ok = True
    pool, shapes = None, set()

    def _land(k, ev, buf, sl):
        ev.synchronize()
        src = buf.numpy() if sl is None else buf.numpy()[:, :, sl]
        np.copyto(out[:, k : k + 1], src.swapaxes(3, 2) if (c_order and sl is not None) else src)

    try:
        for k in range(n_folds):
            with torch.no_grad():
                y = models[k](window)[:, None, ...].to(window.device)  # The streams above are on the input's GPU.
                kind, idx = _device_index(slices, y.shape[2])
                if kind == "slice":
                    ys = y[:, :, idx]
                elif kind == "gather":
                    ys = y.index_select(2, torch.as_tensor(idx, device=y.device))
                else:
                    ys = y
            shapes.add((np.empty((1, ys.shape[2]))[:, slices].size if kind == "host" else ys.shape[2], ys.shape[3]))
            if len(shapes) > 1:
                raise ValueError(f"the models give different numbers of (tracks, bins): {sorted(shapes)}")
            dtype = ys.new_empty(0, device="cpu").numpy().dtype  # Output dtype is float32 unless a hook has changed it.
            # Widen the result when folds differ in dtype, matching upstream's np.concatenate output.
            if out is not None and not np.can_cast(dtype, out.dtype):
                side.synchronize()
                for f in futures:
                    f.result()
                out, out_entry, direct_ok, direct_events = out.astype(np.result_type(out.dtype, dtype)), None, False, []
            if c_order and kind != "host":
                ys = ys.transpose(2, 3).contiguous()
                if len(pend) >= 2:
                    pend[-2][0].synchronize()
                    pend[-2] = (pend[-2][0], None, None)
            sl = None if kind != "host" else slices
            if direct_ok and (kind == "host" or not ys.numel()):
                direct_ok = False
            LAST_CALL["kind"] = kind
            if direct_ok:
                from .result_pool import land_direct

                if out_entry is None:
                    try:
                        out, out_entry = _result_pool(DIRECT_POOL_KIND).take(
                            (1, n_folds, ys.shape[2], ys.shape[3]), dtype
                        )
                    except AssertionError as e:
                        _PINNING_FAILED.append(True)
                        print(
                            f"[flashzoi-opt] WARNING: could not pin host memory ({e}). Copying results the "
                            "original, slower way instead.",
                            file=sys.stderr,
                            flush=True,
                        )
                        # Clear the pinning error, which PyTorch raises again at its next launch.
                        with contextlib.suppress(RuntimeError):
                            y.new_zeros(1)
                        return predict_tracks_fast(models, sequence_one_hot, slices)
                    # Fall back to staging buffers if no page-locked result array is free.
                    if out_entry["backing"] != "registered":
                        out, out_entry, direct_ok = None, None, False
                if direct_ok:
                    ev_c = land_direct(out_entry, k, ys, side, main)
                    pend.append((ev_c, y, ys))
                    direct_events.append(ev_c)
                    continue
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=max(1, copy_threads))
            buf = torch.empty(ys.shape, dtype=ys.dtype, device="cpu", pin_memory=True)
            ev_f = torch.cuda.Event()
            ev_f.record(main)
            with torch.cuda.stream(side):
                side.wait_event(ev_f)
                buf.copy_(ys, non_blocking=True)
                ev_c = torch.cuda.Event()
                ev_c.record(side)
            pend.append((ev_c, y, ys))  # Hold the device tensors until their copy completes.
            if out is None:
                n_sel = buf.shape[2] if sl is None else buf.numpy()[:, :, sl].shape[2]
                shape = (
                    (1, n_folds, buf.shape[3], n_sel)
                    if (c_order and sl is not None)
                    else (
                        (1, n_folds, n_sel, buf.shape[3]) if not c_order else tuple([1, n_folds] + list(buf.shape[2:]))
                    )
                )
                out, out_entry = _result_pool("numpy").take(shape, dtype)
            try:
                futures.append(pool.submit(_land, k, ev_c, buf, sl))
            except RuntimeError:  # The pool rejects work after the main thread ends.
                _land(k, ev_c, buf, sl)
        if direct_events:
            for ev in direct_events:
                ev.synchronize()
            pend.clear()
            LAST_CALL["landing_ran"] = "direct"
            return out if c_order else out.swapaxes(3, 2)
        for f in futures:
            f.result()
        pend.clear()
        LAST_CALL["landing_ran"] = "pool" if out_entry is not None else "staging"
        return out if c_order else out.swapaxes(3, 2)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
