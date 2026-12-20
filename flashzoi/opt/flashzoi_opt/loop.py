"""Prediction loop for modes other than `off`, writing outputs on background threads."""

from __future__ import annotations

import time

import numpy as np

from . import inputs, outputs, report, stock_pred
from . import settings as _settings


class OutputDrift(RuntimeError):
    """Raised when a prediction has an unexpected shape or dtype."""


WRITERS = 2  # Maximum number of concurrent output writes.


def kit_route():
    """Return `predict_tracks_fast` from the helper module if it is imported, else None."""
    import sys
    from . import stack

    m = sys.modules.get(stack.HELPER_MODULE)
    return getattr(m, "predict_tracks_fast", None) if m is not None else None


def predict_item(
    models, x_uint8: np.ndarray, settings: _settings.Settings = _settings.DEFAULT, device: str = "cuda"
) -> tuple:
    """Return one item's prediction and the elapsed seconds."""
    import torch

    xt = inputs.to_device_tensor(x_uint8, device)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    slices = settings.track_slice()
    route = kit_route()
    t0 = time.perf_counter()
    with torch.autocast(settings.autocast):
        if route is not None:
            y = route(models, xt, slices, host_order="C")
        else:
            from borzoi_pytorch.pytorch_borzoi_helpers import predict_tracks

            y = predict_tracks(models, xt, slices)
    wall = time.perf_counter() - t0
    from . import stack

    stack.note_helper_call()
    y = np.asarray(y)
    expected = settings.output_shape(len(models))
    if tuple(y.shape) != tuple(expected) or str(y.dtype) != _settings.OUTPUT_DTYPE:
        raise OutputDrift(f"predict_tracks returned {y.shape} {y.dtype}, expected {expected} {_settings.OUTPUT_DTYPE}")
    return y, wall


def run_items(
    models, items, out_dir: str, settings: _settings.Settings = _settings.DEFAULT, device: str = "cuda"
) -> dict:
    """Predict every item and return a dict of `items`, `ok` and `failed` counts."""
    from concurrent.futures import ThreadPoolExecutor

    items, counts = list(items), {"items": 0, "ok": 0, "failed": 0}
    stock_pred.keep_manifest(out_dir)
    columns, stale = stock_pred.note_earlier_results(out_dir, items, settings.tracks, report.PREFIX)
    pending = []

    def _reap(block_until: int):
        while pending and (len(pending) > block_until or pending[0][2].done()):
            item, wall, fut = pending.pop(0)
            try:
                row = fut.result()
                row.update(tracks=columns, wall_s=round(float(wall), 4), ok=True)
                outputs.append_row(out_dir, row)
                report.emit(report.pred_line(item, wall))
                report.note_item(True)
                counts["ok"] += 1
            except Exception as e:  # noqa: BLE001
                outputs.append_row(out_dir, {"item": item, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                report.emit(f"{report.PREFIX} FAILED {item}: {type(e).__name__}: {str(e)[:300]}")
                report.note_item(False)
                counts["failed"] += 1

    with ThreadPoolExecutor(max_workers=WRITERS, thread_name_prefix="flashzoi-writer") as writers:
        for item, path in items:
            counts["items"] += 1
            _reap(block_until=WRITERS - 1)
            try:
                x = inputs.load_onehot(path)
                y, wall = predict_item(models, x, settings, device)
                if item in stale:
                    outputs.append_row(out_dir, {"item": item, **stock_pred.REPLACING})
                pending.append((item, wall, writers.submit(outputs.write_item, out_dir, item, y)))
                del y
            except Exception as e:  # noqa: BLE001
                outputs.append_row(out_dir, {"item": item, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                report.emit(f"{report.PREFIX} FAILED {item}: {type(e).__name__}: {str(e)[:300]}")
                report.note_item(False)
                counts["failed"] += 1
        _reap(block_until=0)
    return counts
