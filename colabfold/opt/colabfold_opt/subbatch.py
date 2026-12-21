"""Raise AlphaFold's `subbatch_size` from 4 to 128 when the larger chunks fit in GPU memory.

Outputs may differ slightly from upstream's.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Optional

from opt_core.jax_design import subbatch_policy as _policy

NAME = "SUBBATCH"
STRATEGY = "F7.jax_subbatch"
TARGET_MODULE = "alphafold.model.config"
TARGET_FUNCTION = "model_config"
MARKER = "_colabfold_opt_subbatch"
STOCK_VALUE = 4  # Upstream's `global_config.subbatch_size`.
CHUNK = 128  # Without chunking, extra-MSA attention logits can exhaust GPU memory.
PEAK_POINTS = ((400, 2.24), (1000, 6.62), (1400, 13.79))  # (tokens, peak GiB) at sub-batch 128.
PEAK = _policy.fit_quadratic(PEAK_POINTS, unit=float(2**30), margin=0.10)
NO_TOKENS_SOURCE = "requested:no_tokens"
ROWPAIR_SOURCE = "auto:rowpair"

_STATE: Dict[str, Any] = {
    "enabled": False,
    "calls": 0,
    "value": None,
    "source": None,
    "tokens": None,
    "stock_value": STOCK_VALUE,
    "est_gib": None,
    "device_gib": None,
}
_ORIG: Dict[str, Any] = {"model_config": None, "module": None}


def decide(tokens: Optional[int], device_bytes: Optional[int], n_gpu: int = 1) -> Dict[str, Any]:
    """Choose the sub-batch size from the largest input's token count and the device memory."""
    if int(n_gpu) > 1:
        return {
            "value": CHUNK,
            "source": ROWPAIR_SOURCE,
            "tokens": int(tokens) if tokens is not None else None,
            "stock_value": STOCK_VALUE,
            "est_gib": None,
            "device_gib": round(device_bytes / 2**30, 2) if device_bytes else None,
        }
    if tokens is None:
        return {
            "value": CHUNK,
            "source": NO_TOKENS_SOURCE,
            "tokens": None,
            "stock_value": STOCK_VALUE,
            "est_gib": None,
            "device_gib": round(device_bytes / 2**30, 2) if device_bytes else None,
        }
    d = _policy.choose(
        tokens=int(tokens),
        stock_value=STOCK_VALUE,
        requested="auto",
        device_bytes=device_bytes,
        peak_estimator=PEAK,
        when_device_unknown="stock",
    )
    value = CHUNK if d.source == "auto:fits" else d.value
    return {
        "value": value,
        "source": d.source,
        "tokens": int(tokens),
        "stock_value": STOCK_VALUE,
        "est_gib": round(d.estimated_bytes / 2**30, 2) if d.estimated_bytes is not None else None,
        "device_gib": round(d.device_bytes / 2**30, 2) if d.device_bytes else None,
    }


def fit(tokens: int, mib: Optional[int]) -> None:
    """Recompute the sub-batch size for a new token count and GPU memory in MiB."""
    if mib and tokens:
        _STATE.update(decide(tokens, mib * 2**20))


def _wrap(orig):
    def model_config(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        cfg.model.global_config.subbatch_size = _STATE["value"]
        _STATE["calls"] += 1
        return cfg

    setattr(model_config, MARKER, True)
    model_config.__wrapped__ = orig
    model_config.__doc__ = orig.__doc__
    return model_config


def enable(
    tokens: Optional[int] = None, device_bytes: Optional[int] = None, module=None, n_gpu: int = 1
) -> Dict[str, Any]:
    """Decide the sub-batch size and wrap `model_config` to apply it to models built afterwards."""
    m = module if module is not None else importlib.import_module(TARGET_MODULE)
    cur = getattr(m, TARGET_FUNCTION)
    orig = getattr(cur, "__wrapped__", None) if getattr(cur, MARKER, False) else cur
    dec = decide(tokens, device_bytes, n_gpu=int(n_gpu))
    setattr(m, TARGET_FUNCTION, _wrap(orig))
    _ORIG.update(model_config=orig, module=m)
    _STATE.update(dec)
    _STATE["enabled"] = True
    return dict(dec)


def disable() -> None:
    """Restore upstream's `model_config`."""
    m, orig = _ORIG["module"], _ORIG["model_config"]
    if m is not None and orig is not None:
        setattr(m, TARGET_FUNCTION, orig)
    _STATE["enabled"] = False


def marker_present(module=None) -> Optional[bool]:
    import sys

    m = module if module is not None else sys.modules.get(TARGET_MODULE)
    if m is None:
        return None
    return bool(getattr(getattr(m, TARGET_FUNCTION, None), MARKER, False))


def reset_for_tests() -> None:
    disable()
    _STATE.update(
        enabled=False,
        calls=0,
        value=None,
        source=None,
        tokens=None,
        stock_value=STOCK_VALUE,
        est_gib=None,
        device_gib=None,
    )
    _ORIG.update(model_config=None, module=None)
