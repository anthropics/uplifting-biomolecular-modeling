"""Kit v1 with flex attention kernel options chosen per GPU class."""

from __future__ import annotations

import os
import time

from .. import load_kit
from .. import pins
from ..v1 import KitRefused

KIT = "v1.2"
LEVERS = ("class_keyed_A3", "ew1", "attn:A1", "attn:A2", "attn:A3_where_exact", "P1_precast")
TESTED_SHAPES = ((1, 256), (16, 256), (252, 256), (127, 512), (63, 1024), (324, 202))
# `A3` enables the tuned flex attention options on GPUs where outputs stay bit-identical to upstream.
A3_BY_CLASS = {
    "h100": {"A3": True, "cite": "matches the original exactly on H100"},
    "h200": {"A3": True, "cite": "matches the original exactly on H200"},
    "a100": {"A3": False, "cite": "would change results on A100"},
    "b200": {"A3": False, "cite": "would change results on B200"},
    "l40s": {"A3": False, "cite": "would change results on L40S"},
}
_BLANK = {
    "applied": False,
    "size": None,
    "num_warps": None,
    "gpu": None,
    "gpu_class": None,
    "a3": None,
    "a3_cite": None,
    "a3_untested": False,
    "config": None,
    "v1_record": None,
}
_state = dict(_BLANK)
_v1 = None


def _components():
    global _v1
    if _v1 is None:
        _v1 = load_kit("v1")
    return _v1


def kit_files() -> dict:
    return {os.path.basename(__file__): os.path.isfile(os.path.abspath(__file__))}


def counters_snapshot() -> dict:
    return _components().counters_snapshot()


def counters_delta(prev: dict) -> dict:
    return _components().counters_delta(prev)


def expected_per_forward(model, B: int, L: int) -> dict:
    return _components().expected_per_forward(model, B, L)


def a3_decision(gpu_name: str | None) -> dict:
    """Decide whether the tuned flex kernel options apply to a GPU.

    They are off for unlisted GPUs whose compute capability is known and not 9.0. Other unlisted
    GPUs follow `MODEL_OPT_TARGET_GPU` (default h100).
    """
    import os

    key = pins.gpu_class_key(gpu_name)
    row = A3_BY_CLASS.get(key or "")
    if row is None and pins._cc_now() not in (None, "9.0"):
        return {
            "gpu_class": key,
            "A3": False,
            "untested": True,
            "cite": "these options are known to match the original exactly only at compute capability 9.0",
        }
    if row is None:
        target = (os.environ.get("MODEL_OPT_TARGET_GPU") or "h100").strip().lower()
        trow = A3_BY_CLASS.get(target) or A3_BY_CLASS["h100"]
        return {
            "gpu_class": key,
            "A3": trow["A3"],
            "untested": True,
            "cite": (
                f"untested GPU type {key!r} ({gpu_name}): using the {target} settings, where this optimization is "
                f"{'on' if trow['A3'] else 'off'} ({trow['cite']})"
            ),
        }
    return {"gpu_class": key, "A3": row["A3"], "cite": row["cite"], "untested": False}


def attn_config_for(gpu_name: str | None):
    """Return the attention config for a GPU and its `a3_decision` result."""
    from .. import attn

    d = a3_decision(gpu_name)
    if d["A3"]:
        return attn.CONFIG, d
    return attn.Config(
        within=attn.CONFIG.within,
        global_=attn.CONFIG.global_,
        flex_kernel_options=(),
        flex_block_mask=attn.CONFIG.flex_block_mask,
        flex_dynamic=attn.CONFIG.flex_dynamic,
        unpad_once=attn.CONFIG.unpad_once,
    ), d


def apply(model, *, size: str, num_warps: int | None = None, require_gpu: bool = True, det: bool = False, **_) -> dict:
    """Apply kit v1 with the per-GPU attention config."""
    import torch

    if _state["applied"]:
        raise KitRefused("The optimizations are already applied in this process")
    if require_gpu and not torch.cuda.is_available():
        raise KitRefused("The optimizations need a GPU")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    cfg, dec = attn_config_for(gpu)
    v1 = _components()
    attn = v1._components.attn
    real = attn.apply

    def _class_keyed_apply(model_, **kw):
        kw["config"] = cfg
        return real(model_, **kw)

    attn.apply = _class_keyed_apply
    try:
        rec = v1.apply(model, size=size, num_warps=num_warps, require_gpu=require_gpu, det=det)
    finally:
        attn.apply = real
    _state.update(
        {
            "applied": True,
            "size": size,
            "num_warps": rec.get("num_warps"),
            "gpu": gpu,
            "gpu_class": dec["gpu_class"],
            "a3": dec["A3"],
            "a3_cite": dec["cite"],
            "a3_untested": dec.get("untested", False),
            "config": str(cfg),
            "v1_record": rec,
        }
    )
    return {
        "kit": KIT,
        "kit_files": kit_files(),
        "levers": LEVERS,
        "size": size,
        "num_warps": rec.get("num_warps"),
        "gpu": gpu,
        "gpu_class": dec["gpu_class"],
        "A3": dec["A3"],
        "A3_cite": dec["cite"],
        "A3_untested": dec.get("untested", False),
        "attn_config": str(cfg),
        "v1": rec,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def unapply() -> None:
    if not _state["applied"]:
        return
    _components().unapply()
    _state.clear()
    _state.update(_BLANK)


def stamp() -> dict:
    import torch

    return {
        "kit": KIT,
        "kit_files": kit_files(),
        "levers": LEVERS,
        "size": _state["size"],
        "num_warps": _state["num_warps"],
        "gpu": _state["gpu"],
        "gpu_class": _state["gpu_class"],
        "A3": _state["a3"],
        "A3_cite": _state["a3_cite"],
        "A3_untested": _state.get("a3_untested", False),
        "attn_config": _state["config"],
        "v1": (_components().stamp() if _state["applied"] else None),
        "gpu_probe": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
