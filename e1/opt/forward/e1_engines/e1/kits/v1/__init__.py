"""Kit v1: the ew1 and attn kits plus an in-place bf16 cast of Linear weights."""

import os

from .. import pins
from . import _components

KIT = "v1"
COMPONENTS = ("ew1", "attn")
ORDER = ("ew1", "attn", "P1_precast")  # Cast weights to bf16 last, since attn checks for fp32 weights when applied.
LEVERS = (
    ("P1_precast",)
    + tuple(f"ew1:{l}" for l in _components.ew1.LEVERS)
    + tuple(f"attn:{l}" for l in _components.attn.LEVERS)
)
TESTED_SHAPES = pins.PROBE_SHAPES

_state = {"applied": False, "size": None, "num_warps": None, "model_id": None, "precast_linears": None, "record": None}


class KitRefused(RuntimeError):
    """Raised when a check in kit v1 fails."""


def kit_files() -> dict:
    return {os.path.basename(__file__): os.path.isfile(os.path.abspath(__file__))}


def assert_components() -> dict:
    live = {"ew1": _components.ew1.KIT, "attn": _components.attn.KIT}
    bad = {k: v for k, v in live.items() if v != k}
    if bad:
        raise KitRefused(f"The kit's modules have unexpected names (expected: found): {bad}")
    return live


def counters_snapshot() -> dict:
    return {
        "ew1": _components.ew1.counters_snapshot(),
        "attn": _components.attn.counters_snapshot(),
        "P1_precast_linears": _state["precast_linears"] or 0,
    }


def counters_delta(prev: dict) -> dict:
    return {
        "ew1": _components.ew1.counters_delta(prev["ew1"]),
        "attn": _components.attn.counters_delta(prev["attn"]),
        "P1_precast_linears": (_state["precast_linears"] or 0) - prev.get("P1_precast_linears", 0),
    }


def expected_per_forward(model, B: int, L: int) -> dict:
    exp = {
        "ew1": _components.ew1.expected_per_forward(model, B, L),
        "attn": _components.attn.expected_per_forward(model, B, L),
    }
    _components.attn._state["expected"] = exp["attn"]
    return exp


def apply(model, *, size: str, num_warps: int | None = None, require_gpu: bool = True, det: bool = False) -> dict:
    """Apply ew1, attn and the bf16 weight cast to `model`.

    Call before any forward, on a model with fp32 weights.
    """
    import torch

    if _state["applied"]:
        raise KitRefused("The optimizations are already applied in this process")
    if require_gpu and not torch.cuda.is_available():
        raise KitRefused("The optimizations need a GPU")
    stack = pins.stack_report()
    kern = pins.kernel_revision_report()
    stock = pins.assert_stock_commit()
    live = assert_components()
    if size not in pins.WEIGHTS:
        raise KitRefused(f"Unknown model size {size!r}")
    dtypes = {str(p.dtype) for p in model.parameters()}
    if dtypes != {"torch.float32"}:
        raise KitRefused(f"The model's weights must be float32, got {sorted(dtypes)}")
    W = pins.apply_autotune_pin(size, num_warps=num_warps)["num_warps"]
    rec_ew1 = _components.ew1.apply(model, size=size, num_warps=W, require_gpu=require_gpu, det=det)
    try:
        rec_attn = _components.attn.apply(model, size=size, num_warps=W, require_gpu=require_gpu, det=det)
    except Exception:
        _components.ew1.unapply()
        raise
    from .. import precast, stand_aside

    if reason := precast.cast(model):
        stand_aside("bfloat16 weights", reason, precast.IN_FLOAT32)
    n_cast = len(precast._HELD)
    _state.update({"applied": True, "size": size, "num_warps": W, "model_id": id(model), "precast_linears": n_cast})
    record = {
        "kit": KIT,
        "kit_files": kit_files(),
        "components": live,
        "order": ORDER,
        "levers": LEVERS,
        "size": size,
        "num_warps": W,
        "stack": stack,
        "kernel": kern,
        "stock": stock,
        "precast_linears": n_cast,
        "ew1": rec_ew1,
        "attn": rec_attn,
        "inductor": pins.inductor_readback(),
    }
    _state["record"] = record
    return record


def unapply() -> None:
    """Remove the ew1 and attn patches."""
    if not _state["applied"]:
        return
    _components.attn.unapply()
    _components.ew1.unapply()
    _state.update({"applied": False, "model_id": None})


def stamp() -> dict:
    if not _state["applied"]:
        raise KitRefused("The optimizations are not applied in this process")
    import torch

    return {
        "kit": KIT,
        "kit_files": kit_files(),
        "components": assert_components(),
        "order": ORDER,
        "levers": LEVERS,
        "size": _state["size"],
        "num_warps": _state["num_warps"],
        "precast_linears": _state["precast_linears"],
        "ew1": _components.ew1.stamp(),
        "attn": _components.attn.stamp(),
        "autotune_readback": pins.autotune_readback(),
        "inductor": pins.inductor_readback(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "tested_shapes": TESTED_SHAPES,
    }
