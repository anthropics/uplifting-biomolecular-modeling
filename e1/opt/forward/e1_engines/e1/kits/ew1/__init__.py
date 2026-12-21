"""Fused Triton elementwise kernels for Profluent-E1 that follow upstream's bf16 rounding.

`silu_mul` uses IEEE division + expf in fp32, one bf16 rounding, and one bf16 multiply. Upstream
loads its RMSNorm kernel from the Hugging Face hub, and `add_rmsnorm` follows the
hub kernel's reduction.
"""

from __future__ import annotations

import os

from .patches import (
    CTR,
    EXACT_LEVERS,
    KitRefused,
    apply as _apply_patches,
    assert_counts,
    counters_snapshot,
    expected_counts,
    stock_source_pins,
    unapply,
)

KIT = "ew1"
LEVERS = tuple(EXACT_LEVERS)
TESTED_SHAPES = ((1, 256), (16, 256), (252, 256), (127, 512), (63, 1024))
KERNELS = ("_clamp_rope_qkv_kernel", "_silu_mul_kernel", "_add_rmsnorm_kernel", "_embed_add_kernel")
_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULES = ("__init__.py", "patches.py", "kernels.py")
_state = {
    "applied": False,
    "size": None,
    "num_warps": None,
    "model_id": None,
    "record": None,
    "hook": None,
    "levers": None,
}


def kit_files() -> dict:
    """Return whether each kit module file exists, keyed by name."""
    return {name: os.path.isfile(os.path.join(_HERE, name)) for name in _MODULES}


def counters_delta(prev: dict) -> dict:
    now = counters_snapshot()
    return {k: now.get(k, 0) - prev.get(k, 0) for k in set(now) | set(prev)}


def expected_per_forward(model, B: int, L: int) -> dict:
    """Return the counter increments expected from one forward pass."""
    return expected_counts(model, _state["levers"] if _state["levers"] is not None else LEVERS)


def _count_forward(module, args, kwargs):
    CTR["forwards"] += 1


def apply(
    model,
    *,
    size: str,
    num_warps: int | None = None,
    require_gpu: bool = True,
    det: bool = False,
    levers=LEVERS,
    rope_transposed: bool = True,
) -> dict:
    """Check upstream versions, pin the RMSNorm autotuner, and patch the model.

    Call before the model has run any forward pass in this process.
    """
    import torch
    from .. import pins

    if _state["applied"]:
        raise KitRefused("The fused kernels are already applied in this process")
    if require_gpu and not torch.cuda.is_available():
        raise KitRefused("The fused kernels need a GPU")
    stack = pins.stack_report()
    commit = pins.assert_stock_commit()
    kern = pins.kernel_revision_report()
    if size not in pins.WEIGHTS:
        raise KitRefused(f"Unknown model size {size!r}")
    k = pins.rmsnorm_autotuner()
    if len(k.configs) == 1 and num_warps is not None and k.configs[0].num_warps != int(num_warps):
        raise KitRefused(
            f"The RMSNorm kernel already uses num_warps={k.configs[0].num_warps}, so it can't use {num_warps}"
        )
    pin = pins.apply_autotune_pin(size, num_warps=num_warps)
    src = stock_source_pins()
    rec_p = _apply_patches(model, levers=tuple(levers), W=pin["num_warps"], rope_transposed=rope_transposed)
    _state["hook"] = model.register_forward_pre_hook(_count_forward, with_kwargs=True)
    CTR.clear()
    _state.update(applied=True, size=size, num_warps=pin["num_warps"], model_id=id(model), levers=tuple(levers))
    rec = {
        "kit": KIT,
        "levers": list(levers),
        "kit_files": kit_files(),
        "size": size,
        "autotune_pin": pin,
        "stack": stack,
        "stock_commit": commit,
        "kernel": kern,
        "stock_source_sha256": src,
        "tested_shapes": TESTED_SHAPES,
        **rec_p,
    }
    _state["record"] = rec
    return rec


def stamp() -> dict:
    """Return a record of the applied kit, raising if it is not applied."""
    if not _state["applied"]:
        raise KitRefused("The fused kernels are not applied in this process")
    import torch
    import E1.modeling as M
    from .. import pins

    return {
        "kit": KIT,
        "kit_files": kit_files(),
        "levers": list(_state["levers"]),
        "size": _state["size"],
        "num_warps": _state["num_warps"],
        "rmsnorm_path": "triton_layer_norm_kernel",
        "rmsnorm_snapshot": pins.KERNEL["rev"],
        "rmsnorm_file": getattr(M.layer_norm, "__file__", None),
        "autotune_readback": pins.autotune_readback(),
        "inductor": pins.inductor_readback(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "counters": counters_snapshot(),
        "tested_shapes": TESTED_SHAPES,
        "rope_transposed": _state["record"]["rope_transposed"] if _state["record"] else None,
        "triton_cache_keys": {k: pins.triton_cache_keys(kernel_substr=k) for k in KERNELS},
    }


def release(model) -> None:
    """Remove the patches and the forward counting hook."""
    if _state["hook"] is not None:
        _state["hook"].remove()
    unapply()
    _state.update(applied=False, size=None, num_warps=None, model_id=None, record=None, hook=None, levers=None)
