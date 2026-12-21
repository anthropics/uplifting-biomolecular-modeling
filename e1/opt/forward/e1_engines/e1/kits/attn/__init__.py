"""Attention optimizations for Profluent-E1.

Batches with no padding, one sequence per row and no prefilled cache skip the unpad step.
"""

from __future__ import annotations

import os

from .. import pins
from . import adapter
from .adapter import Config

KIT = "attn"
LEVERS = ("A1_varlen_shape_cu_seqlens", "A2_cheap_blockmask", "A3_flex_kernel_options")
TESTED_SHAPES = pins.PROBE_SHAPES
# Padded mixed-length batch that exercises the fallback path.
FALLBACK_SHAPES = ((8, "256m"),)
#: the GLOBAL layers' flex kernel options: the same BLOCK_N as the stock's autotuned pick (torch 2.8.0
#: template_heuristics.py h100_default_flex_config for (bf16, head_dim 64): BLOCK_M 128, BLOCK_N 128, num_warps 4, num_stages 3,
#: read back from the stock's generated kernel source) — the online-softmax tile order is unchanged, so the outputs are bitwise
#: with the stock's; BLOCK_M and num_stages change only the query tiling and the pipelining
FLEX_KERNEL_OPTIONS: dict = {"BLOCK_M": 64, "BLOCK_N": 128, "num_warps": 4, "num_stages": 2}
CONFIG = Config(
    within="fa2_varlen",
    global_="flex",
    flex_kernel_options=tuple(sorted(FLEX_KERNEL_OPTIONS.items())),
    flex_block_mask="cheap",
    flex_dynamic=True,
    unpad_once=True,
)
_HERE = os.path.dirname(os.path.abspath(__file__))
_state: dict = {"applied": False, "size": None, "num_warps": None, "model_id": None, "expected": None, "record": None}


class KitRefused(RuntimeError):
    """Raised when the kit cannot be applied or is not active."""


def kit_files() -> dict:
    """Report which kit source files exist."""
    return {f: os.path.isfile(os.path.join(_HERE, f)) for f in ("__init__.py", "adapter.py")}


def counters_snapshot() -> dict:
    return adapter.counters()


def counters_delta(prev: dict) -> dict:
    return adapter.counters_delta(prev)


def _is_padded(L) -> bool:
    return isinstance(L, str) and L.endswith("m")


def expected_per_forward(model, B: int, L, padded: bool | None = None) -> dict:
    """Return the counter values expected after one forward."""
    lc = adapter.layer_counts(model)
    padded = _is_padded(L) if padded is None else padded
    if padded:
        return {
            "_mode": "fallback",
            "forwards": 1,
            "forwards_dense": 0,
            "within:stock": lc["within"],
            "global:stock": lc["global"],
            "unpad_computed": 1,
            "unpad_reused": lc["within"] - 1,
            "unpad_identity": 0,
            "pad_identity": 0,
            "mask_cheap": 0,
            f"within:{CONFIG.within}": 0,
            f"global:{CONFIG.global_}": 0,
            "n_within": lc["within"],
            "n_global": lc["global"],
        }
    return {
        "_mode": "dense",
        "forwards": 1,
        "forwards_dense": 1,
        f"within:{CONFIG.within}": lc["within"],
        f"global:{CONFIG.global_}": lc["global"],
        "mask_cheap": 1,
        "within:stock": 0,
        "global:stock": 0,
        "unpad_computed": 0,
        "unpad_reused": 0,
        "unpad_identity": 0,
        "pad_identity": 0,
        "mask_cached_miss": 0,
        "mask_cached_hit": 0,
        "mask_stock": 0,
        "mask_none": 0,
        "n_within": lc["within"],
        "n_global": lc["global"],
    }


def _patches_in_force() -> bool:
    return adapter._S["cfg"] is not None and not any(adapter.is_pristine().values())


def apply(
    model,
    *,
    size: str,
    num_warps: int | None = None,
    require_gpu: bool = True,
    det: bool = False,
    config: Config = CONFIG,
) -> dict:
    """Pin the RMSNorm autotune config and install the attention adapter.

    Call before any forward pass in this process. The model must have fp32 weights.
    """
    import torch

    if _state["applied"]:
        raise KitRefused("The attention optimizations are already applied in this process")
    if require_gpu and not torch.cuda.is_available():
        raise KitRefused("The attention optimizations need a GPU")
    stack = pins.stack_report()
    kern = pins.kernel_revision_report()
    if size not in pins.WEIGHTS:
        raise KitRefused(f"Unknown model size {size!r}")
    dtypes = {str(p.dtype) for p in model.parameters()}
    if dtypes != {"torch.float32"}:
        raise KitRefused(f"The model's weights must be float32, got {sorted(dtypes)}")
    if config.within == "stock" and config.global_ == "stock":
        raise KitRefused("This config turns on no attention optimization")
    pin = pins.apply_autotune_pin(size, num_warps=num_warps)
    arec = adapter.apply(model, config)
    adapter.reset_counters()
    _state.update(applied=True, size=size, num_warps=pin["num_warps"], model_id=id(model))
    rec = {
        "kit": KIT,
        "levers": LEVERS,
        "kit_files": kit_files(),
        "size": size,
        "autotune_pin": pin,
        "stack": stack,
        "kernel": kern,
        "config": config.as_dict(),
        "adapter": arec,
        "tested_shapes": TESTED_SHAPES,
        "fallback_shapes": FALLBACK_SHAPES,
        "cpu_model": pins.cpu_model(),
        "inductor": pins.inductor_readback(),
    }
    _state["record"] = rec
    return rec


def unapply() -> None:
    adapter.unapply()
    _state.update(applied=False, size=None, num_warps=None, model_id=None, expected=None)


def stamp() -> dict:
    """Return the kit's state, or raise KitRefused if its patches are not active."""
    import torch
    import E1.modeling as M

    def framework_numerics_readback() -> dict:
        return {
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        }

    if not _state["applied"] or not _patches_in_force():
        raise KitRefused("The attention optimizations are not applied in this process")
    return {
        "kit": KIT,
        "kit_files": kit_files(),
        "levers": LEVERS,
        "config": CONFIG.as_dict(),
        "size": _state["size"],
        "num_warps": _state["num_warps"],
        "rmsnorm_path": "triton_layer_norm_kernel",
        "rmsnorm_snapshot": pins.KERNEL["rev"],
        "rmsnorm_file": getattr(M.layer_norm, "__file__", None),
        "autotune_readback": pins.autotune_readback(),
        "numerics": framework_numerics_readback(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "counters": counters_snapshot(),
        "tested_shapes": TESTED_SHAPES,
        "fallback_shapes": FALLBACK_SHAPES,
        "inductor": pins.inductor_readback(),
        "cpu_model": pins.cpu_model(),
    }
