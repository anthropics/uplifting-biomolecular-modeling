"""Optimizations for Evo 2 without Transformer Engine, where input projections run in bf16."""

from __future__ import annotations

import importlib.util
from evo2_opt.kit import gate as GT
from evo2_opt.kit import ltsel as LT

from evo2_opt.kit.errors import KitRefused

ROUTE = "bf16-projections"
LEVERS = (
    "L1b_hcl_filter_cache",
    "E7_triton_fir3_featurizer",
    "E11_fused_rmsnorm_tail",
    "E50_out_filter_dense_matmul_on_transposed_view",
    "E56_fused_bias_residual",
    "E65_attention_residual_norm",
    "E66_residual_into_next_pre_norm",
    "T9_cublaslt_config_selection",
)
NOT_APPLICABLE = {
    "W1_fp8_weight_workspace_cache": "FP8 is off",
    "E61_general_gemm_out_buffer": "FP8 is off",
    "G1_forward_graph_replay": "scoring does not use CUDA graphs when FP8 is off",
}
_state = {"installed": False, "levers": [], "facts": None}


def te_importable() -> bool:
    return importlib.util.find_spec("transformer_engine") is not None


def served(evo2_model) -> tuple:
    """Return (True, info) if these optimizations support the model, else (False, reason)."""
    if te_importable():
        return False, "Transformer Engine is installed, so the FP8 optimizations apply instead"
    model = getattr(evo2_model, "model", evo2_model)
    cfg = model.config
    if bool(cfg.get("use_fp8_input_projections", False)):
        return False, "use_fp8_input_projections is on, but Transformer Engine is not installed"
    if cfg.interleave is not True:
        return False, "config.interleave must be True"
    from vortex.model.layers import HAS_TE
    from vortex.model.model import ParallelGatedConvBlock, AttentionBlock

    if HAS_TE:
        return False, "vortex is using Transformer Engine"
    hb = [b for b in model.blocks if isinstance(b, ParallelGatedConvBlock)]
    ab = [b for b in model.blocks if isinstance(b, AttentionBlock)]
    engines = [e for e in (getattr(b.filter, "engine", None) for b in hb) if e is not None]
    flags = {
        k: sorted({bool(getattr(e, k, False)) for e in engines})
        for k in ("use_hcs_kernel", "use_hcm_kernel", "use_hcl_kernel")
    }
    if any(len(v) != 1 for v in flags.values()):
        return False, f"the Hyena kernel flags differ between blocks ({flags})"
    proj = type(hb[0].projections).__name__ if hb else None
    if proj != "TELinear":
        return False, f"expected vortex's TELinear for the projections, got {proj}"
    conv = "vortex-kernels" if flags["use_hcs_kernel"] == [True] else "torch-conv"
    return True, {
        "route": ROUTE,
        "conv_path": conv,
        "n_hyena": len(hb),
        "n_attn": len(ab),
        "n_rms": 2 * len(model.blocks) + 1,
        "hidden": int(cfg.get("hidden_size", 0)),
        "n_blocks": len(model.blocks),
        "projections": proj,
        "kernel_flags": {k: v[0] for k, v in flags.items()},
    }


def _install(model):
    """Patch vortex's classes process-wide and return the optimization names."""
    import torch
    from vortex.model.engine import HyenaInferenceEngine
    from vortex.model.model import HyenaCascade, ParallelGatedConvBlock, AttentionBlock, StripedHyena
    from vortex.model.layers import RMSNorm
    from evo2_opt.kit import base as K7
    from evo2_opt.kit import multidev

    on_device = multidev.on_device if torch.cuda.device_count() > 1 else lambda fn: fn
    K7.check_conditions(model)  # Raises AssertionError if the model differs from what the patches expect.

    def _parallel_fir_featurizer(
        self,
        fir_fn,
        u,
        weight,
        bias,
        L,
        dims,
        groups=None,
        gated_bias=False,
        column_split_hyena=False,
        dim_last=True,
        fir_length=3,
        gate=False,
        inference_params=None,
        prefill_mode=None,
        padding_mask=None,
    ):
        if (
            not gate
            and dim_last
            and fir_length == 3
            and bias is None
            and inference_params is None
            and padding_mask is None
            and fir_fn is torch.nn.functional.conv1d
            and u.dim() == 3
            and weight.shape[-1] == 3
            and not column_split_hyena
        ):
            K7.CTR["fir3_triton_fwd"] += 1
            return K7.fir3_triton(u, weight, 0), None  # [B, 3D, L] bf16. `order=0` sums the taps in ascending order.
        return K7._ORIGINALS["parallel_fir"](
            self,
            fir_fn,
            u,
            weight,
            bias,
            L,
            dims,
            groups=groups,
            gated_bias=gated_bias,
            column_split_hyena=column_split_hyena,
            dim_last=dim_last,
            fir_length=fir_length,
            gate=gate,
            inference_params=inference_params,
            prefill_mode=prefill_mode,
            padding_mask=padding_mask,
        )

    gate, manager = GT.Gate(K7.CTR), GT.ShapeManager({}, K7.CTR, model_stores={"hcl_filters": K7._filter_cache.clear})
    for owner, attr, kit_fn in (
        (HyenaCascade, "compute_filter", K7._cached_compute_filter),
        (HyenaInferenceEngine, "parallel_fir", _parallel_fir_featurizer),
        (RMSNorm, "forward", on_device(K7._rms_fused_forward)),
        (ParallelGatedConvBlock, "forward", on_device(K7._e56_hyena_forward)),
        (AttentionBlock, "forward", on_device(K7._attn_forward)),
        (StripedHyena, "stateless_forward", K7._stateless_forward_pairs),
    ):
        # Vortex kernels launch on the current GPU, so also wrap upstream's ParallelGatedConvBlock.forward.
        stock_fn = on_device(owner.forward) if owner is ParallelGatedConvBlock else getattr(owner, attr)
        setattr(owner, attr, GT.gated(gate, kit_fn, stock_fn, f"{owner.__name__}.{attr}"))
    LT.install(model, wrap=lambda kit_fn, stock_fn: GT.gated(gate, kit_fn, stock_fn, "T9"))
    # Some of these optimizations also apply during generation.
    StripedHyena.forward = GT.route_forward(
        StripedHyena.forward, gate, manager, lambda _, B, L, __, mask: GT.decide_route(B, L, None, mask)
    )
    K7.CTR.clear()
    return list(LEVERS)


def counters() -> dict:
    from evo2_opt.kit import base as K7

    d = {k: int(v) for k, v in K7.CTR.items()}
    d.update(LT.counters())
    return d


def apply(evo2_model) -> dict:
    """Install the optimizations on a model, or raise an error if they can't be applied."""
    ok, facts = served(evo2_model)
    if not ok:
        raise KitRefused(f"the bf16 optimizations do not support this model: {facts}")
    if _state["installed"]:
        raise KitRefused("the bf16 optimizations were already applied to a model in this process")
    levers = _install(evo2_model.model)
    _state.update(installed=True, levers=levers, facts=facts)
    return {
        "route": ROUTE,
        "conv_path": facts["conv_path"],
        "levers": list(levers),
        "not_applicable": dict(NOT_APPLICABLE),
        "facts": facts,
        "pipeline": (False, "one device"),
    }
