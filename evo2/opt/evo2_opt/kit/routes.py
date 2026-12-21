# Restates code from vortex's engine.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): parallel_fir calls this kit's kernels
# where they apply.
"""Select and install optimizations for the code path that a vortex Evo 2 model uses.

The `vortex-kernels` path is the one Evo2(..., use_kernels=True) takes, and `torch-conv` is the
constructor's default.
"""

from __future__ import annotations

import functools
import inspect

import torch
import vortex.model.engine as _eng
import vortex.model.model as _vmm
from vortex.model.engine import HyenaInferenceEngine
from vortex.model.layers import RMSNorm
from vortex.model.model import HyenaCascade, ParallelGatedConvBlock

import transformer_engine.pytorch as te
from transformer_engine.pytorch.module import linear as te_linear

from evo2_opt.kit import fold as M23
from evo2_opt.kit import gate as GT
from evo2_opt.kit import hooks as HK
from evo2_opt.kit import kfft as KF
from evo2_opt.kit import multidev as M40
from evo2_opt.kit import gemm_apply as LG
from evo2_opt.kit import hcs as HCS
from evo2_opt.kit import fp8emit as FP8E
from evo2_opt.kit import fir3rows as F3R
from evo2_opt.kit import rotary as ROT
from evo2_opt.kit import ltsel as LT
from evo2_opt.kit import graph as GR

A = LG.A
K7 = M23.K7
M2 = M23.M2
KitRefused = A.KitRefused
CTR = K7.CTR
GATE = M23.GATE
VERSIONS = {"v0": ("route-resolved",)}
KERNEL_FLAGS = ("use_hcs_kernel", "use_hcm_kernel", "use_hcl_kernel")
# Kernel names as in vortex/model/engine.py:15-17.
KERNEL_SYMBOLS = {"use_hcs_kernel": "hcs_conv", "use_hcm_kernel": "hcm_fft_conv", "use_hcl_kernel": "hcl_fft_conv"}
# (hidden_size, n_blocks) to model name, as in configs/evo2-7b-1m.yml L4-10, evo2-40b-1m.yml L4-10.
MODEL_KEYS = {(4096, 32): "evo2_7b", (8192, 50): "evo2_40b"}


from evo2_opt.kit.table import LEVERS_BY_ROUTE, NOT_APPLICABLE, ROUTES  # noqa: E402

GEMM_LEVERS = A.RUNGS["r5"]

_applied = {"version": None, "route": None, "facts": None}
_installed_k: dict = {}
FIR3_GEOMETRY = (64, 128)  # `fir3_triton` block sizes (BLOCK_D, BLOCK_L), which do not affect results.


def _hcs_gate_follows(engine) -> bool:
    """Return True if `engine` belongs to an HCS layer with the `hcs_conv` kernel enabled."""
    return (
        bool(getattr(engine, "use_hcs_kernel", False))
        and _eng.hcs_conv is not None
        and getattr(engine, "layer_idx", None) in _state_k["hcs_layers"]
    )


_state_k = {"shapes": None, "hcs_layers": frozenset()}


def facts(model) -> dict:
    """Describe a constructed vortex StripedHyena, including which upstream code path it uses."""
    cfg = model.config
    hb, ab = LG.hyena_blocks(model), LG.attn_blocks(model)
    engines = [b.filter.engine for b in hb]
    flags = {}
    for k in KERNEL_FLAGS:
        vals = {bool(getattr(e, k, False)) for e in engines}
        if len(vals) != 1:
            raise KitRefused(f"{k} differs between the {len(engines)} Hyena blocks: {sorted(vals)}")
        flags[k] = vals.pop()
    if len(set(flags.values())) != 1:
        raise KitRefused(
            "the three kernel flags must be all off (the default) or all on (use_kernels=True) to select one of "
            f"{ROUTES}, but got {flags}"
        )
    route = "vortex-kernels" if flags["use_hcs_kernel"] else "torch-conv"
    unbound = [KERNEL_SYMBOLS[k] for k, v in flags.items() if v and getattr(_eng, KERNEL_SYMBOLS[k], None) is None]
    if unbound:
        raise KitRefused(f"use_kernels=True, but {unbound} could not be imported from vortex.ops")
    n_blocks = len(list(model.blocks))
    key = MODEL_KEYS.get((int(cfg.hidden_size), n_blocks))
    n = {
        "hcl": len(cfg.get("hcl_layer_idxs", [])),
        "hcm": len(cfg.get("hcm_layer_idxs", [])),
        "hcs": len(cfg.get("hcs_layer_idxs", [])),
        "attn": len(cfg.get("attn_layer_idxs", [])),
    }
    if n["hcl"] + n["hcm"] + n["hcs"] != len(hb) or n["attn"] != len(ab):
        raise KitRefused(f"found {len(hb)} Hyena and {len(ab)} attention blocks, but the config lists {n}")
    devices = sorted({str(p.device) for p in model.parameters()})
    return {
        "route": route,
        "kernel_flags": flags,
        "model_key": key,
        "hidden": int(cfg.hidden_size),
        "n_blocks": n_blocks,
        "n_hyena": len(hb),
        "n_attn": len(ab),
        **{f"n_{k}": v for k, v in n.items()},
        "n_rms": 2 * n_blocks + 1,
        "fp8_input_projections": bool(cfg.get("use_fp8_input_projections", False)),
        "interleave": bool(cfg.get("interleave", False)),
        "devices": devices,
    }


def configure(model) -> dict:
    """Cache `facts(model)` and copy the model's dimensions to the `gemm` and `multidev` modules."""
    f = _applied["facts"]
    if f is not None:
        if f["model_id"] != id(model):
            raise KitRefused("the optimizations are already configured for another model in this process")
        return f
    f = dict(facts(model), model_id=id(model))
    A.N_HYENA, A.N_ATTN, A.HIDDEN = f["n_hyena"], f["n_attn"], f["hidden"]
    A.WQKV_STRIDES = (1, 3 * f["hidden"])
    M40.HIDDEN, M40.N_HCS, M40.N_HCM, M40.N_HCL, M40.N_ATTN = (
        f["hidden"],
        f["n_hcs"],
        f["n_hcm"],
        f["n_hcl"],
        f["n_attn"],
    )
    M40.N_BLOCKS = f["n_blocks"]
    M40.N_RMS = 2 * f["n_blocks"] + 1
    M40.WQKV_STRIDES = (1, 3 * f["hidden"])
    _applied["facts"] = f
    return f


def route_of_facts() -> str | None:
    f = _applied["facts"]
    return None if f is None else f["route"]


def configured_facts() -> dict | None:
    f = _applied["facts"]
    return None if f is None else {k: v for k, v in f.items() if k != "model_id"}


def levers(route_name=None) -> list:
    return list(LEVERS_BY_ROUTE[route_name or _applied["route"] or "torch-conv"])


def not_applicable(route_name=None) -> dict:
    return dict(NOT_APPLICABLE[route_name or _applied["route"] or "torch-conv"])


def counters() -> dict:
    d = LG.counters()
    d.update(LT.counters())
    return d


@functools.lru_cache(maxsize=None)
def _in_thirds(taps):
    """Return a copy of the featurizer's taps with channels 0::3, then 1::3, then 2::3."""
    return taps.view(-1, 3, 3).transpose(0, 1).reshape(taps.shape)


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
    """Send `parallel_fir` calls to custom kernels where they apply, else to vortex's original."""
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
        if self.layer_idx in KF.DEFERRED:
            return KF.defer_featurizer(u, _in_thirds(weight)), None
        with M40._guard(u.device):
            if F3R.takes(u, weight):
                if _hcs_gate_follows(self):
                    CTR["hcs_featurizer_deferred"] += 1
                    return HCS.defer_featurizer(u, _in_thirds(weight)), None
                CTR["fir3_rows_fwd"] += 1
                return F3R.fir3_rows(u, weight), None
            CTR["fir3_triton_fwd"] += 1
            return K7.fir3_triton(u, weight, 0, *FIR3_GEOMETRY), None
    taps = HCS.deferred_taps(u)
    if KF.serves_fir(
        self, fir_fn, weight, bias, dim_last, fir_length, gate, inference_params, padding_mask, column_split_hyena
    ):
        with M40._guard(u.device):
            return KF.parallel_fir_k(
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
    if HCS.takes(
        self, _eng.hcs_conv, gate, dim_last, fir_length, groups, bias, inference_params, padding_mask,
        column_split_hyena, u, weight,
    ):
        hidden_size = dims[0]  # Run vortex's hcs_conv branch of parallel_fir with fused kernels.
        x2, x1, v = (
            u.split([hidden_size, hidden_size, hidden_size], dim=1)
            if taps is None
            else u.unflatten(1, (-1, 3)).unbind(2)
        )
        if self.hyena_flip_x1x2:
            x1, x2 = x2, x1
        with M40._guard(u.device):
            if taps is not None:
                CTR["hcs_gate_conv_fold"] += 1
                return HCS.gate_conv_fold(x2, x1, v, taps, hidden_size, bool(self.hyena_flip_x1x2), weight), None
            CTR["hcs_gate_conv_fused"] += 1
            return HCS.gate_conv(x1, x2, v, weight), None
    assert taps is None, "parallel_fir received an input whose short convolution has not been applied"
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


def check_conditions_kernels(model, f: dict) -> dict:
    """Check that the live model matches the upstream use_kernels path."""
    import importlib.metadata as md

    if f["route"] != "vortex-kernels":
        raise KitRefused(f"expected a model with use_kernels=True, but this one uses {f['route']}")
    if not f["fp8_input_projections"]:
        raise KitRefused("config.use_fp8_input_projections must be True")
    if (
        HyenaInferenceEngine.parallel_fir is not K7._ORIGINALS["parallel_fir"]
        or HyenaCascade.compute_filter is not K7._ORIGINALS["compute_filter"]
        or HyenaInferenceEngine.parallel_iir is not K7._ORIGINALS["parallel_iir"]
        or RMSNorm.forward is not K7._ORIGINALS["rms_fwd"]
        or _vmm.StripedHyena.forward is not M2._ORIG_MODEL_FORWARD
        or _vmm.StripedHyena.stateless_forward is not K7._ORIGINALS["stateless_forward"]
        or not KF.is_unpatched()
        or not LT.is_unpatched()
    ):
        raise KitRefused(
            "vortex was already patched in this process (parallel_fir, parallel_iir, compute_filter, "
            "RMSNorm.forward, StripedHyena.forward, stateless_forward or a linear layer)"
        )
    for b in LG.hyena_blocks(model):
        flt = b.filter
        if (
            int(getattr(flt, "short_filter_length", 0)) != 3
            or flt.short_filter_bias is not None
            or flt.fir_fn is not torch.nn.functional.conv1d
        ):
            raise KitRefused(
                "the short filter must use F.conv1d with length 3 and no bias "
                f"(short_filter_length={getattr(flt, 'short_filter_length', None)})"
            )
        if bool(getattr(flt, "column_split_hyena", False)):
            raise KitRefused("column_split_hyena is on")
    for m in model.modules():
        if isinstance(m, RMSNorm) and (not hasattr(m, "scale") or m.scale.dtype != torch.bfloat16):
            raise KitRefused("an RMSNorm has no bf16 scale parameter")
    # Versions are recorded here, not checked.
    pins = {"torch": torch.__version__.split("+")[0], "vtx": md.version("vtx"), "evo2": md.version("evo2")}
    return {
        "pins": pins,
        "kernel_flags": f["kernel_flags"],
        "kernel_impls": {
            s: f"{getattr(_eng, s).__module__}.{getattr(_eng, s).__qualname__}" for s in KERNEL_SYMBOLS.values()
        },
    }


def _install_k(owner, attr, stock_fn, name):
    kit_fn = getattr(owner, attr)
    assert kit_fn is not stock_fn, f"{name} was not replaced with its optimized version"
    w = GT.gated(GATE, kit_fn, stock_fn, name)
    setattr(owner, attr, w)
    _installed_k[name] = (owner, attr, kit_fn, w)


def _apply_kernels_route(model, f: dict) -> dict:
    assert LG.is_unpatched(model), (
        "Cannot apply the optimizations, because vortex or Transformer Engine was already patched, FP8 weights are "
        "already cached, or config.interleave is not True"
    )
    info = {"route": f["route"], "conditions": check_conditions_kernels(model, f)}
    # HCL and HCM blocks, whose kernels apply the featurizer FIR themselves.
    KF.DEFERRED = frozenset(
        b.filter.layer_idx
        for b in model.blocks
        if isinstance(b, ParallelGatedConvBlock)
        and (b.filter.fir_inner_filter_length is None or b.filter.fir_inner_filter_length >= 128)
    )
    # Skip vortex's interleave copy when the custom kernels read the projection channels directly.
    interleave = _vmm.interleave
    _vmm.interleave = lambda z: z if hasattr(z, KF.TAPS) or hasattr(z, HCS.FIR3_TAPS) else interleave(z)
    HyenaCascade.compute_filter = KF.compute_filter_k_guarded
    HyenaInferenceEngine.parallel_fir = _parallel_fir_featurizer
    HyenaInferenceEngine.parallel_iir = KF.parallel_iir_k_guarded
    RMSNorm.forward = M40.G["_rms_fused_forward"]
    K7.AttentionBlock.forward = M40.G["_attn_forward"]
    _vmm.StripedHyena.stateless_forward = K7._stateless_forward_pairs
    ginfo = LG.apply(model, GEMM_LEVERS)
    assert tuple(ginfo["levers"]) == tuple(GEMM_LEVERS), ginfo
    info["gemm"] = ginfo
    FP8E.CHANNELS_FIRST["on"] = True  # The featurizer FIR reads the transposed projection output.
    # HCS blocks, whose kernels can also apply the featurizer FIR.
    _state_k["hcs_layers"] = frozenset(int(i) for i in (getattr(model.config, "hcs_layer_idxs", None) or []))
    _install_k(HyenaInferenceEngine, "parallel_fir", K7._ORIGINALS["parallel_fir"], "HyenaInferenceEngine.parallel_fir")
    _install_k(HyenaInferenceEngine, "parallel_iir", K7._ORIGINALS["parallel_iir"], "HyenaInferenceEngine.parallel_iir")
    _install_k(HyenaCascade, "compute_filter", K7._ORIGINALS["compute_filter"], "HyenaCascade.compute_filter")
    _install_k(RMSNorm, "forward", K7._ORIGINALS["rms_fwd"], "RMSNorm.forward")
    _install_k(K7.AttentionBlock, "forward", K7._ORIGINALS["attn_fwd"], "AttentionBlock.forward")
    # vortex kernels launch on the current GPU, so wrap the original forward in the device guard.
    _install_k(
        ParallelGatedConvBlock, "forward", M40.on_device(LG._ORIG["hyena_forward"]), "ParallelGatedConvBlock.forward"
    )
    _install_k(
        _vmm.StripedHyena, "stateless_forward", K7._ORIGINALS["stateless_forward"], "StripedHyena.stateless_forward"
    )
    _install_k(te.Linear, "forward", LG._ORIG["te_linear_forward"], "transformer_engine.pytorch.Linear.forward")
    _install_k(
        te_linear, "general_gemm", LG._ORIG["general_gemm"], "transformer_engine.pytorch.module.linear.general_gemm"
    )
    shapes = GT.ShapeManager(
        {**M2._stores(), **KF.stores()},
        CTR,
        devices=M2._devices(model),
        model_stores={**M2._model_stores(model), **KF.model_stores()},
    )
    shapes.model_stores["featurizer_taps"] = _in_thirds.cache_clear
    _state_k["shapes"] = shapes
    _vmm.StripedHyena.forward = HK.forward_gate(M2._ORIG_MODEL_FORWARD, GATE, shapes)
    LG.reset_counters()
    info["gate"] = {
        "gated": sorted(_installed_k),
        "model_forward": "StripedHyena.forward (forward_gate)",
        "shape_stores": sorted({**M2._stores(), **KF.stores()}),
        "model_stores": sorted({**M2._model_stores(model), **KF.model_stores()}),
        "devices": M2._devices(model),
    }
    info["levers"] = levers("vortex-kernels")
    info["not_applicable"] = not_applicable("vortex-kernels")
    return info


def _model_gate_parts():
    """Return the (gate, manager) captured by the installed model-forward wrapper."""
    cur = _vmm.StripedHyena.forward
    cl = inspect.getclosurevars(cur).nonlocals
    return cl["gate"], cl["manager"]


def _apply_torch_conv_route(model, f: dict) -> dict:
    info = M23.apply(model, "v0")
    gate, manager = _model_gate_parts()
    assert gate is GATE, "StripedHyena.forward is wrapped by an unexpected Gate object"
    _vmm.StripedHyena.forward = HK.forward_gate(M2._ORIG_MODEL_FORWARD, GATE, manager)
    info["route"] = f["route"]
    info["levers"] = levers("torch-conv")
    info["not_applicable"] = not_applicable("torch-conv")
    return info


def apply(model, version="v0") -> dict:
    """Configure from the model and install the optimizations for its code path."""
    assert _applied["version"] is None, "The optimizations were already applied in this process. Start a new process."
    assert version in VERSIONS, version
    f = configure(model)
    info = _apply_kernels_route(model, f) if f["route"] == "vortex-kernels" else _apply_torch_conv_route(model, f)
    _install_e63()
    info["t9_modules"] = LT.install(model, wrap=lambda kit_fn, stock_fn: GT.gated(GATE, kit_fn, stock_fn, "T9"))
    _install_g1(model)
    _applied["version"], _applied["route"] = version, f["route"]
    info["version"] = version
    info["facts"] = configured_facts()
    return info


def _install_e63() -> None:
    """Install the optimized proj_norm and rotary cache update on either code path."""
    gate, manager = _model_gate_parts()
    ParallelGatedConvBlock.proj_norm = GT.gated(
        gate, FP8E.proj_norm, FP8E.ORIG["proj_norm"], "ParallelGatedConvBlock.proj_norm"
    )
    K7.FOLDC["pair_proj_norm"] = True
    manager.stores["e63_fp8_input_rows"] = FP8E.release
    ROT.LinearlyScaledRotaryEmbedding._update_cos_sin_cache = GT.gated(
        gate, ROT._update_cos_sin_cache, ROT.ORIG["update"], "LinearlyScaledRotaryEmbedding._update_cos_sin_cache"
    )


def _install_g1(model) -> None:
    """Wrap the model forward to replay eligible calls from a CUDA graph."""
    gate, manager = _model_gate_parts()
    devices = sorted({str(p.device) for p in model.parameters()})
    _vmm.StripedHyena.forward = HK.forward_gate(GR.graphed(M2._ORIG_MODEL_FORWARD, gate, devices), gate, manager)
    manager.stores["g1_forward_graphs"] = GR.release


def ensure_shape(B, L):
    """Free buffers sized for a different (B, L) when the caller bypasses the model forward."""
    if _applied["route"] == "vortex-kernels":
        assert _state_k["shapes"] is not None, "ensure_shape() was called before apply()"
        return _state_k["shapes"].ensure(B, L)
    return M23.ensure_shape(B, L)


PROCESS_WIDE_PATCHES = M23.PROCESS_WIDE_PATCHES


def is_unpatched(model=None) -> bool:
    return (
        M23.is_unpatched(model)
        and not _installed_k
        and _applied["version"] is None
        and _vmm.StripedHyena.forward is M2._ORIG_MODEL_FORWARD
        and KF.is_unpatched()
    )
