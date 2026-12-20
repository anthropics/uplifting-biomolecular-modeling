"""Optional reduced-precision patches for Boltz-2 inference.

    dit_bf16: run the score model under bf16 autocast. By default, the coordinate input,
        position-update head and Fourier noise embedding stay fp32, as in encodersv2.py:466,
        encodersv2.py:564 and encodersv2.py:17-33.
    dit_tf32: allow TF32 matmuls inside the score-model call only.
    dit_attn_bf16: run the token transformer's pair-biased attention as in attentionv2.py:86-110,
        but with fused bf16 SDPA.
    seq_bf16: run Pairformer sequence attention as in pairformer.py:105-109, but with bf16
        projections and fused SDPA.

There is no TriMul unit: cuEquivariance's triangle_multiplicative_update / triangle_attention cast
their operands to the autocast dtype themselves (cuequivariance_ops_torch gated_gemm_torch.py:755,
triangle_attention.py:675), so under boltz's bf16 autocast their fp32-input TF32/TF32x3 path
(triangle.py:206) is never taken in inference — measured: no tf32 kernel in the stock
process's kernel census.

Class-level hooks patch `__call__`, since other optimizations replace `forward`.

The score model's autocast disables the cast cache so cached weights cannot alias across a
CUDA-graph capture.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

import torch
import torch.nn.functional as F
from torch import nn

UNITS = ("dit_bf16", "dit_tf32", "dit_attn_bf16", "seq_bf16")
SITES = {  # unit -> (upstream file:line in boltz 2.2.1, description)
    "dit_bf16": (
        "boltz/model/models/boltz2.py:532 + boltz/model/modules/diffusionv2.py:129-205",
        "score model under bf16 autocast (coordinate input and output stay in fp32)",
    ),
    "dit_tf32": (
        "boltz/model/modules/diffusionv2.py:129-205 (every nn.Linear / einsum inside)",
        "TF32 products for the score model's fp32 GEMMs",
    ),
    "dit_attn_bf16": (
        "boltz/model/layers/attentionv2.py:99-107 (token transformer instances)",
        "fused bf16 SDPA core, fp32 softmax stats",
    ),
    "seq_bf16": (
        "boltz/model/layers/pairformer.py:105-109 (AttentionPairBias, compute_pair_bias=True)",
        "sequence attention: bf16 GEMMs + fused bf16 SDPA core",
    ),
}

_S: Dict[str, Any] = {"on": set(), "orig": {}, "census": {}, "errors": []}

# Per-op precision settings used while `dit_bf16` is active.
POLICY: Dict[str, bool] = {
    "pin_rq": True,  # Keep the coordinate input projection in fp32.
    "pin_pos": True,  # Keep the position-update head in fp32.
    "pin_fourier": True,  # Keep the noise-level Fourier embedding in fp32 to avoid phase errors.
    "cond_fp32": False,  # Keep all of SingleConditioning in fp32.
    "resid_bf16": False,  # Round the token transformer's residual stream to bf16 after each layer.
    "atom_resid_bf16": False,
    "atom_attn_bf16": False,  # Run the windowed atom attention as fused bf16 SDPA.
}


def _c(unit: str, key: str, n: int = 1) -> None:
    d = _S["census"].setdefault(unit, {})
    d[key] = d.get(key, 0) + n


def _fact(unit: str, key: str, val) -> None:
    _S["census"].setdefault(unit, {}).setdefault("facts", {})[key] = val


def active(unit: str) -> bool:
    return unit in _S["on"]


def _prepare(dm) -> None:
    """Tag attention layers and install forward overrides once per DiffusionModule.

    The overrides check the active units and precision policy at call time.
    """
    if getattr(dm, "_prec_prepared", False):
        return
    for m in dm.modules():
        if type(m).__name__ == "SingleConditioning":
            for t in getattr(m, "transitions", []):
                if "forward" not in t.__dict__:
                    t.forward = _sc_transition_forward(t)
                    _S.setdefault("inst", []).append((t, "forward"))
    _S.setdefault("inst", []).append((dm, "_prec_prepared"))
    enc, dec = dm.atom_attention_encoder, dm.atom_attention_decoder
    for layer in dm.token_transformer.layers:
        layer._prec_role = layer.pair_bias_attn._prec_role = "token"
    for tr in (enc.atom_encoder, dec.atom_decoder):
        for layer in tr.diffusion_transformer.layers:
            layer._prec_role = layer.pair_bias_attn._prec_role = "atom"
    lin = enc.r_to_q_trans  # LinearNoBias(3, atom_s): the score model's only read of the noisy coordinates.
    lin_fwd = lin.forward

    def r_to_q(r, _lin=lin, _orig=lin_fwd):
        if active("dit_bf16") and POLICY["pin_rq"]:
            _c("dit_bf16", "pin_r_to_q")
            with torch.autocast("cuda", enabled=False):
                return F.linear(r.float(), _lin.weight.float(), None if _lin.bias is None else _lin.bias.float())
        return _positions_in_float32(_lin, r) if active("dit_tf32") else _orig(r)

    lin.forward = r_to_q
    _S["inst"].append((lin, "forward"))
    # LayerNorm + LinearNoBias(atom_s, 3): the score model's only coordinate output.
    head = dec.atom_feat_to_atom_pos_update
    head_fwd = head.forward

    def pos_update(q, _head=head, _orig=head_fwd):
        if active("dit_bf16") and POLICY["pin_pos"]:
            _c("dit_bf16", "pin_pos_update")
            with torch.autocast("cuda", enabled=False):
                x = q.float()
                for m in _head:
                    x = m(x)
                return x
        return _orig(q)

    head.forward = pos_update
    _S["inst"].append((head, "forward"))
    dm._prec_prepared = True


def _positions_in_float32(layer, r):
    """Run the layer with TF32 matmuls disabled, since TF32 would distort bond lengths."""
    matmul = torch.backends.cuda.matmul
    before, matmul.allow_tf32 = matmul.allow_tf32, False
    try:
        return type(layer).forward(layer, r)
    finally:
        matmul.allow_tf32 = before


def _dm_call(self, *args, **kwargs):
    bf16, tf32 = active("dit_bf16"), active("dit_tf32")
    _prepare(self)
    if not (bf16 or tf32):
        return nn.Module.__call__(self, *args, **kwargs)
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            _c("dit_tf32", "calls")
        if bf16:
            _c("dit_bf16", "calls")
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = nn.Module.__call__(self, *args, **kwargs)
        else:
            out = nn.Module.__call__(self, *args, **kwargs)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    # Raise if TF32 is enabled outside the score-model call.
    if torch.backends.cuda.matmul.allow_tf32 is not False or torch.get_float32_matmul_precision() != "highest":
        _S["errors"].append("tf32_flag_not_restored")
        raise RuntimeError(
            "boltz2_precision: torch.backends.cuda.matmul.allow_tf32 and float32_matmul_precision were not restored "
            "to False and 'highest' after the score model call"
        )
    if tf32:
        _c("dit_tf32", "flag_restored")
    # The output can be bf16, for example when `pin_pos` is off.
    if isinstance(out, torch.Tensor) and out.dtype != torch.float32:
        _c("dit_bf16", "out_upcast")
        out = out.float()
    return out


def _sc_transition_forward(t):
    """Return a forward that runs upstream's Transition(768, 1536) ops while `dit_bf16` is active.

    The ops follow transition.py:63-67. The instance attribute shadows the fused-transition patch on
    `Transition.forward`.
    """

    def forward(x, chunk_size=None):
        if not active("dit_bf16"):
            return type(t).forward(t, x, chunk_size)
        _c("dit_bf16", "sc_transition_stock")
        x = t.norm(x)
        x = t.silu(t.fc1(x)) * t.fc2(x)
        x = t.fc3(x)
        return x

    return forward


def _fe_call(self, times):
    """Run FourierEmbedding in fp32 when `dit_bf16`, `pin_fourier` and autocast are enabled."""
    if active("dit_bf16") and POLICY["pin_fourier"] and torch.is_autocast_enabled():
        _c("dit_bf16", "pin_fourier")
        with torch.autocast("cuda", enabled=False):
            return nn.Module.__call__(self, times.float())
    return nn.Module.__call__(self, times)


def _sc_call(self, *args, **kwargs):
    if active("dit_bf16") and POLICY["cond_fp32"] and torch.is_autocast_enabled():
        _c("dit_bf16", "cond_fp32_calls")
        with torch.autocast("cuda", enabled=False):
            return nn.Module.__call__(
                self,
                *[a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args],
                **{
                    k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                    for k, v in kwargs.items()
                },
            )
    return nn.Module.__call__(self, *args, **kwargs)


def _dtl_call(self, *args, **kwargs):
    out = nn.Module.__call__(self, *args, **kwargs)
    if active("dit_bf16") and isinstance(out, torch.Tensor) and out.dtype == torch.float32:
        role = getattr(self, "_prec_role", None)
        if (role == "token" and POLICY["resid_bf16"]) or (role == "atom" and POLICY["atom_resid_bf16"]):
            _c("dit_bf16", f"resid_bf16_{role}")
            # Keep the fp32 dtype for upstream's autocast-disabled regions.
            return out.to(torch.bfloat16).to(torch.float32)
    return out


def _apb_sdpa_bf16(self, s, z, mask, k_in, multiplicity=1):
    """Compute AttentionPairBias.forward with one fused bf16 SDPA call."""
    B = s.shape[0]
    H, D = self.num_heads, self.head_dim
    q = self.proj_q(s).view(B, -1, H, D).transpose(1, 2)
    k = self.proj_k(k_in).view(B, -1, H, D).transpose(1, 2)
    v = self.proj_v(k_in).view(B, -1, H, D).transpose(1, 2)
    zb = self.proj_z(z)  # Pair bias, in fp32 or bf16.
    if multiplicity > 1 and zb.shape[0] != B:
        zb = zb.repeat_interleave(multiplicity, 0)
    N, M = zb.shape[-2], zb.shape[-1]
    # Additive key-padding mask, [B, 1, 1, M].
    mterm = ((1 - mask.float()) * -self.inf).to(torch.bfloat16)[:, None, None, :]
    bias = torch.empty((B, H, N, M), dtype=torch.bfloat16, device=s.device)
    torch.add(zb, mterm, out=bias)  # Materialize bias + mask term as one contiguous bf16 tensor.
    with torch.autocast("cuda", enabled=False):
        o = F.scaled_dot_product_attention(
            q.to(torch.bfloat16),
            k.to(torch.bfloat16),
            v.to(torch.bfloat16),
            attn_mask=bias,
            dropout_p=0.0,
            scale=1.0 / math.sqrt(D),
        )
    o = o.transpose(1, 2).reshape(B, -1, self.c_s).to(v.dtype)
    g = self.proj_g(s).sigmoid()
    return self.proj_o(g * o)


def _apb_call(self, *args, **kwargs):
    if not self.compute_pair_bias:
        role = getattr(self, "_prec_role", None)
        if (role == "token" and active("dit_attn_bf16")) or (
            role == "atom" and active("dit_bf16") and POLICY["atom_attn_bf16"]
        ):
            _c(
                "dit_attn_bf16" if role == "token" else "dit_bf16",
                "calls" if role == "token" else "atom_attn_bf16_calls",
            )
            return _apb_sdpa_bf16(self, *args, **kwargs)
        return nn.Module.__call__(self, *args, **kwargs)
    if active("seq_bf16"):
        _c("seq_bf16", "attn_calls")
        # Re-enable bf16 autocast inside upstream's autocast-disabled region.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = _apb_sdpa_bf16(self, *args, **kwargs)
        return out.float()  # Return fp32, as upstream does.
    return nn.Module.__call__(self, *args, **kwargs)


_CLASSES = (
    ("dm_call", "boltz.model.modules.diffusionv2", "DiffusionModule", "_dm_call"),
    ("apb_call", "boltz.model.layers.attentionv2", "AttentionPairBias", "_apb_call"),
    ("fe_call", "boltz.model.modules.encodersv2", "FourierEmbedding", "_fe_call"),
    ("sc_call", "boltz.model.modules.encodersv2", "SingleConditioning", "_sc_call"),
    ("dtl_call", "boltz.model.modules.transformersv2", "DiffusionTransformerLayer", "_dtl_call"),
)


def enable(units: Iterable[str]) -> Dict[str, Any]:
    """Install the hooks and replace the active unit set.

    Returns report().
    """
    import importlib

    units = [u.strip() for u in units if u and u.strip()]
    bad = [u for u in units if u not in UNITS]
    if bad:
        raise ValueError(f"unknown precision optimization(s) {bad}, expected one of {list(UNITS)}")
    O = _S["orig"]
    for key, mod, cls, fn in _CLASSES:  # Hooks check the unit set per call, so switching units needs no reinstall.
        if key not in O:
            C = getattr(importlib.import_module(mod), cls)
            O[key] = C.__dict__.get("__call__")
            C.__call__ = globals()[fn]
    _S["on"] = set(units)
    for u in units:
        _S["census"].setdefault(u, {})
    return report()


def disable() -> None:
    """Restore the patched classes and remove instance-level overrides."""
    for obj, attr in _S.get("inst", []):
        try:
            del obj.__dict__[attr]
        except KeyError:
            pass
    _S["inst"] = []
    import importlib

    O = _S["orig"]
    for key, mod, cls, fn in _CLASSES:
        if key in O:
            C = getattr(importlib.import_module(mod), cls)
            if O[key] is None:
                try:
                    del C.__call__
                except AttributeError:
                    pass
            else:
                C.__call__ = O[key]
            del O[key]
    _S["on"] = set()


def report() -> Dict[str, Any]:
    return {
        "units_on": sorted(_S["on"]),
        "known": list(UNITS),
        "census": {k: dict(v) for k, v in _S["census"].items()},
        "sites": {u: SITES[u][0] for u in _S["on"]},
        "errors": list(_S["errors"]),
        "tf32_flag_now": bool(torch.backends.cuda.matmul.allow_tf32),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "process_state": process_state(),
    }


def process_state() -> Dict[str, Any]:
    """Return process-wide numerics and dispatch state that a unit could leak."""
    st = {
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "bf16_reduced_precision_reduction": bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        "autocast_enabled": bool(torch.is_autocast_enabled()),
        "autocast_cache_enabled": bool(torch.is_autocast_cache_enabled()),
        "grad_enabled": bool(torch.is_grad_enabled()),
        "inference_mode": bool(torch.is_inference_mode_enabled()),
    }
    try:
        st["autocast_gpu_dtype"] = str(torch.get_autocast_dtype("cuda"))
    except Exception:
        pass
    try:
        st["tls_include"] = str(torch._C._dispatch_tls_local_include_set())
        st["tls_exclude"] = str(torch._C._dispatch_tls_local_exclude_set())
    except Exception:
        pass
    try:
        ms = torch.cuda.memory_stats()
        st["alloc"] = {
            k: int(ms.get(k, -1))
            for k in ("num_alloc_retries", "num_device_alloc", "num_device_free", "num_ooms", "num_sync_all_streams")
        }
        st["alloc"]["reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 2)
    except Exception:
        pass
    return st
