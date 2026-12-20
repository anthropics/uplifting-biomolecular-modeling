"""Row-sharded diffusion stage for `big` mode with more than one GPU.

Each rank holds rows [r0, r1) of the structural pair tensor [N_st, N_st, c], so no device needs the
full tensor. The pair conditioning follows DiffusionConditioning.prepare_cache and the transformer
follows DiffusionTransformer, and each is upstream's code, run on rows. So is the atom encoder's
token-pair term. By default on GPU, the transformer uses opt_core's attention kernel and a folded
pair bias. The sampler, single conditioning and atom attention are replicated, and every rank
returns rank 0's coordinates.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
from typing import Any, Optional

__all__ = [
    "StructDiffusion", "struct_layout", "prime", "prepare_cache_sharded", "denoise_sharded",
    "sharded_denoiser", "run_sample_diffusion_stage", "shard_extra_bias", "dit_block_fns", "fields",
    "STATS", "EXTRA_BIAS_KEY", "EXTRA_BIAS_ROWS_KEY",
]

EXTRA_BIAS_KEY = "structural_pair_attn_bias"  # Key of the structural extra attention bias in the feature dict.
# Set when EXTRA_BIAS_KEY holds only this rank's rows [R_st, N_st].
EXTRA_BIAS_ROWS_KEY = "_rowpair_struct_extra_bias_rows"
ENV_BAND_W = "ROWPAIR_DIFF_BAND_W"
ENV_BAND_EXTRA_MAX = "ROWPAIR_DIFF_BAND_EXTRA_MAX"
STATS = {
    "zcond_rows": 0,
    "dit_local_queries": 0,
    "diff_denoise_calls": 0,
    "diff_band_terms": 0,
    "diff_rollouts": 0,
    "zstruct_src": None,
    "zstruct_host_gb": 0.0,
    "dit_bias": None,
    "dit_extra_bias": None,
    "struct_layout": None,
    "noise_guards": 0,
    "rank_spread_A": None,
    "dit_attn_kernel": None,
    "dit_attn_kernel_calls": 0,
    "dit_attn_stock_calls": 0,
    "dit_attn_unsupported": {},
    "dit_attn_maxerr": None,
    "dit_attn_cast": {},
    "dit_bias_form": None,
    "dit_bias_calls": 0,
}
# Pair-bias form: `folded` (default, LayerNorm folded into the projection) or `ln_linear`.
ENV_DIT_BIAS = "ODDE_TP_DIT_BIAS"
# DiT attention: `apb_attn` (default, `opt_core` kernel) or `stock` (upstream's `_attention`).
ENV_DIT_KERNEL = "ODDE_TP_DIT_KERNEL"
# Number of kernel calls to compare with upstream, recording the max error.
ENV_DIT_KERNEL_CHECK = "ODDE_TP_DIT_KERNEL_CHECK"
REPLICATED_BY_DESIGN = "s_single,a[S,N_st,c_token],atoms,atom_encoder,atom_decoder,p_lm,c_l"
_LAYOUTS: dict = {}


def _core():
    from opt_core.mem.rowpair import diffusion as DF, dist as D, RowpairRefused

    return DF, D, RowpairRefused


def _refuse(msg: str):
    from opt_core.mem.rowpair import RowpairRefused
    from . import tp as _tp

    raise RowpairRefused(f"{_tp.LEVER}: ERROR: diffusion stage: {msg}")


def _cfg(node, key: str, default=None):
    """Read `key` from a mapping or attribute-style config node, else return `default`."""
    if node is None:
        return default
    if hasattr(node, "get"):
        try:
            v = node.get(key, default)
            return default if v is None else v
        except Exception:
            pass
    return getattr(node, key, default)


def _bump(key: str, n: int = 1) -> None:
    STATS[key] = STATS.get(key, 0) + n
    from . import tp as _tp

    if key in ("zcond_rows", "dit_local_queries"):
        _tp.STATS[key] = _tp.STATS.get(key, 0) + n


def struct_layout(n_struct: int):
    """Return this rank's cached row layout for the structural pair tensor."""
    _DF, D, _ = _core()
    from . import tp as _tp

    P, r = _tp._group()
    key = (int(n_struct), int(P), int(r))
    lay = _LAYOUTS.get(key)
    if lay is None:
        lay = D.Layout.auto(int(n_struct), int(P), int(r), lever=_tp.LEVER)
        _LAYOUTS[key] = lay
    STATS["struct_layout"] = lay.facts()
    return lay


class _ZRows(object):
    """This rank's structural pair rows [R_st, N_st, c_z], from a host or device source."""

    __slots__ = ("rows", "src", "host_gb", "c")

    def __init__(self, z, lay):
        import torch
        from . import tp as _tp

        full_gb = 0.0
        if isinstance(z, _tp.RowShard):
            if int(z.lay.N) != lay.N or int(z.lay.r0) != lay.r0 or int(z.lay.R) != lay.R:
                _refuse(f"RowShard layout {z.lay!r} is not the structural layout {lay!r}")
            t, src = z.z, "device_rows" if z.z.device.type != "cpu" else "host_rows"
        elif hasattr(z, "t") and torch.is_tensor(getattr(z, "t")):
            t, src = z.t, "hostpair_full"
        elif torch.is_tensor(z):
            t, src = z, None
        else:
            _refuse(f"structural pair source {type(z).__name__} is not a HostPair / tensor / RowShard")
        if t.dim() != 3 or int(t.shape[-2]) != lay.N:
            _refuse(
                f"structural pair source {tuple(t.shape)}: expected [N_st={lay.N}, N_st, c] or [R_st={lay.R}, N_st, c]"
            )
        if int(t.shape[0]) == lay.N and lay.N != lay.R:
            full_gb = t.numel() * t.element_size() / 1e9 if t.device.type == "cpu" else 0.0
            if t.device.type != "cpu" and src is None:
                src = "device_full"
            t = t[lay.r0 : lay.r1]
            src = src or "host_full"
        elif int(t.shape[0]) == lay.R:
            src = src or ("host_rows" if t.device.type == "cpu" else "device_rows")
        else:
            _refuse(
                f"structural pair source has {int(t.shape[0])} rows, expected N_st={lay.N} or this rank's R_st={lay.R}"
            )
        self.rows, self.src, self.host_gb, self.c = t, src, full_gb, int(t.shape[-1])


def _single_cond(dc, t_hat_noise_level, s_inputs, s_trunk, inplace_safe: bool):
    """Compute the single conditioning as in DiffusionConditioning.forward in diffusion.py."""
    import torch

    single_s = torch.cat(tensors=[s_trunk, s_inputs], dim=-1)
    single_s = dc.linear_no_bias_s(dc.layernorm_s(single_s))
    noise_ratio = (t_hat_noise_level / dc.sigma_data).clamp(min=1e-10)
    noise_n = dc.fourier_embedding(t_hat_noise_level=torch.log(input=noise_ratio) / 4).to(single_s.dtype)
    single_s = single_s.unsqueeze(dim=-3) + dc.linear_no_bias_n(dc.layernorm_n(noise_n)).unsqueeze(dim=-2)
    if inplace_safe:
        single_s += dc.transition_s1(single_s)
        single_s += dc.transition_s2(single_s)
    else:
        single_s = single_s + dc.transition_s1(single_s)
        single_s = single_s + dc.transition_s2(single_s)
    return single_s


def _cond_embed_fn(dc, relp, zrows: _ZRows, device):
    """Return a row-block embedder following DiffusionConditioning.prepare_cache up to the transitions."""
    import torch

    def embed(z_rows, g0, g1):
        zr = (z_rows.to(device, non_blocking=False) if z_rows.device != device else z_rows).to(dtype=torch.float32)
        zt = dc._project_z_trunk(zr) if dc.compress_pair_z else zr
        rel = relp.materialize(slice(g0, g1), slice(None)) if hasattr(relp, "materialize") else relp[..., g0:g1, :, :]
        rel = dc.relpe.linear_no_bias(rel.to(device))
        out = dc._project_pair_z(torch.cat([zt, rel], dim=-1))
        del zr, zt, rel
        return out

    return embed


def _cond_transitions(dc):
    """Return the two pair transitions of _apply_pair_z_transitions as row-local callables."""
    return [lambda x, g0, g1: dc.transition_z1(x), lambda x, g0, g1: dc.transition_z2(x)]


def _extra_rows(extra, lay):
    if extra is None:
        return None, 0
    if int(extra.shape[-1]) != lay.N:
        _refuse(f"{EXTRA_BIAS_KEY} has shape {tuple(extra.shape)}, expected N_st={lay.N} columns")
    if int(extra.shape[-2]) == lay.N and lay.N != lay.R:
        return extra, 0
    if int(extra.shape[-2]) == lay.R:
        return extra, lay.r0
    _refuse(f"{EXTRA_BIAS_KEY} has shape {tuple(extra.shape)}, expected N_st={lay.N} or R_st={lay.R} rows")


def shard_extra_bias(feats: dict, lay) -> None:
    """Replace the extra attention bias in `feats` with this rank's rows.

    Call only when nothing after the diffusion stage reads the whole bias.
    """
    if feats.get(EXTRA_BIAS_ROWS_KEY) or feats.get(EXTRA_BIAS_KEY) is None:
        return
    t = feats[EXTRA_BIAS_KEY]
    if int(t.shape[-2]) != lay.N or int(t.shape[-1]) != lay.N:
        _refuse(f"shard_extra_bias: {EXTRA_BIAS_KEY} {tuple(t.shape)} is not [.., N_st={lay.N}, N_st]")
    feats[EXTRA_BIAS_KEY] = t[..., lay.r0 : lay.r1, :].contiguous()
    feats[EXTRA_BIAS_ROWS_KEY] = True


def dit_block_fns(blk, lay, *, extra=None, fusion: bool = False, normalize=None, inplace_safe: bool = False):
    """Build the row-sharded DiTBlockFns for one DiffusionTransformerBlock.

    The block, from transformer.py, is an AttentionPairBias plus a ConditionedTransitionBlock. With
    upstream's `_attention`, attention on one row chunk follows statement for statement
    `_standard_multihead_attention_stream_pair_bias`.
    """
    DF, _D, _ = _core()
    import torch
    import torch.nn.functional as F
    from opendde.model.modules.primitives import _attention

    apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block
    att = apb.attention
    if getattr(apb, "cross_attention_mode", False):
        _refuse("DiffusionTransformerBlock with cross_attention_mode=True is not supported with --n_gpu > 1")
    if not getattr(apb, "has_s", True):
        _refuse("DiffusionTransformerBlock with has_s=False is not supported with --n_gpu > 1")
    ex, ex_off = _extra_rows(extra, lay)
    H = int(att.num_heads)
    scale = 1.0 / math.sqrt(att.c_hidden)
    # On CPU, use upstream's attention and pair-bias ops.
    on_cuda = bool(getattr(getattr(apb.linear_nobias_z, "weight", None), "is_cuda", False))
    kern = _dit_kernel() if on_cuda else "stock"
    STATS["dit_attn_kernel"] = kern if on_cuda else "stock:cpu"

    def norm(a, s):
        return apb.layernorm_a(a=a, s=s)

    def kv(x):
        k = att.linear_k(x)
        v = att.linear_v(x)
        k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3)  # Same as Attention._prep_qkv for k and v.
        v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3)
        return (k, v)

    def attn(x_q, kvh, bias_q, g):
        g0, g1 = g
        q = att.linear_q(x_q)
        q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3)
        q = q / math.sqrt(att.c_hidden)  # Same as _prep_qkv(apply_scale=True).
        bias = bias_q  # [*, H, q, N_st]
        if ex is not None:
            bias = apb._add_extra_attn_bias_to_chunk(bias, ex, g0 - ex_off, g1 - ex_off)
        bias = apb._align_bias_to_query(bias, x_q, n_pair_dims=2)
        # [*, q, H, d], or None if the kernel rejects the inputs.
        o = _apb_rows(q, kvh[0], kvh[1], bias) if kern == "apb_attn" else None
        if o is None:
            STATS["dit_attn_stock_calls"] += 1
            o = _attention(
                q=q,
                k=kvh[0],
                v=kvh[1],
                attn_bias=bias,
                use_efficient_implementation=att.use_efficient_implementation,
                inplace_safe=inplace_safe,
            )
            o = o.transpose(-2, -3)
        return att._wrap_up(o, x_q)

    def update(a, o_rows, s, rr):
        r0, r1 = rr
        s_rows = s[..., r0:r1, :]
        # AdaLN-zero output gate, as in AttentionPairBias.forward.
        x = torch.sigmoid(apb.linear_a_last(s_rows)) * o_rows
        x = x + a[..., r0:r1, :]
        return ctb(a=x, s=s_rows) + x

    form = _dit_bias_form() if on_cuda else "ln_linear"
    STATS["dit_bias_form"] = (
        ("fused_conv" if fusion else "ln_linear")
        if form == "ln_linear"
        else ("folded_fused" if fusion else "folded_ln_linear")
    ) + ("" if on_cuda else ":cpu")
    if fusion and normalize is None:
        _refuse(
            "enable_efficient_fusion: the DiffusionModule.normalize LayerNorm is required for the fused pair-bias form"
        )
    if form == "ln_linear" and fusion:
        w = (apb.linear_nobias_z.weight * apb.layernorm_z.weight[None, :])[:, :, None, None]

        def bias(z_rows):  # Same as upstream's f_forward: normalize, then a 1x1 conv2d.
            STATS["dit_bias_calls"] += 1
            zn = normalize(z_rows.to(dtype=torch.float32))
            b = F.conv2d(zn.permute(2, 0, 1).contiguous(), w.to(zn.dtype))
            return b.permute(1, 2, 0)
    elif form == "ln_linear":

        def bias(z_rows):
            STATS["dit_bias_calls"] += 1
            return apb.linear_nobias_z(apb.layernorm_z(z_rows.to(dtype=torch.float32)))
    else:
        ln, lin = apb.layernorm_z, apb.linear_nobias_z
        fold = {}

        def _folded(device):
            """Fold the LayerNorm affine into the projection, once per block.

            With `enable_efficient_fusion`, the layernorm_z bias is omitted, as in upstream's fused path.
            """
            if not fold:
                with torch.no_grad():
                    w = lin.weight.detach().to(device=device, dtype=torch.float32)  # [H, c]
                    c = int(w.shape[1])
                    one, zero = torch.ones(c, device=device), None
                    lw = (
                        ln.weight.detach().to(device=device, dtype=torch.float32)
                        if getattr(ln, "weight", None) is not None
                        else one
                    )
                    if fusion:
                        nw = getattr(normalize, "weight", None)
                        nb = getattr(normalize, "bias", None)
                        scale = lw * (nw.detach().to(device=device, dtype=torch.float32) if nw is not None else one)
                        shift = nb.detach().to(device=device, dtype=torch.float32) if nb is not None else zero
                        eps = float(getattr(normalize, "eps", 1e-5))
                    else:
                        scale = lw
                        lb = getattr(ln, "bias", None)
                        shift = lb.detach().to(device=device, dtype=torch.float32) if lb is not None else zero
                        eps = float(getattr(ln, "eps", 1e-5))
                    Wt = (w * scale[None, :]).contiguous()
                    c0 = (w @ shift) if shift is not None else torch.zeros(int(w.shape[0]), device=device)
                    lb2 = getattr(lin, "bias", None)
                    if lb2 is not None and not fusion:
                        c0 = c0 + lb2.detach().to(device=device, dtype=torch.float32)
                    fold.update(Wt=Wt, s=Wt.sum(1), c0=c0, eps=eps)
            return fold

        def bias(z_rows):  # LayerNorm folded into the projection.
            STATS["dit_bias_calls"] += 1
            f = _folded(z_rows.device)
            z = z_rows.to(dtype=torch.float32)
            rows, n, c = int(z.shape[-3]), int(z.shape[-2]), int(z.shape[-1])
            if z.dim() != 3:
                _refuse(f"z must be [rows, N_st, c] for the folded pair bias, got {tuple(z.shape)}")
            zf = z.reshape(rows * n, c)
            var, mu = torch.var_mean(zf, dim=-1, unbiased=False)
            y = torch.matmul(f["Wt"], zf.t())
            y.sub_(f["s"][:, None] * mu[None, :]).mul_(torch.rsqrt(var.add_(f["eps"]))[None, :]).add_(f["c0"][:, None])
            return y.view(-1, rows, n).permute(1, 2, 0)

    return DF.DiTBlockFns(norm, kv, attn, update, bias)


def _dit_bias_form() -> str:
    v = (os.environ.get(ENV_DIT_BIAS) or "folded").strip()
    if v not in ("folded", "ln_linear"):
        _refuse(f"{ENV_DIT_BIAS}={v!r} (folded | ln_linear)")
    return v


def _dit_kernel() -> str:
    v = (os.environ.get(ENV_DIT_KERNEL) or "apb_attn").strip()
    if v not in ("apb_attn", "stock"):
        _refuse(f"{ENV_DIT_KERNEL}={v!r} (apb_attn | stock)")
    return v


def _apb_rows(q, k, v, bias):
    """Run opt_core's pair-bias attention kernel on this rank's query rows."""
    import torch
    from opt_core.kernels import apb_attn as _ak

    H, nq, d = int(q.shape[-3]), int(q.shape[-2]), int(q.shape[-1])
    nk = int(k.shape[-2])
    lead = tuple(q.shape[:-3])
    S = 1
    for x in lead:
        S *= int(x)
    try:
        qs, ks, vs = q.reshape(S, H, nq, d), k.reshape(-1, H, nk, d), v.reshape(-1, H, nk, d)
        if qs.dtype == torch.float32:  # Cast fp32 operands to bf16 for the kernel.
            qs, ks, vs = qs.to(torch.bfloat16), ks.to(torch.bfloat16), vs.to(torch.bfloat16)
            STATS["dit_attn_cast"]["float32->bfloat16"] = STATS["dit_attn_cast"].get("float32->bfloat16", 0) + 1
        if int(ks.shape[0]) != S:
            ks, vs = ks.expand(S, H, nk, d), vs.expand(S, H, nk, d)
        b = bias.reshape(-1, H, nq, nk) if bias.dim() > 4 or bias.dim() < 4 else bias
        if int(b.shape[0]) not in (1, S):
            b = b.expand(S, H, nq, nk) if int(b.shape[0]) == 1 else b.reshape(S, H, nq, nk)
        if int(b.shape[0]) == S and S > 1 and b.stride(0) == 0:
            b = b[:1]
        for t in (qs, ks, vs):
            if t.stride(-1) != 1:
                raise _ak.Unsupported("stride:d_not_unit", "reshape left a non-unit head-dim stride")
        o = _ak.apb_attention(qs, ks, vs, b, scale=1.0)  # q is already scaled by 1/sqrt(d).
    except _ak.Unsupported as e:
        ev = getattr(e, "event", None) or type(e).__name__
        STATS["dit_attn_unsupported"][ev] = STATS["dit_attn_unsupported"].get(ev, 0) + 1
        return None
    STATS["dit_attn_kernel_calls"] += 1
    o = o.view(*lead, nq, H, d)
    if o.dtype != q.dtype:
        o = o.to(q.dtype)
    n_check = int(os.environ.get(ENV_DIT_KERNEL_CHECK, "0") or 0)
    if n_check > 0 and STATS["dit_attn_kernel_calls"] <= n_check:
        from opendde.model.modules.primitives import _attention

        ref = _attention(
            q=q, k=k, v=v, attn_bias=bias, use_efficient_implementation=False, inplace_safe=False
        ).transpose(-2, -3)
        err = float((o.float() - ref.float()).abs().max())
        STATS["dit_attn_maxerr"] = max(err, STATS["dit_attn_maxerr"] or 0.0)
    return o


class StructDiffusion(object):
    """Row-sharded diffusion conditioning, passed through the sampler as `pair_z`."""

    def __init__(self, model, lay):
        self.model, self.lay = model, lay
        self.sched = self.zc = self.cache = self.blocks = None
        self.fusion = bool(getattr(model, "enable_efficient_fusion", False))
        self.n_sample = 1
        self.zsrc = None
        self.band_facts = {}
        self.denoise_calls = 0

    # Tensor-like attributes of the local rows, for code that inspects `pair_z`.
    @property
    def shape(self):
        return tuple(self.zc.shape) if self.zc is not None else (0,)

    def numel(self) -> int:
        return int(self.zc.numel()) if self.zc is not None else 0

    def element_size(self) -> int:
        return int(self.zc.element_size()) if self.zc is not None else 4

    def clone(self):
        _refuse("pair_z.clone(): not supported when pair_z is sharded across GPUs")

    def to(self, *a, **k):
        _refuse("pair_z.to(): not supported when pair_z is sharded across GPUs")


def prime(
    model,
    input_feature_dict: dict,
    z_struct,
    *,
    lay=None,
    n_sample: Optional[int] = None,
    enable_efficient_fusion: Optional[bool] = None,
) -> StructDiffusion:
    """Build the row-sharded diffusion conditioning for one sampling run.

    Call on every rank. Pass the number of samples per denoiser call as `n_sample`, which is used to
    plan memory.
    """
    DF, D, _ = _core()
    import torch

    if os.environ.get("OPENDDE_FOLDCP_MODE", "single") == "distributed":
        _refuse("OPENDDE_FOLDCP_MODE=distributed is not supported with --n_gpu > 1")
    dm = model.diffusion_module
    dc = dm.diffusion_conditioning
    n_struct = None
    from . import tp as _tp

    if isinstance(z_struct, _tp.RowShard):
        n_struct = int(z_struct.lay.N)
    elif hasattr(z_struct, "t") and torch.is_tensor(getattr(z_struct, "t")):
        n_struct = int(z_struct.t.shape[-2])
    elif torch.is_tensor(z_struct):
        n_struct = int(z_struct.shape[-2])
    if lay is None:
        if n_struct is None:
            _refuse(f"structural pair source {type(z_struct).__name__}: cannot read N_st")
        lay = struct_layout(n_struct)
    D.require_sharded(lay, "opendde diffusion stage (tp_diffusion.prime)")
    ctx = StructDiffusion(model, lay)
    if enable_efficient_fusion is not None:
        ctx.fusion = bool(enable_efficient_fusion)
    zrows = _ZRows(z_struct, lay)
    ctx.zsrc = zrows
    STATS["zstruct_src"], STATS["zstruct_host_gb"], STATS["struct_layout"] = (
        zrows.src,
        round(zrows.host_gb, 2),
        lay.facts(),
    )
    device = next(dm.parameters()).device
    cpd = int(dc.c_z_pair_diffusion)
    tr = dm.diffusion_transformer
    S = int(n_sample or 1)
    ctx.n_sample = S
    ctx.sched = DF.DiffusionSchedule.decide(
        lay,
        c_z=zrows.c,
        c_in=zrows.c + 2 * cpd,
        c_cond=cpd,
        H=int(tr.n_heads),
        S=S,
        n_blocks=int(tr.n_blocks),
        c_pair=int(dm.atom_attention_encoder.linear_no_bias_z.weight.shape[0]),
        elt=4,
    )
    relp = input_feature_dict["relp"]
    out = torch.empty((lay.R, lay.N, cpd), dtype=torch.float32, device=device)
    ctx.zc = DF.pair_cond_rows(
        _cond_embed_fn(dc, relp, zrows, device),
        zrows.rows,
        lay,
        c_out=cpd,
        rows=ctx.sched.cond_rows or None,
        transitions=_cond_transitions(dc),
        out=out,
    )
    _bump("zcond_rows", lay.R)
    ctx.cache = DF.PairBiasCache(enabled=ctx.sched.bias_cache)
    extra = input_feature_dict.get(EXTRA_BIAS_KEY)
    STATS["dit_extra_bias"] = (
        "none"
        if extra is None
        else (
            "rows"
            if input_feature_dict.get(EXTRA_BIAS_ROWS_KEY) or (int(extra.shape[-2]) == lay.R and lay.R != lay.N)
            else "full"
        )
    )
    STATS["dit_bias"] = "fused_conv" if ctx.fusion else "ln_linear"
    ctx.blocks = [
        dit_block_fns(b, lay, extra=extra, fusion=ctx.fusion, normalize=getattr(dm, "normalize", None))
        for b in tr.blocks
    ]
    STATS["diff_rollouts"] += 1
    _tp._mark("diffusion_primed") if hasattr(_tp, "_mark") else None
    return ctx


def token_pair_term(enc, input_feature_dict: dict, ctx: StructDiffusion):
    """Compute the token-pair term from a diagonal band of the conditioned rows.

    Follows `AtomAttentionEncoder._add_token_pair_context_to_atom_pair`.
    """
    DF, _D, _ = _core()
    from opendde.model.modules.primitives import rearrange_qk_to_dense_trunk

    lay = ctx.lay
    a2t = input_feature_dict["atom_to_token_idx"]
    idx_q, idx_k, _ = rearrange_qk_to_dense_trunk(
        a2t, a2t, dim_q=-1, dim_k=-1, n_queries=enc.n_queries, n_keys=enc.n_keys, compute_mask=False
    )
    valid = input_feature_dict["pad_info"]["mask_trunked"]
    if valid is None or tuple(valid.shape[-3:]) != (int(idx_q.shape[-2]), int(idx_q.shape[-1]), int(idx_k.shape[-1])):
        _refuse(
            f"pad_info['mask_trunked'] shape {None if valid is None else tuple(valid.shape)} does not match the "
            f"window shape {tuple(idx_q.shape)} x {int(idx_k.shape[-1])}"
        )
    q_idx = idx_q.long().reshape(1, int(idx_q.shape[-2]), int(idx_q.shape[-1]))
    k_idx = idx_k.long().reshape(1, int(idx_k.shape[-2]), int(idx_k.shape[-1]))
    pv = valid.bool().reshape((1,) + tuple(valid.shape[-3:]))
    max_w = int(os.environ[ENV_BAND_W]) if os.environ.get(ENV_BAND_W, "").strip() else None
    max_extra = int(os.environ[ENV_BAND_EXTRA_MAX]) if os.environ.get(ENV_BAND_EXTRA_MAX, "").strip() else None
    plan = DF.band_plan(
        q_idx.to(ctx.zc.device),
        k_idx.to(ctx.zc.device),
        pv.to(ctx.zc.device),
        lay.N,
        max_w=max_w,
        max_extra_rows=max_extra,
    )
    ctx.band_facts = plan.facts()
    proj = lambda z_rows: enc.linear_no_bias_z(enc.layernorm_z(z_rows))  # noqa: E731
    band, extras = DF.pair_band_rows(proj, ctx.zc, lay, plan, rows=ctx.sched.band_rows or None)
    out = DF.band_lookup(band, extras, plan)[0]
    del band, extras
    _bump("diff_band_terms")
    return out


def prepare_cache_sharded(model, input_feature_dict: dict, ctx: StructDiffusion) -> dict:
    """Build the diffusion cache with this rank's rows of the pair conditioning.

    Follows `OpenDDE.prepare_diffusion_cache_for_sampling` in opendde.py.
    """
    from opendde.utils.torch_utils import autocasting_disable_decorator

    dm = model.diffusion_module
    enc = dm.atom_attention_encoder
    f = input_feature_dict

    def build():
        p_lm, c_l = enc.prepare_cache(
            ref_pos=f["ref_pos"],
            ref_charge=f["ref_charge"],
            ref_mask=f["ref_mask"],
            ref_element=f["ref_element"],
            ref_atom_name_chars=f["ref_atom_name_chars"],
            atom_to_token_idx=f["atom_to_token_idx"],
            d_lm=f["d_lm"],
            v_lm=f["v_lm"],
            pad_info=f["pad_info"],
            r_l=None,
            z=None,
            inplace_safe=False,
        )
        term = token_pair_term(enc, f, ctx)
        p_lm = p_lm.unsqueeze(dim=-5)
        if term.dim() == p_lm.dim() - 1:
            term = term.unsqueeze(dim=-5)
        p_lm += term.to(p_lm.dtype)
        del term
        return [p_lm, c_l]

    skip_amp = getattr(getattr(model, "configs", None), "skip_amp", None)
    plc = autocasting_disable_decorator(skip_amp.sample_diffusion)(build)() if skip_amp is not None else build()
    return {"pair_z": ctx, "pair_z_spec": None, "p_lm/c_l": plc}


def denoise_sharded(
    dm,
    ctx: StructDiffusion,
    *,
    x_noisy,
    t_hat_noise_level,
    input_feature_dict,
    s_inputs,
    s_trunk,
    p_lm,
    c_l,
    inplace_safe: bool = False,
    chunk_size=None,
    enable_efficient_fusion: bool = False,
    use_conditioning: bool = True,
    **unused,
):
    """Denoise with this rank's rows of the pair conditioning.

    Follows `DiffusionModule.forward` -> `f_forward` in diffusion.py.
    """
    DF, _D, _ = _core()
    import torch

    if not use_conditioning:
        _refuse("use_conditioning=False is not supported with --n_gpu > 1")
    if bool(enable_efficient_fusion) != bool(ctx.fusion):
        _refuse(
            f"the denoiser was called with enable_efficient_fusion={enable_efficient_fusion}, but sampling was "
            f"initialized with {ctx.fusion}"
        )
    if p_lm is None or c_l is None:
        _refuse("multi-GPU sampling requires the atom encoder cache (p_lm, c_l) from prepare_cache_sharded")
    lay = ctx.lay
    f = input_feature_dict
    dc = dm.diffusion_conditioning
    synced = DF.sync_replicated(x_noisy, "diffusion.x_noisy", mode=_tp_noise_sync())
    if synced is not x_noisy:  # Copy rank 0's noisy coordinates into the sampler's tensor in place.
        x_noisy.copy_(synced)
        del synced
    STATS["noise_guards"] += 1
    r_noisy = x_noisy / torch.sqrt(dm.sigma_data**2 + t_hat_noise_level**2)[..., None, None]
    N_sample = r_noisy.size(-3)
    assert t_hat_noise_level.size(-1) == N_sample
    s_single = _single_cond(dc, t_hat_noise_level, s_inputs, s_trunk, inplace_safe)
    s_trunk_e = s_trunk.unsqueeze(dim=-3)
    z_none = torch.empty(0, device=ctx.zc.device)  # The encoder requires z but ignores it when given p_lm and c_l.
    a_token, q_skip, c_skip, p_skip = dm.atom_attention_encoder(
        f["atom_to_token_idx"], f["ref_pos"], f["ref_charge"], f["ref_mask"], f["ref_atom_name_chars"],
        f["ref_element"], f["d_lm"], f["v_lm"], f["pad_info"],
        r_l=r_noisy,
        s=s_trunk_e,
        z=z_none,
        p_lm=p_lm,
        c_l=c_l,
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )
    a_token = a_token.to(dtype=torch.float32)
    if inplace_safe:
        a_token += dm.linear_no_bias_s(dm.layernorm_s(s_single))
    else:
        a_token = a_token + dm.linear_no_bias_s(dm.layernorm_s(s_single))
    a_token = DF.diffusion_transformer_sharded(
        ctx.blocks,
        a_token.to(dtype=torch.float32),
        s_single.to(dtype=torch.float32),
        ctx.zc,
        lay,
        schedule=ctx.sched,
        bias_cache=ctx.cache,
    )
    _bump("dit_local_queries", lay.R * len(ctx.blocks))
    a_token = dm.layernorm_a(a_token)
    r_update = dm.atom_attention_decoder(
        atom_to_token_idx=f["atom_to_token_idx"],
        a=a_token,
        q_skip=q_skip,
        c_skip=c_skip,
        p_skip=p_skip,
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )
    s_ratio = (t_hat_noise_level / dm.sigma_data)[..., None, None].to(r_update.dtype)
    x_denoised = (
        1 / (1 + s_ratio**2) * x_noisy + t_hat_noise_level[..., None, None] / torch.sqrt(1 + s_ratio**2) * r_update
    ).to(r_update.dtype)
    ctx.denoise_calls += 1
    _bump("diff_denoise_calls")
    return x_denoised


@contextlib.contextmanager
def sharded_denoiser(dm, ctx: StructDiffusion):
    """Patch `dm.forward` to send calls with `pair_z=ctx` to :func:`denoise_sharded`."""

    def forward(
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk=None,
        pair_z=None,
        p_lm=None,
        c_l=None,
        inplace_safe=False,
        chunk_size=None,
        use_conditioning=True,
        enable_efficient_fusion=False,
        pair_z_spec=None,
        **kw,
    ):
        if pair_z is not ctx:
            return type(dm).forward(
                dm, x_noisy, t_hat_noise_level, input_feature_dict, s_inputs, s_trunk, z_trunk, pair_z, p_lm, c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
                enable_efficient_fusion=enable_efficient_fusion,
                pair_z_spec=pair_z_spec,
                **kw,
            )
        if pair_z_spec is not None:
            _refuse("pair_z_spec (Fold-CP shard metadata) is not supported with --n_gpu > 1")
        return denoise_sharded(
            dm,
            ctx,
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat_noise_level,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            p_lm=p_lm,
            c_l=c_l,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            enable_efficient_fusion=enable_efficient_fusion,
            use_conditioning=use_conditioning,
        )

    forward._rowpair_tp = True
    had = "forward" in dm.__dict__
    prev = dm.__dict__.get("forward")
    dm.forward = forward
    try:
        yield ctx
    finally:
        if had:
            dm.forward = prev
        else:
            del dm.forward


def run_sample_diffusion_stage(model, stock_stage, ctx: StructDiffusion, **kw):
    """Run upstream's diffusion stage with the row-sharded denoiser."""
    DF, _D, _ = _core()
    cache = kw.get("cache") or {}
    if cache.get("pair_z") is not ctx:
        _refuse(
            "run_sample_diffusion_stage: cache['pair_z'] must be the sharded conditioning from prepare_cache_sharded"
        )
    cfg = getattr(model, "configs", None)
    guidance = _cfg(_cfg(cfg, "sample_diffusion"), "guidance")
    if guidance is not None and bool(_cfg(guidance, "enable", False)):
        _refuse("training-free guidance (configs.sample_diffusion.guidance.enable) is not supported with --n_gpu > 1")
    kw = dict(kw)
    kw["z"] = None
    n = kw.get("N_sample")
    dcs = _cfg(_cfg(cfg, "infer_setting"), "sample_diffusion_chunk_size")
    per_call = min(int(n), int(dcs)) if (n and dcs) else (int(n) if n else ctx.n_sample)
    if per_call != ctx.n_sample:
        ctx.n_sample = per_call
    with sharded_denoiser(model.diffusion_module, ctx):
        coords = stock_stage(model, **kw)
    coords = _rank0_coordinates(coords, DF, _D)
    STATS["noise_guards"] += 1
    return coords


SPREAD_REFUSE_A = 1.0  # Largest cross-rank coordinate spread in angstroms allowed outside deterministic mode.


def _tp_noise_sync() -> str:
    from . import tp as _tp

    return _tp._noise_sync()


def _rank0_coordinates(coords, DF, D):
    import torch

    mine = coords.detach().clone()
    x0 = DF.sync_replicated(coords, "diffusion.coordinate", mode="bcast")
    spread = (mine - x0).abs().max().reshape(1).to(torch.float32)
    D.allreduce_(spread, op="max")
    val = float(spread.item())
    STATS["rank_spread_A"] = max(float(STATS.get("rank_spread_A") or 0.0), val)
    try:
        from opt_core.mem.rowpair import evidence as _ev

        _ev.record_schedule(diff_rank_spread_A=round(STATS["rank_spread_A"], 6))
    except Exception:
        pass
    from . import tp as _tp

    if _tp._det_level_on() and val != 0.0:  # Deterministic mode requires bit-identical results across ranks.
        _refuse(
            f"diffusion.coordinate: sampled coordinates differ by up to {val:.3e} A across GPUs but must be "
            "identical in deterministic mode"
        )
    if val > SPREAD_REFUSE_A:
        _refuse(
            "diffusion.coordinate: sampled coordinates diverged across GPUs (max difference "
            f"{val:.3f} A > {SPREAD_REFUSE_A} A)"
        )
    return x0


def release(ctx: Optional[StructDiffusion]) -> None:
    if ctx is None:
        return
    if ctx.cache is not None:
        ctx.cache.clear()
    ctx.zc = None
    ctx.blocks = None


def fields() -> list:
    lay = STATS.get("struct_layout") or {}
    out = [
        ("diff_stage", "rows" if STATS["diff_rollouts"] else "unused"),
        ("zstruct_src", STATS["zstruct_src"]),
        ("zstruct_host_gb", STATS["zstruct_host_gb"]),
        ("struct_N", lay.get("N")),
        ("struct_rows", f"{lay.get('r0')}:{lay.get('r1')}" if lay else None),
        ("zcond_rows", STATS["zcond_rows"]),
        ("dit_local_queries", STATS["dit_local_queries"]),
        ("dit_bias", STATS["dit_bias"]),
        ("dit_extra_bias", STATS["dit_extra_bias"]),
        ("diff_denoise_calls", STATS["diff_denoise_calls"]),
        ("diff_band_terms", STATS["diff_band_terms"]),
        ("diff_noise_guards", STATS["noise_guards"]),
        ("diff_rank_spread_A", STATS["rank_spread_A"]),
        ("dit_attn_kernel", STATS["dit_attn_kernel"]),
        ("dit_attn_kernel_calls", STATS["dit_attn_kernel_calls"]),
        ("dit_attn_stock_calls", STATS["dit_attn_stock_calls"]),
        (
            "dit_attn_unsupported",
            ",".join(f"{k}:{v}" for k, v in sorted(STATS["dit_attn_unsupported"].items())) or "none",
        ),
        ("dit_attn_maxerr", STATS["dit_attn_maxerr"]),
        ("dit_attn_cast", ",".join(f"{k}:{v}" for k, v in sorted(STATS["dit_attn_cast"].items())) or "none"),
        ("dit_bias_form", STATS["dit_bias_form"]),
        ("dit_bias_calls", STATS["dit_bias_calls"]),
        ("diff_replicated_by_design", REPLICATED_BY_DESIGN),
    ]
    try:
        from opt_core.mem.rowpair import evidence as _ev

        sch = dict(_ev.schedule_fields())
        out += [(k, sch[k]) for k in sorted(sch) if k.startswith("diff_")]
    except Exception:
        pass
    return out
