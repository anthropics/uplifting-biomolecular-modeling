# Portions derived from Protenix v2.0.0 (https://github.com/bytedance/Protenix), Copyright 2024 ByteDance and/or its affiliates,
# used under the Apache License, Version 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): splits the MSA
# module across several GPUs.
"""Tensor-parallel re-statement of Protenix-2.x `MSAModule.forward` for inference.

The pair tensor z is sharded by rows and the MSA tensor m [S, R, c_m] by tokens, where S is the MSA
depth and R is this rank's token count. Call these functions under the same autocast context as the
upstream trunk.

Follows the protenix 2.0.0 wheel: protenix/model/modules/pairformer.py : MSAPairWeightedAveraging
(343-424), MSAStack (425-574), MSABlock (575-681), MSAModule (682-918), and
protenix/model/triangular/layers.py : OuterProductMean (657-787).
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional, Tuple

import torch
import torch.nn.functional as F  # noqa: F401

from protenix.model.utils import is_fp16_enabled, sample_indices

from ptx_tp.dist import Layout, all_gather_rows, allreduce_checksum
from ptx_tp._rows import ZBLK, broadcast_tensor, zadd, zblocks, zrows, zwrite  # noqa: F401

__all__ = [
    "tp_msa_module",
    "tp_msa_embed",
    "tp_msa_block",
    "tp_msa_stack",
    "tp_msa_pair_weighted_averaging",
    "tp_outer_product_mean",
    "tp_outer_product_mean_iter",
    "tp_pair_stack_block",
    "all_gather_tokens",
    "zadd_rows",
    "MEMORY_KNOBS",
]

# Optional memory-saving settings for very large N. Block sizes other than None can change rounding.
MEMORY_KNOBS: Dict[str, Optional[int]] = {
    "opm_j_block": None,
    "pwa_s_sub": None,
    # Byte limit on the gathered [S, N, c_m] for running the OPM projections as upstream's code,
    # verbatim. Sharded projections can round differently from upstream on some GPUs.
    "opm_full_ab_max_bytes": 16 << 30,
}


def _pairformer_api():
    from ptx_tp.trimul import tp_trimul  # noqa: WPS433
    from ptx_tp.triatt import tp_triatt  # noqa: WPS433
    from ptx_tp.rowlocal import tp_transition  # noqa: WPS433

    return tp_trimul, tp_triatt, tp_transition


def all_gather_tokens(x_shard: torch.Tensor, layout: Layout) -> torch.Tensor:
    """Gather token shards from [S, R, C] into [S, N, C]."""
    assert x_shard.dim() == 3, f"expected [S, R, C], got {tuple(x_shard.shape)}"
    xt = x_shard.transpose(0, 1).contiguous()
    full = all_gather_rows(xt, layout)
    return full.transpose(0, 1)


def zadd_rows(z, delta: torch.Tensor, layout: Layout, l0: int = 0) -> None:
    n = delta.shape[0]
    for a, b in zblocks(n):
        zadd(z, l0 + a, l0 + b, delta[a:b])


def _zmeta(z, layout: Layout):
    blk = zrows(z, 0, min(layout.R, 1))
    return blk.dtype, blk.device, blk.shape[-1]


def _stock_pair_kwargs(triangle_multiplicative, triangle_attention, inplace_safe, chunk_size):
    return dict(
        triangle_multiplicative=triangle_multiplicative,
        triangle_attention=triangle_attention,
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )


def tp_msa_embed(
    msa_module,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    layout: Layout,
    *,
    strict_rng: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Embed the sampled MSA and return (m_shard [S, R, c_m], indices).

    Sampling runs on every rank to consume RNG as upstream does.

    Reproduces MSAModule.forward lines 854-900.
    """
    mod = msa_module
    dim_dict = {feat_name: -2 for feat_name in mod.input_feature}
    cutoff = mod.msa_configs["train_cutoff"] if mod.training else mod.msa_configs["test_cutoff"]
    lower_bound = mod.msa_configs["train_lowerb"] if mod.training else mod.msa_configs["test_lowerb"]
    msa = input_feature_dict["msa"]
    msa_len = msa.size(dim=dim_dict["msa"])
    # The sampling below uses identical statements to sample_msa_feature_dict_random_without_replacement.
    indices = sample_indices(
        n=msa_len, device=msa.device, lower_bound=lower_bound, strategy=mod.msa_configs["strategy"]
    )
    if cutoff > 0:
        indices = indices[:cutoff]
    if strict_rng:
        allreduce_checksum(indices, "tp_msa_embed.sample_indices")
    else:
        indices = broadcast_tensor(indices.contiguous(), src=0)

    tok = slice(0, msa.shape[-1]) if layout.replicated else layout.rows()
    msa_feat = {
        feat_name: torch.index_select(input=input_feature_dict[feat_name], dim=dim, index=indices)[..., tok]
        for feat_name, dim in dim_dict.items()
    }
    n_token_full = msa.shape[-1]  # Upstream's threshold uses the full token count, not the shard's.
    if (not mod.training) and n_token_full > 2000:
        msa_feat["msa"] = mod.one_hot_fp32(msa_feat["msa"], num_classes=mod.input_feature["msa"])
    else:
        msa_feat["msa"] = torch.nn.functional.one_hot(  # pylint: disable=not-callable
            msa_feat["msa"], num_classes=mod.input_feature["msa"]
        )
    target_shape = msa_feat["msa"].shape[:-1]
    msa_sample = torch.cat(
        [msa_feat[name].reshape(*target_shape, d) for name, d in mod.input_feature.items()], dim=-1
    )
    del msa_feat
    m_shard = mod.linear_no_bias_m(msa_sample)
    del msa_sample
    # Run the GEMM on the full replicated s_inputs, then slice, so the GEMM shape and rounding match upstream.
    s_emb = mod.linear_no_bias_s(s_inputs)
    m_shard = m_shard + s_emb[..., tok, :]
    return m_shard, indices


def tp_msa_pair_weighted_averaging(
    pwa, m_shard: torch.Tensor, z_shard, layout: Layout, *, s_sub: Optional[int] = None
) -> torch.Tensor:
    """Return the pair-weighted averaging update [S, R, c_m] for this rank's rows."""
    if layout.replicated:
        return pwa(m_shard, z_shard)
    s_sub = MEMORY_KNOBS["pwa_s_sub"] if s_sub is None else s_sub
    m_ln = _ln_blocked(pwa.layernorm_m, m_shard)
    if layout.R > 0:
        b = torch.cat(
            [pwa.linear_no_bias_z(pwa.layernorm_z(zrows(z_shard, i0, i1))) for (i0, i1) in zblocks(layout.R)], dim=0
        )
    else:
        b = pwa.linear_no_bias_z(pwa.layernorm_z(zrows(z_shard, 0, 0)))
    w = pwa.softmax_w(b)
    del b
    S = m_ln.shape[0]
    pieces = [(0, S)] if not s_sub else [(s0, min(S, s0 + s_sub)) for s0 in range(0, S, s_sub)]
    out = None
    for s0, s1 in pieces:
        m_ln_p = m_ln if (s0 == 0 and s1 == S) else m_ln[s0:s1]
        m_ln_full = all_gather_tokens(m_ln_p, layout).contiguous()
        v = pwa.linear_no_bias_mv(m_ln_full)
        del m_ln_full
        v = v.reshape(*v.shape[:-1], pwa.n_heads, pwa.c)
        g = torch.sigmoid(pwa.linear_no_bias_mg(m_ln_p))
        g = g.reshape(*g.shape[:-1], pwa.n_heads, pwa.c)
        wv = torch.einsum("...ijh,...mjhc->...mihc", w, v)
        o = g * wv
        o = o.reshape(*o.shape[:-2], pwa.n_heads * pwa.c)
        o = pwa.linear_no_bias_out(o)
        del v, g, wv
        if len(pieces) == 1:
            out = o
        else:
            if out is None:
                out = o.new_empty((S,) + tuple(o.shape[1:]))
            out[s0:s1] = o
        del o
    del w, m_ln
    return out


def tp_msa_stack(stack, m_shard: torch.Tensor, z_shard, layout: Layout) -> torch.Tensor:
    """Run MSAStack.inference_forward on the token shard."""
    if stack.training:
        raise NotImplementedError("ptx_tp.msa: MSAStack TP is inference-only (module.eval())")
    if layout.replicated:
        return stack(m_shard, z_shard)
    chunk_size = stack.msa_chunk_size
    num_msa = m_shard.shape[-3]
    no_chunks = num_msa // chunk_size + (num_msa % chunk_size != 0)
    for i in range(no_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, num_msa)
        m_shard[start:end, :, :] += tp_msa_pair_weighted_averaging(
            stack.msa_pair_weighted_averaging, m_shard[start:end, :, :], z_shard, layout
        )
        m_shard[start:end, :, :] += stack.transition_m(m_shard[start:end, :, :])
    return m_shard


def tp_outer_product_mean_iter(
    opm,
    m_shard: torch.Tensor,
    layout: Layout,
    *,
    chunk_size: Optional[int] = None,
    inplace_safe: bool = False,
    j_block: Optional[int] = None,
) -> Iterator[Tuple[int, int, torch.Tensor]]:
    """Yield (l0, l1, update), where update is the outer product mean for local rows l0:l1.

    Follows OuterProductMean.forward, including the dtype branch at layers.py 776-787.
    """
    assert not layout.replicated
    j_block = MEMORY_KNOBS["opm_j_block"] if j_block is None else j_block
    if is_fp16_enabled():
        with torch.amp.autocast("cuda", enabled=False):
            yield from _tp_opm_iter(opm, m_shard.float(), layout, chunk_size, inplace_safe, j_block)
    else:
        yield from _tp_opm_iter(opm, m_shard, layout, chunk_size, inplace_safe, j_block)


def _tp_opm_iter(opm, m: torch.Tensor, layout: Layout, chunk_size, inplace_safe, j_block=None):
    assert m.dim() == 3, f"expected m_shard [S, R, c_m], got {tuple(m.shape)}"
    S, R = m.shape[-3], m.shape[-2]
    N = layout.N
    budget = MEMORY_KNOBS.get("opm_full_ab_max_bytes")
    full_ab = budget is not None and (S * N * m.shape[-1] * m.element_size()) <= int(budget)
    if full_ab:
        # Here the projections are upstream's code, verbatim, on the full token range (layers.py
        # 738-757), so shapes and strides match upstream.
        m_full = all_gather_tokens(m, layout).contiguous()
        mask = m_full.new_ones(m_full.shape[:-1])
        ln = _ln_blocked(opm.layer_norm, m_full)
        del m_full
        mask = mask.unsqueeze(-1)
        a = opm.linear_1(ln)
        a = a * mask
        b = opm.linear_2(ln)
        b = b * mask
        del ln
        a = a.transpose(-2, -3)
        b_full = b.transpose(-2, -3)
        del b
        a = a[layout.r0 : layout.r1]
        mask_rows = mask[:, layout.r0 : layout.r1]
        mask_full = mask
    else:
        mask = m.new_ones(m.shape[:-1])
        ln = _ln_blocked(opm.layer_norm, m)
        mask = mask.unsqueeze(-1)
        a = opm.linear_1(ln)
        a = a * mask
        b = opm.linear_2(ln)
        b = b * mask
        del ln
        a = a.transpose(-2, -3)
        b = b.transpose(-2, -3)
        b_full = all_gather_rows(b.contiguous(), layout)
        del b
        mask_rows = mask
        mask_full = m.new_ones((S, N, 1))
    # Compute the mask norm with upstream's einsum so that its rounding matches upstream exactly.
    norm = torch.einsum("...abc,...adc->...bdc", mask_rows, mask_full)
    norm = norm + opm.eps
    r0 = layout.r0
    grid = [(0, R)] if chunk_size is None else [(c0 - r0, c1 - r0) for (c0, c1) in layout.chunks(chunk_size)]
    for l0, l1 in grid:
        if not j_block:
            outer = opm._opm(a[l0:l1], b_full)
        else:
            outer = None
            for j0 in range(0, N, j_block):
                j1 = min(N, j0 + j_block)
                pj = opm._opm(a[l0:l1], b_full[j0:j1])
                if outer is None:
                    outer = pj.new_zeros((l1 - l0, N) + tuple(pj.shape[2:]))
                outer[:, j0:j1] = pj
                del pj
        if inplace_safe:
            outer /= norm[l0:l1]
        else:
            outer = outer / norm[l0:l1]
        yield (l0, l1, outer)
        del outer
    del a, b_full, norm


def tp_outer_product_mean(
    opm,
    m_shard: torch.Tensor,
    layout: Layout,
    *,
    chunk_size: Optional[int] = None,
    inplace_safe: bool = False,
    j_block: Optional[int] = None,
) -> torch.Tensor:
    if layout.replicated:
        return opm(m_shard, chunk_size=chunk_size, inplace_safe=inplace_safe)
    out = None
    for l0, l1, piece in tp_outer_product_mean_iter(
        opm, m_shard, layout, chunk_size=chunk_size, inplace_safe=inplace_safe, j_block=j_block
    ):
        if chunk_size is None:
            return piece
        if out is None:
            out = piece.new_zeros((layout.R,) + tuple(piece.shape[1:]))
        out[l0:l1] = piece
    if out is None:
        out = torch.zeros((0, layout.N, opm.c_z), dtype=m_shard.dtype, device=m_shard.device)
    return out


def _ln_blocked(ln_mod, x, limit=None):
    """Apply LayerNorm in dim-0 blocks to inputs of at least `limit` elements (default 2^31).

    PyTorch's layer_norm gives wrong results above 2^32 elements.
    """
    import os as _os

    lim = int(_os.environ.get("PTX_TP_LN_NUMEL_LIMIT", str(2**31))) if limit is None else int(limit)
    if x.numel() < lim or x.shape[0] <= 1:
        return ln_mod(x)
    per_row = max(1, x.numel() // x.shape[0])
    step = max(1, (lim - 1) // per_row)
    out = None
    for s0 in range(0, x.shape[0], step):
        y = ln_mod(x[s0 : s0 + step])
        if out is None:
            out = torch.empty((x.shape[0],) + tuple(y.shape[1:]), dtype=y.dtype, device=y.device)
        out[s0 : s0 + step] = y
        del y
    return out


def _opmem(tag, layout):
    """Print this rank's GPU memory use at large N."""
    try:
        import os as _os

        if layout.N >= int(_os.environ.get("PTX_TP_PAIROP_MEM_N", "15000")) and torch.cuda.is_available():
            print(
                f"[ptx_tp pairop r{layout.rank}] {tag}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB | "
                f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} | max "
                f"{torch.cuda.max_memory_allocated() / 2**30:.2f}",
                flush=True,
            )
    except Exception:
        pass


def tp_pair_stack_block(
    block,
    z_shard,
    layout: Layout,
    *,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = False,
    chunk_size: Optional[int] = None,
):
    """Run a pair-only Pairformer block (c_s == 0) on a z shard.

    Follows PairformerBlock.forward (pairformer.py 138-216).
    """
    if layout.replicated:
        _, z = block(
            None,
            z_shard,
            None,
            **_stock_pair_kwargs(triangle_multiplicative, triangle_attention, inplace_safe, chunk_size),
        )
        return z
    assert getattr(block, "c_s", 0) == 0, "tp_pair_stack_block handles the c_s == 0 pair stack only"
    tp_trimul, tp_triatt, tp_transition = _pairformer_api()
    att_kw = dict(triangle_attention=triangle_attention, chunk_size=chunk_size, inplace_safe=inplace_safe)
    z = z_shard
    if (not inplace_safe) and torch.is_tensor(z):
        z = z.clone()
    c = z.shape[-1] if torch.is_tensor(z) else -1
    _opmem(f"c={c} before tri_mul_out", layout)
    z = tp_trimul(block.tri_mul_out, z, layout, outgoing=True, with_add=True)
    _opmem(f"c={c} before tri_mul_in", layout)
    z = tp_trimul(block.tri_mul_in, z, layout, outgoing=False, with_add=True)
    try:
        from ptx_tp.triatt import tp_triatt_ as _tta_
        from ptx_tp.rowlocal import tp_transition_add_ as _tra_
    except ImportError:
        _tta_ = _tra_ = None
    if _tta_ is not None:
        _opmem(f"c={c} before tri_att_start", layout)
        _tta_(block.tri_att_start, z, layout, starting=True, **att_kw)
        _opmem(f"c={c} before tri_att_end", layout)
        _tta_(block.tri_att_end, z, layout, starting=False, **att_kw)
        _opmem(f"c={c} before transition", layout)
        _tra_(block.pair_transition, z, layout)
        _opmem(f"c={c} after transition", layout)
        return z
    upd = tp_triatt(block.tri_att_start, z, layout, starting=True, **att_kw)
    zadd_rows(z, upd, layout)
    del upd
    upd = tp_triatt(block.tri_att_end, z, layout, starting=False, **att_kw)
    zadd_rows(z, upd, layout)
    del upd
    upd = tp_transition(block.pair_transition, z)
    zadd_rows(z, upd, layout)
    del upd
    return z


def tp_msa_block(
    block,
    m_shard: torch.Tensor,
    z_shard,
    layout: Layout,
    *,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = False,
    chunk_size: Optional[int] = None,
):
    """Run one MSA block on the sharded m and z.

    Follows MSABlock.forward (pairformer.py 659-679).
    """
    if layout.replicated:
        return block(
            m_shard,
            z_shard,
            None,
            **_stock_pair_kwargs(triangle_multiplicative, triangle_attention, inplace_safe, chunk_size),
        )
    z = z_shard
    if (not inplace_safe) and torch.is_tensor(z):
        z = z.clone()
    # Communication
    for l0, l1, piece in tp_outer_product_mean_iter(
        block.outer_product_mean_msa, m_shard, layout, chunk_size=chunk_size, inplace_safe=inplace_safe
    ):
        zadd_rows(z, piece, layout, l0)
        del piece
    if not block.is_last_block:
        m_shard = tp_msa_stack(block.msa_stack, m_shard, z, layout)
    z = (
        tp_pair_stack_block(
            block.pair_stack,
            z,
            layout,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=True,
            chunk_size=chunk_size,
        )
        if inplace_safe
        else tp_pair_stack_block(
            block.pair_stack,
            z,
            layout,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=False,
            chunk_size=chunk_size,
        )
    )
    if not block.is_last_block:
        return m_shard, z
    return None, z


def tp_msa_module(
    msa_module,
    input_feature_dict: Dict[str, Any],
    z_shard,
    s_inputs: torch.Tensor,
    layout: Layout,
    *,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = False,
    chunk_size: Optional[int] = None,
    strict_rng: bool = True,
):
    """Run the MSA module tensor-parallel and return the updated z shard.

    Follows MSAModule.forward (pairformer.py 809-916).
    """
    mod = msa_module
    if mod.n_blocks < 1:
        return z_shard
    if "msa" not in input_feature_dict:
        return z_shard
    if input_feature_dict["msa"].dim() < 2:
        return z_shard
    if layout.replicated:
        return mod(
            input_feature_dict,
            z_shard,
            s_inputs,
            None,
            **_stock_pair_kwargs(triangle_multiplicative, triangle_attention, inplace_safe, chunk_size),
        )
    if mod.training:
        raise NotImplementedError("ptx_tp.msa: inference only (call msa_module.eval())")
    m_shard, _ = tp_msa_embed(mod, input_feature_dict, s_inputs, layout, strict_rng=strict_rng)
    z = z_shard
    for block in mod.blocks:
        m_shard, z = tp_msa_block(
            block,
            m_shard,
            z,
            layout,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
    return z


# Imported last to avoid a circular import with ptx_tp.template.
from ptx_tp.template import (
    compact_template_features,
    template_embedder_is_active,  # noqa: E402
    template_pair_rows,
    tp_template_embedder,
)

__all__ += ["tp_template_embedder", "template_embedder_is_active", "compact_template_features", "template_pair_rows"]
