"""Run the ESMFold2 MSA encoder on this rank's rows of the row-sharded pair tensor.

Pair rows [1, R, N, 256] are never gathered. The MSA tensor [1, N, M, d_msa] is replicated on every rank.

Follows modeling_esmfold2.py `MSAEncoder` / `MSAEncoderBlock`; modeling_esmfold2_common.py
`OuterProductMean` / `MSAPairWeightedAveraging`.
"""

from __future__ import annotations

import collections
import os
import sys
import types
from typing import Callable, Mapping, MutableMapping, Optional

from opt_core.mem.rowpair import RowpairRefused

__all__ = [
    "install_msa_rows", "uninstall_msa_rows", "msa_encoder_rows", "pair_ops", "opm_add_rows_", "pwa_delta_rows",
    "msa_transition_replicated", "guard_msa_features", "feature_fingerprint", "pair_mask_rows", "resolve_pair_block",
    "census_facts", "PAIR_BLOCK_NAME", "TRIMUL_DISPATCH", "REPLICATED", "P1_LEVERS_REPLACED", "P1_LEVERS_KEPT",
    "GUARDED_FEATURES", "pair_transition_rows", "pair_transition_word", "ENV_PAIR_TRANSITION_ROWS",
    "MSA_PAIR_TRANSITION_ROWS_DEFAULT", "MSA_TRANSITION_TOKENS", "PWA_BIAS_ROWS",
]

PAIR_BLOCK_NAME = "pair_block_rows_"  # Name of the row-sharded pair-block function in esmfold2_opt.rowpair.
# Patch required in rowpair.PATCHES for row-sharded triangle multiplication.
TRIMUL_DISPATCH = "TriangleMultiplicativeBlock.forward"
REPLICATED = ("msa_m", "msa_features", "msa_transition")
P1_LEVERS_REPLACED = ("t12", "t13", "m1")
P1_LEVERS_KEPT = ("t11",)
V2_LEVERS_ON_ROWS = ("m15", "t15msa")
GUARDED_FEATURES = ("msa_oh", "msa_attention_mask", "has_deletion", "deletion_value")
STATS = collections.Counter()
MSA_TRANSITION_TOKENS = 256  # Tokens per msa_transition call, bounding its hidden activations.
PWA_BIAS_ROWS = 256  # Query rows per pair-bias call, to bound its temporary [rows, N, C_z] tensors.
ENV_PWA_QBLOCK = "ROWPAIR_PWA_QBLOCK"
ENV_PAIR_TRANSITION_ROWS = "EF2_ROWPAIR_MSA_TRANSITION_ROWS"  # Rows per PairTransition chunk in the MSA encoder.
MSA_PAIR_TRANSITION_ROWS_DEFAULT = 64


def pair_transition_rows(environ=None) -> int:
    """Return the MSA PairTransition chunk size in rows."""
    from . import rowpair as RP

    environ = os.environ if environ is None else environ
    for name in (ENV_PAIR_TRANSITION_ROWS, RP.ENV_TRANSITION_ROWS):
        v = str(environ.get(name, "") or "").strip()
        if v:
            try:
                n = int(v)
            except ValueError:
                n = -1
            if n < 0:
                raise RowpairRefused(
                    f"{name} must be a non-negative integer (0 keeps the model's chunk_size), got {v!r}"
                )
            return n
    return MSA_PAIR_TRANSITION_ROWS_DEFAULT


def pair_transition_word(pt_rows: int, n_blocks: int) -> str:
    return f"rows:{int(pt_rows)}x{int(n_blocks)}" if int(pt_rows) > 0 else "whole"


def census_facts(**extra) -> dict:
    facts = {
        "msa": "rows",
        "msa_m": "replicated",
        "msa_features": "guarded",
        "msa_transition": "replicated",
        "msa_opm": "rows_inplace",
        "msa_pwa": "rows_softmax_local+allgather_out_rows",
        "msa_trimul": "reference_rows",
        "msa_z_gathers": 0,
        "msa_p1_levers_replaced": ",".join(P1_LEVERS_REPLACED),
        "msa_p1_levers_kept": ",".join(P1_LEVERS_KEPT),
    }
    facts.update(kit_kernel_words())
    facts.update(extra)
    return facts


def _record(census: Optional[MutableMapping], **facts) -> None:
    from opt_core.mem.rowpair import evidence as EV

    EV.record_schedule(**facts)
    if census is not None:
        if hasattr(census, "update"):
            census.update(facts)
        else:
            for k, v in facts.items():
                census[k] = v


def kit_msa_kernels() -> dict:
    """Return the enabled single-GPU MSA kernels that the row-sharded encoder calls directly."""
    out = {"m15": None, "t15msa": None}
    v2 = sys.modules.get("ef2_msa_v2")
    try:
        if v2 is not None and "m15" in (v2.levers_on() or []) and callable(getattr(v2, "mtr_fused", None)):
            out["m15"] = v2
    except Exception:  # noqa: BLE001
        pass
    p2 = sys.modules.get("ef2_pair_v2")
    try:
        if (
            p2 is not None
            and (p2.levers_on() or {}).get("t15msa")
            and callable(getattr(p2, "_pair_transition_residual_v2", None))
        ):
            out["t15msa"] = p2
    except Exception:  # noqa: BLE001
        pass
    return out


def kit_kernel_words(kernels: Optional[dict] = None) -> dict:
    k = kernels if kernels is not None else kit_msa_kernels()
    return {
        "msa_m15": "token_blocks_inplace" if k.get("m15") is not None else "off",
        "msa_t15msa": "row_blocks_inplace" if k.get("t15msa") is not None else "off",
    }


def pair_mask_rows(tok_mask, g0: int, g1: int):
    """Return rows [g0, g1) of the pair attention mask as bool [B, g1-g0, N]."""
    return tok_mask[:, g0:g1].unsqueeze(2) & tok_mask.unsqueeze(1)


def guard_msa_features(feats: Mapping[str, object], enabled: Optional[bool] = None) -> dict:
    """Raise RowpairRefused if the replicated MSA features differ across ranks."""
    from opt_core.mem.rowpair import dist as RD

    if enabled is None:
        enabled = True
    if not enabled:
        return {}
    out = {}
    for name in GUARDED_FEATURES:
        t = feats.get(name)
        if t is not None:
            out[name] = RD.allreduce_checksum(
                feature_fingerprint(t), name=f"msa_features.{name}", raise_on_mismatch=True
            )
    return out


def feature_fingerprint(t):
    """Return a position-weighted per-token checksum [B, N] in float64.

    A plain sum cannot tell one-hot features apart.
    """
    import torch

    x = t.detach()
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    x = x.reshape(int(x.shape[0]), int(x.shape[1]), -1).to(torch.float64)
    w = torch.arange(1, int(x.shape[-1]) + 1, dtype=torch.float64, device=x.device)
    return (x * w).sum(dim=-1)


def opm_add_rows_(opm, m, msa_mask, z, layout, *, rows: Optional[int] = None, budget_bytes: Optional[int] = None):
    """Add this rank's OuterProductMean rows into z [R, N, C] in place.

    The operations on m are upstream's code (modeling_esmfold2_common.py:2760-2764). Callers must
    use the return value, since z may be converted to a wider dtype.
    """
    import torch
    from opt_core.mem.rowpair import msa as RM

    if m.dim() != 4 or int(m.shape[0]) != 1:
        raise RowpairRefused(f"opm_add_rows_: m {tuple(m.shape)} must be [1, N, M, d_msa] (B == 1)")
    if z.dim() != 3 or int(z.shape[0]) != layout.R or int(z.shape[1]) != layout.N:
        raise RowpairRefused(
            f"opm_add_rows_: expected z with this rank's shard shape [{layout.R}, {layout.N}, C], got {tuple(z.shape)}"
        )
    m_norm = opm.norm(m)
    x = opm.W(m_norm) * msa_mask.unsqueeze(-1).to(m_norm.dtype)
    del m_norm
    a, b = x.chunk(2, dim=-1)  # [1, N, M, d_hidden] each.
    mask_f = msa_mask.to(a.dtype)
    divide_first = bool(getattr(opm, "divide_outer_before_proj", False))

    def outer_fn(a_blk, b_all, g0: int, g1: int):
        n_valid = (mask_f[:, g0:g1] @ mask_f.transpose(-1, -2)).unsqueeze(-1).clamp(min=1.0)
        outer = torch.einsum("bimc,bjmd->bijcd", a_blk, b_all).flatten(-2)
        if divide_first:
            blk = opm.Wout(outer / n_valid)
        else:
            blk = opm.Wout(outer) / n_valid
        del outer, n_valid
        return blk[0]

    N, dh, C_z = int(a.shape[1]), int(a.shape[-1]), int(opm.Wout.out_features)
    # Use the dtype that upstream's unsharded `pair + delta` would produce.
    rt = torch.promote_types(z.dtype, outer_fn(a.narrow(1, layout.r0, 1), b, layout.r0, layout.r0 + 1).dtype)
    if rt != z.dtype:
        z = z.to(rt)
    elt = int(a.element_size())
    bytes_per_row = N * elt * (2 * dh * dh + 2 * C_z)
    align = getattr(opm, "_chunk_size", None)
    RM.opm_rows_budgeted(
        a,
        b,
        layout,
        outer_fn,
        rows,
        C_z=C_z,
        out=z,
        add=True,
        align=align,
        global_rows=True,
        row_dim=1,
        bytes_per_row=bytes_per_row,
        budget_bytes=budget_bytes,
    )
    del a, b, x, mask_f
    return z


def pwa_delta_rows(pwa, m, z, vis, layout, *, q_block: Optional[int] = None):
    """Compute the MSA update of pair-weighted averaging from pair rows.

    Follows `MSAPairWeightedAveraging.forward` (modeling_esmfold2_common.py:2801-2824). Returns a
    [1, N, M, d_msa] view.
    """
    import torch
    from opt_core.mem.rowpair import msa as RM

    if m.dim() != 4 or int(m.shape[0]) != 1:
        raise RowpairRefused(f"pwa_delta_rows: m {tuple(m.shape)} must be [1, N, M, d_msa] (B == 1)")
    B_, L, _M, _d = (int(v) for v in m.shape)
    h, dh = int(pwa.n_heads), int(pwa.head_width)
    r0 = layout.r0

    def prep_fn(z_rows, g0: int, g1: int):
        # Keep the transposes in these callbacks so that each op sees upstream's layout.
        bias = pwa.compute_bias(z_rows.unsqueeze(0))
        bias.masked_fill_(~vis[:, g0 - r0 : g1 - r0].unsqueeze(-1).bool(), -1e5)
        return bias[0].permute(2, 0, 1)

    bias_shard = RM.pwa_bias_rows(prep_fn, z, layout, rows=PWA_BIAS_ROWS)

    def softmax_fn(logits):
        return torch.softmax(logits.permute(1, 2, 0), dim=-2).permute(2, 0, 1)

    def values_fn(m_chunk):
        mc = m_chunk.transpose(0, 1).unsqueeze(0)
        Mc = int(mc.shape[2])
        msa_normed = pwa.norm_single(mc)
        v = pwa.Wv(msa_normed).reshape(B_, L, Mc, h, dh)
        gate = torch.sigmoid(pwa.Wgate(msa_normed)).reshape(B_, L, Mc, h, dh)
        del msa_normed
        return v, gate

    def attend_fn(w, state, g0: int, g1: int):
        v, gate = state
        attn = w.permute(1, 2, 0).unsqueeze(0)
        ob = torch.einsum("bijh,bjmhd,bimhd->bimhd", attn, v, gate[:, g0:g1])
        q = g1 - g0
        return ob[0].reshape(q, int(v.shape[2]), h * dh).transpose(0, 1)

    def out_fn(o_full):
        y = pwa.Wout(o_full.transpose(0, 1).unsqueeze(0))
        return y[0].transpose(0, 1)

    if q_block is None and not os.environ.get(ENV_PWA_QBLOCK, "").strip():
        q_block = layout.R
    m_core = m[0].transpose(0, 1)
    delta = RM.pwa_rows(
        m_core,
        bias_shard,
        layout,
        values_fn=values_fn,
        attend_fn=attend_fn,
        out_fn=out_fn,
        softmax_fn=softmax_fn,
        s_chunk=None,
        q_block=q_block,
    )
    del bias_shard
    return delta.transpose(0, 1).unsqueeze(0)


def msa_transition_replicated(tr, m, layout):
    from opt_core.mem.rowpair import msa as RM
    from opt_core.mem.torch_rowchunk import rowchunk_apply

    def whole(mm, _t0, _t1):
        n_tok = int(mm.shape[1])
        RM.record_schedule(msa_transition_tokens=int(min(n_tok, MSA_TRANSITION_TOKENS)))
        if n_tok <= MSA_TRANSITION_TOKENS:
            return tr(mm)
        return rowchunk_apply(lambda i0, i1: tr(mm[:, i0:i1]), n_tok, MSA_TRANSITION_TOKENS, row_dim=1, lever="rowpair")

    return RM.msa_transition_rows(whole, m, layout, shard_tokens=False, token_dim=1)


def msa_transition_residual_replicated_(tr, m, layout, kernels: Optional[dict] = None):
    """Return m + msa_transition(m), possibly updating m in place."""
    v2 = (kernels or {}).get("m15")
    if v2 is None:
        return m + msa_transition_replicated(tr, m, layout)
    ok = getattr(v2, "_mtr_ok", None)
    n_tok = int(m.shape[1])
    blk = max(1, int(MSA_TRANSITION_TOKENS))
    # The kernel needs contiguous blocks, and token slices are not contiguous when B > 1.
    blocks_contiguous = m.is_contiguous() and (int(m.shape[0]) == 1 or n_tok <= blk)
    if not blocks_contiguous or (callable(ok) and not ok(tr, m)):
        STATS["m15_row_fallthrough"] += 1
        return m + msa_transition_replicated(tr, m, layout)
    from opt_core.mem.rowpair import evidence as EV

    EV.record_schedule(msa_transition_tokens=int(min(n_tok, blk)), msa_m15="token_blocks_inplace")
    for i0 in range(0, n_tok, blk):
        mb = m[:, i0 : min(n_tok, i0 + blk)]
        v2.mtr_fused(tr, mb, out=mb)
        STATS["m15_row_calls"] += 1
    return m


def pair_transition_fused_rows_(p2, module, pair, rows: int):
    from . import rowpair as RPK
    from opt_core.mem.rowpair import pairstack as RPS

    lay = RPK.CTX.layout
    if not RPK._is_shard_of(pair, lay) or not pair.is_contiguous():
        raise RowpairRefused(
            "pair_transition_fused_rows_: expected this rank's contiguous pair shard in a sharded context, got "
            f"shape {tuple(pair.shape)}"
        )
    for b in range(int(pair.shape[0])):
        RPS.transition_update_(
            lambda zb, mb: p2._pair_transition_residual_v2(module, zb.unsqueeze(0))[0],
            pair[b],
            None,
            max(1, int(rows)),
            add=False,
        )
        STATS["t15msa_row_calls"] += 1
    return pair


def resolve_pair_block() -> Callable:
    from . import rowpair as RP

    fn = getattr(RP, PAIR_BLOCK_NAME, None)
    if fn is None:
        raise RowpairRefused(f"rowpair_msa: required function esmfold2_opt.rowpair.{PAIR_BLOCK_NAME} not found")
    return fn


def pair_ops(block, pt_rows: int = 0, kernels: Optional[dict] = None) -> Callable:
    """Return the triangle multiplication and transition updates of `block` as a callable.

    Follows `MSAEncoderBlock.forward` (modeling_esmfold2.py). If pt_rows > 0, the callable raises
    when the PairTransition chunk size differs from pt_rows.
    """
    pt_rows = int(pt_rows or 0)
    p2 = (kernels or {}).get("t15msa")

    def ops(pair, pair_attention_mask=None):
        from . import rowpair as RPK

        if pt_rows > 0:
            held = getattr(block.pair_transition, "_chunk_size", None)
            if held != pt_rows:
                raise RowpairRefused(
                    "msa_pair_ops: pair_transition._chunk_size must not change after install_msa_rows (expected "
                    f"{pt_rows}, got {held!r})"
                )
        if not (RPK.CTX.active and RPK.CTX.layout is not None):
            pair = pair + block.tri_mul_out(pair, mask=pair_attention_mask)
            pair = pair + block.tri_mul_in(pair, mask=pair_attention_mask)
            return (
                p2._pair_transition_residual_v2(block.pair_transition, pair)
                if p2 is not None
                else pair + block.pair_transition(pair)
            )
        RPK.trimul_residual_rows_(block.tri_mul_out, pair, pair_attention_mask)
        RPK.trimul_residual_rows_(block.tri_mul_in, pair, pair_attention_mask)
        if p2 is not None:
            pair_transition_fused_rows_(p2, block.pair_transition, pair, pt_rows or MSA_PAIR_TRANSITION_ROWS_DEFAULT)
        else:
            RPK.transition_residual_rows_(block.pair_transition, pair, pt_rows or MSA_PAIR_TRANSITION_ROWS_DEFAULT)
        return pair

    ops.__name__ = "msa_pair_ops"
    ops.__qualname__ = "pair_ops.<msa_pair_ops>"
    return ops


def _dispatch_checked(pair_block: Callable) -> Callable:
    """Wrap pair_block to require a patched TriangleMultiplicativeBlock.forward."""

    def checked(ops, z_rows, mask_rows, layout):
        from . import rowpair as RP

        names = RP.PATCHES.names()
        if not any(n == TRIMUL_DISPATCH or n.endswith("." + TRIMUL_DISPATCH) for n in names):
            raise RowpairRefused(
                f"rowpair_msa: {TRIMUL_DISPATCH} is not among the {len(names)} installed patches. Call "
                "esmfold2_opt.rowpair.install before predicting with an MSA."
            )
        return pair_block(ops, z_rows, mask_rows, layout)

    checked.__name__ = getattr(pair_block, "__name__", PAIR_BLOCK_NAME)
    return checked


def msa_encoder_rows(
    enc,
    x_pair_loc,
    *,
    x_inputs,
    msa_oh,
    has_deletion,
    deletion_value,
    msa_attention_mask,
    layout,
    pair_block: Callable,
    census: Optional[MutableMapping] = None,
    opm_rows: Optional[int] = None,
    opm_budget_bytes: Optional[int] = None,
    q_block: Optional[int] = None,
    guard: Optional[bool] = None,
    probe: Optional[Callable] = None,
):
    """Run `MSAEncoder.forward` (modeling_esmfold2.py:1187-1201) on this rank's pair rows.

    x_pair_loc has shape [1, R, N, 256]. Follows `MSAEncoder.forward` / `MSAEncoderBlock.forward`
    statement for statement.
    """
    import torch
    from opt_core.mem.rowpair import dist as RD

    enc = getattr(enc, "msa_encoder", enc)
    lay = RD.require_sharded(layout, "msa_encoder_rows")
    if x_pair_loc.dim() != 4 or int(x_pair_loc.shape[0]) != 1:
        raise RowpairRefused(
            f"msa_encoder_rows: x_pair must be [1, R, N, C] (batch size 1), got {tuple(x_pair_loc.shape)}"
        )
    R, N = int(x_pair_loc.shape[1]), int(x_pair_loc.shape[2])
    if N != lay.N or R != lay.R:
        whole = " (with n_gpu > 1, pass this rank's z_inject rows, not the full pair representation)" if R == N else ""
        raise RowpairRefused(
            f"msa_encoder_rows: x_pair shape {tuple(x_pair_loc.shape)} does not match layout R={lay.R} "
            f"N={lay.N} rank={lay.rank}{whole}"
        )
    if int(msa_oh.shape[1]) != N or int(msa_attention_mask.shape[1]) != N:
        raise RowpairRefused(
            f"msa_encoder_rows: msa_oh and msa_attention_mask must be [1, N, M, ...] with N={N}, got "
            f"{tuple(msa_oh.shape)} and {tuple(msa_attention_mask.shape)}"
        )
    proof = guard_msa_features(
        {
            "msa_oh": msa_oh,
            "msa_attention_mask": msa_attention_mask,
            "has_deletion": has_deletion,
            "deletion_value": deletion_value,
        },
        enabled=guard,
    )
    # Embed the MSA on every rank, following MSAEncoder.forward verbatim.
    m_feat = torch.cat([msa_oh, has_deletion.unsqueeze(-1), deletion_value.unsqueeze(-1)], dim=-1)
    m = enc.embed(m_feat) + enc.project_inputs(x_inputs).unsqueeze(2)
    del m_feat
    tok_mask = msa_attention_mask[:, :, 0].bool()
    vis = pair_mask_rows(tok_mask, lay.r0, lay.r1)
    if probe is not None:
        probe(-1, "m0", m)
    # Clone because the blocks work in place and the caller reuses x_pair_loc.
    pair_loc = x_pair_loc.clone(memory_format=torch.contiguous_format)
    n_blocks = 0
    pt_rows = int(vars(enc).get("_ef2_rowpair_msa_pt_rows", 0) or 0)
    kernels = kit_msa_kernels()
    for k, block in enumerate(enc.blocks):
        z = opm_add_rows_(
            block.outer_product_mean,
            m,
            msa_attention_mask,
            pair_loc[0],
            lay,
            rows=opm_rows,
            budget_bytes=opm_budget_bytes,
        )
        if z.data_ptr() != pair_loc.data_ptr():  # opm_add_rows_ returns a copy when it widens the dtype.
            pair_loc = z.unsqueeze(0)
        del z
        if probe is not None:
            probe(k, "opm", pair_loc)
        if not block.is_final_block:
            delta = pwa_delta_rows(block.msa_pair_weighted_averaging, m, pair_loc[0], vis, lay, q_block=q_block)
            m = m + delta
            del delta
            if probe is not None:
                probe(k, "pwa", m)
            m = msa_transition_residual_replicated_(block.msa_transition, m, lay, kernels)
            if probe is not None:
                probe(k, "mtr", m)
        pair_out = pair_block(pair_ops(block, pt_rows, kernels), pair_loc, vis, lay)
        if pair_out.dim() != 4 or tuple(pair_out.shape) != tuple(pair_loc.shape):
            raise RowpairRefused(
                f"msa_encoder_rows: the pair block returned shape {tuple(pair_out.shape)}, "
                f"expected {tuple(pair_loc.shape)}"
            )
        pair_loc = pair_out
        del pair_out
        if probe is not None:
            probe(k, "blk", pair_loc)
        n_blocks += 1
    del m
    _record(
        census,
        **census_facts(
            msa_blocks=n_blocks,
            msa_features="guarded" if proof else "unguarded",
            msa_depth=int(msa_oh.shape[2]),
            msa_pair_transition=pair_transition_word(pt_rows, n_blocks),
            **kit_kernel_words(kernels),
            **{k_: int(v_) for k_, v_ in STATS.items()},
        ),
    )
    return pair_loc


def _resolve_layout(spec, N: int):
    lay = spec() if callable(spec) else spec
    if lay is None:
        from . import rowpair as RP

        lay = getattr(getattr(RP, "CTX", None), "layout", None)
    if lay is None:
        raise RowpairRefused(
            "rowpair_msa: Layout not found (esmfold2_opt.rowpair.CTX.layout is not set and none was "
            "passed to install_msa_rows)"
        )
    if int(lay.N) != int(N):
        raise RowpairRefused(f"rowpair_msa: the Layout has N={lay.N}, but the pair rows have N={N}")
    return lay


def install_msa_rows(
    model, layout=None, census: Optional[MutableMapping] = None, *, pair_block: Optional[Callable] = None
) -> dict:
    """Rebind `model.msa_encoder.forward` to run on this rank's pair rows."""
    enc = getattr(model, "msa_encoder", None)
    if enc is None:
        raise RowpairRefused("install_msa_rows: the model has no msa_encoder (requires the full_msa variant)")
    if getattr(model, "training", False):
        raise RowpairRefused("install_msa_rows: the model is in train() mode, but n_gpu > 1 only supports inference")
    if getattr(enc, "_ef2_rowpair_msa", False):
        raise RowpairRefused("install_msa_rows: already installed on this msa_encoder")
    from . import rowpair as RP

    pb = pair_block if pair_block is not None else _dispatch_checked(resolve_pair_block())
    pt_rows = pair_transition_rows()
    if pt_rows > 0:
        for k, b in enumerate(enc.blocks):
            pt = getattr(b, "pair_transition", None)
            if pt is None or not callable(getattr(pt, "set_chunk_size", None)) or not hasattr(pt, "_chunk_size"):
                raise RowpairRefused(
                    f"install_msa_rows: cannot set the chunk size to {pt_rows} because msa_encoder.blocks[{k}] has no "
                    f"pair_transition that supports chunking. Set {ENV_PAIR_TRANSITION_ROWS}=0 to keep the model's "
                    "chunk_size."
                )
    graphs_off = bool(getattr(enc, "_ef2opt_graphed", False) and "forward" in vars(enc))
    m1 = sum(1 for b in enc.blocks if getattr(b, "_ef2opt_fused", False))

    def forward(self, x_pair, x_inputs, msa_oh, has_deletion, deletion_value, msa_attention_mask):
        if getattr(RP.CTX, "below_floor", False):
            return RP.PATCHES.original(self, "forward")(
                x_pair=x_pair,
                x_inputs=x_inputs,
                msa_oh=msa_oh,
                has_deletion=has_deletion,
                deletion_value=deletion_value,
                msa_attention_mask=msa_attention_mask,
            )
        lay = _resolve_layout(layout, int(x_pair.shape[-2]))
        return msa_encoder_rows(
            self,
            x_pair,
            x_inputs=x_inputs,
            msa_oh=msa_oh,
            has_deletion=has_deletion,
            deletion_value=deletion_value,
            msa_attention_mask=msa_attention_mask,
            layout=lay,
            pair_block=pb,
            census=census,
        )

    bound = types.MethodType(forward, enc)
    bound.__func__.__wrapped_forward__ = getattr(enc, "_ef2opt_eager_forward", None) or enc.forward
    pt_set = 0
    # Set the chunk sizes before binding forward, so a failed set_chunk_size leaves the encoder unpatched.
    if pt_rows > 0:
        prev = []
        try:
            for b in enc.blocks:
                prev.append(b.pair_transition._chunk_size)
                b.pair_transition.set_chunk_size(int(pt_rows))
                pt_set += 1
        except Exception:
            for b, chunk in zip(enc.blocks, prev):
                b.pair_transition.set_chunk_size(chunk)
            raise
        enc.__dict__["_ef2_rowpair_msa_pt_prev"] = prev
    RP._patch(enc, "forward", bound, "model.msa_encoder")
    enc.__dict__["_ef2_rowpair_msa"] = True
    enc.__dict__["_ef2_rowpair_msa_pt_rows"] = int(pt_rows)
    facts = census_facts(
        msa_blocks=len(enc.blocks),
        msa_graphs_off=int(graphs_off),
        msa_pair_block=getattr(pb, "__name__", PAIR_BLOCK_NAME),
        msa_m1_blocks=m1,
        msa_guard=1,
        msa_replicated=",".join(REPLICATED),
        msa_pair_transition=pair_transition_word(pt_rows, pt_set),
    )
    _record(census, **facts)
    return facts


def uninstall_msa_rows(model) -> bool:
    """Restore the PairTransition chunk sizes and clear the installed flag.

    This does not restore forward. `esmfold2_opt.rowpair.uninstall` restores it with the other patches.
    """
    enc = getattr(model, "msa_encoder", None)
    if enc is None:
        return False
    prev = enc.__dict__.pop("_ef2_rowpair_msa_pt_prev", None)
    if prev is not None:
        for b, chunk in zip(enc.blocks, prev):
            b.pair_transition.set_chunk_size(chunk)
    enc.__dict__.pop("_ef2_rowpair_msa_pt_rows", None)
    return bool(enc.__dict__.pop("_ef2_rowpair_msa", False))
