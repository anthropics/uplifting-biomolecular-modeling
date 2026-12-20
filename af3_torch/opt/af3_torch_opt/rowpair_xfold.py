# Parts are from xfold's alphafold3.py and several files in xfold/nn/.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): splits the pair representation by
# rows across several GPUs.
"""Row-sharded pair representation for `big` mode with `--n_gpu` > 1 and one process per GPU.

Each rank holds rows [r0, r1) of each pair tensor z [N, N, C] and evaluates xfold's own layers on
them. The pLDDT and experimentally-resolved heads repeat xfold's code. Except in fused kernels, the
per-element arithmetic is xfold's. Results may differ from a single-GPU run.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from typing import Callable, Optional

import torch
import torch.nn.functional as F

try:
    from opt_core.mem.rowpair import census as _census
except ImportError:  # noqa: E722
    _census = None

# Default row shard alignment. Keep it a multiple of 4 so triangle attention and multiplication tiles stay aligned.
ALIGN = 32
ENV_ALIGN = "ROWPAIR_CHUNK_ALIGN"
QBLOCK = 256  # Row chunk size in the pair stack, a multiple of 4.
TRIMUL_EPS = 1e-5  # LayerNorm eps of xfold's TriangleMultiplication, for the fused kernels.


def _fresh_state() -> dict:
    return {
        "P": 1,
        "rank": 0,
        "installed": False,
        "layout": None,
        "K": None,
        "align": ALIGN,
        "seq_mask": None,
        "mask_shard": None,
        "bias_memo": {},
        "diff_ctx": None,
        "stats": {
            "items": 0,
            "pair_blocks": 0,
            "presharded_calls": 0,
            "trunk_rows": 0,
            "template_rows": 0,
            "msa_blocks_rows": 0,
            "conf_rows": 0,
            "distogram_rows": 0,
            "zcond_rows": 0,
            "dit_blocks": 0,
            "band_rows": 0,
            "gathers_in_trunk": 0,
            "host_matrices": 0,
            "boundary_sync": None,
            "boundaries": [],
            "levers": {},
        },
    }


class _PerRankState(threading.local):
    """Per-rank adapter state, thread-local so that ranks can also run as threads."""

    def __init__(self):
        self.d = _fresh_state()

    def __getitem__(self, k):
        return self.d[k]

    def __setitem__(self, k, v):
        self.d[k] = v

    def __contains__(self, k):
        return k in self.d

    def get(self, k, default=None):
        return self.d.get(k, default)

    def setdefault(self, k, v):
        return self.d.setdefault(k, v)

    def update(self, *a, **kw):
        self.d.update(*a, **kw)


STATE = _PerRankState()


class XfoldTPRefused(RuntimeError):
    """Raised when a multi-GPU run hits an unsupported case or fails a check."""


def _log(msg):
    print("[rowpair_xfold r%d] %s" % (STATE["rank"], msg), flush=True)


def _mark(stage: str, **kw):
    if _census is not None:
        _census.mark(stage, **kw) if kw else _census.mark(stage)


def _core():
    """Import the opt_core rowpair modules lazily, once opt_core is on sys.path."""
    from opt_core.mem.rowpair import (
        dist as D,
        shard as SH,
        trunk as TR,
        pairstack as PS,
        trimul as TM,
        triatt as TA,
        transition as TN,
        msa as MS,
        template as TP,
        heads as HD,
        confidence as CF,
        diffusion as DF,
        bcast as BC,
        evidence as EV,
        RowpairRefused,
    )

    return dict(
        D=D,
        SH=SH,
        TR=TR,
        PS=PS,
        TM=TM,
        TA=TA,
        TN=TN,
        MS=MS,
        TP=TP,
        HD=HD,
        CF=CF,
        DF=DF,
        BC=BC,
        EV=EV,
        Refused=RowpairRefused,
    )


def install(model, P: int, rank: int, align: Optional[int] = None):
    """Set up row sharding for this rank."""
    import xfold.of3 as OF3

    C = _core()
    if int(P) < 2:
        raise C["Refused"](f"rowpair_xfold.install: at least 2 GPUs are required, got n_gpu={P}")
    if not getattr(OF3, "OF3", False):
        raise C["Refused"](
            "rowpair_xfold: multi-GPU runs only support the OpenFold3 weight layout, but xfold.of3.OF3 is False"
        )
    if getattr(model, "training", False):
        raise C["Refused"]("rowpair_xfold: n_gpu>1 requires model.eval(), because dropout would differ between GPUs")
    a = int(align) if align else ALIGN
    os.environ[ENV_ALIGN] = str(a)  # opt_core reads this as its default row alignment.
    _placement_defaults()
    try:
        from opt_core.mem.rowpair import dist as _D

        if hasattr(_D, "apply_rank_threads"):
            STATE["stats"]["rank_threads"] = str(_D.apply_rank_threads())
    except Exception as e:  # noqa: BLE001
        STATE["stats"]["rank_threads"] = f"skipped:{type(e).__name__}"
    STATE.update(P=int(P), rank=int(rank), align=a, K=getattr(model, "_af3t_kernels", None), installed=True, C=C)
    _log(
        "installed P=%d rank=%d align=%d (custom kernels %s)"
        % (int(P), int(rank), a, "present" if STATE["K"] else "absent")
    )
    return STATE


XP_PLACEMENT_DEFAULTS = (  # Default opt_core row sharding settings, used unless the environment sets them.
    ("ROWPAIR_CONF_PARK_ZTRUNK", "1"),
    ("ROWPAIR_TRANSPOSE_INPLACE", "1"),
    ("ROWPAIR_PARK_ZINIT", "recompute"),
    ("ROWPAIR_TRIATT_ROWBLOCK", None),
    ("ROWPAIR_RANK_THREADS", "auto"),
    ("ROWPAIR_HOST_SLAB", "lease"),
)


_KIT_EXPORTED = {}


def _placement_defaults() -> dict:
    out = {}
    for k, v in XP_PLACEMENT_DEFAULTS:
        v = str(QBLOCK) if v is None else v
        cur = os.environ.get(k)
        if cur is None or cur == "" or _KIT_EXPORTED.get(k) == cur:
            os.environ[k] = v
            _KIT_EXPORTED[k] = v
            out[k] = f"{v}:kit"
        else:
            out[k] = f"{cur}:env"
    STATE["stats"]["placement"] = dict(out)
    return out


def _ztrunk_new(C, z_shard, passes: int):
    """Create the plan that may offload the trunk pair shard to host memory."""
    _ztrunk_close(need_device=False)
    plan = C["HD"].ZTrunkPlan(z_shard, passes=max(1, int(passes)), name="z_trunk", log=_log)
    STATE["ztrunk"] = plan
    STATE["ztrunk_pass"] = 0
    return plan


def _ztrunk_source(z_shard):
    plan = STATE.get("ztrunk")
    if plan is None or plan.closed or plan.z is not z_shard:
        return z_shard
    return plan.source()


def _ztrunk_close(need_device: bool) -> Optional[str]:
    """Close the offloading plan, restoring the trunk shard to the GPU if `need_device`."""
    plan = STATE.get("ztrunk")
    if plan is None or plan.closed:
        return None
    i = int(STATE.get("ztrunk_pass") or 0)
    word = None
    while i < plan.passes:
        plan.begin(i, last_use=False, out_dtype=plan.z.dtype)  # Mark the remaining confidence passes as done.
        plan.end(i, device_needed_next=bool(need_device) and i == plan.passes - 1)
        word = plan.words[i]
        i += 1
    STATE["ztrunk_pass"] = plan.passes
    return word


def begin_item(N: int):
    """Compute the aligned row layout for `N` tokens."""
    if os.environ.get("XFOLD_TP_LEAKCHECK"):
        _leakreport("begin_item")
    C = STATE["C"] if "C" in STATE else _core()
    lay = C["D"].layout_here(int(N), B=STATE["align"], checked=True, align=STATE["align"])
    if lay.P != STATE["P"]:
        raise C["Refused"](
            f"rowpair_xfold.begin_item: the process group has {lay.P} ranks, but install() was called with {STATE['P']}"
        )
    STATE["layout"] = lay
    STATE["stats"]["items"] += 1
    STATE["stats_at_entry"] = {k: STATE["stats"].get(k, 0) for k in SEAMS_REQUIRED}
    _log("item N=%d %r" % (int(N), lay))
    return lay


SEAMS_REQUIRED = (
    "pair_blocks", "trunk_rows", "template_rows", "msa_blocks_rows", "distogram_rows", "conf_rows", "zcond_rows",
    "dit_blocks", "band_rows", "host_matrices",
)


def end_item(gate: bool = True):
    """Free the item's trunk shard. If `gate`, raise when a required stage never ran."""
    entry = STATE.get("stats_at_entry") or {}
    idle = [k for k in SEAMS_REQUIRED if STATE["stats"].get(k, 0) <= entry.get(k, 0)]
    STATE["layout"] = None
    _ztrunk_close(need_device=False)
    plan = STATE.get("ztrunk")
    if plan is not None and torch.is_tensor(getattr(plan, "z", None)) and plan.z.is_cuda:
        from opt_core.mem.rowpair.shard import release_storage_

        try:
            nb = int(plan.z.untyped_storage().nbytes())
            release_storage_(plan.z)
            STATE["stats"]["ztrunk_released_gb"] = round(
                float(STATE["stats"].get("ztrunk_released_gb") or 0.0) + nb / 1e9, 3
            )
        except Exception:  # noqa: BLE001
            pass
    STATE["ztrunk"] = None
    if gate and idle:
        raise XfoldTPRefused(
            f"some multi-GPU steps did not run for this input: {idle} (call counts: "
            f"{dict((k, STATE['stats'].get(k, 0)) for k in SEAMS_REQUIRED)})"
        )


def layout():
    return STATE["layout"]


def _qblock() -> int:
    return QBLOCK


def _act_dtype(like):
    """Return the dtype an nn.Linear produces here under the current autocast."""
    dev = like.device.type
    try:
        if torch.is_autocast_enabled(dev):
            return torch.get_autocast_dtype(dev)
    except TypeError:  # Fallback for torch before 2.4, where these calls take no device argument.
        if dev == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if dev == "cpu" and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
    return like.dtype


def _lever(name: str, state: str):
    STATE["stats"]["levers"][name] = state


def _kernel_on(name: str) -> bool:
    K = STATE["K"]
    return K is not None and name in getattr(K, "_ON", ()) and name not in getattr(K, "_DEAD", {})


def trimul_fns(mod, outgoing: bool):
    """Build TriMulFns from an xfold TriangleMultiplication with interleaved a and b channels."""
    C = STATE["C"] if "C" in STATE else _core()
    Cz = int(mod.c_pair)
    sel_a = 0 if outgoing else 1

    def proj(z_blk, m_blk, is_a):
        x = mod.left_norm_input(z_blk)
        p = mod.projection(x)
        p.mul_(m_blk)  # In place, to keep the activation dtype as upstream does.
        p.mul_(torch.sigmoid(mod.gate(x)))
        p = p.unflatten(-1, (Cz, 2))[..., sel_a if is_a else 1 - sel_a]
        # The b projection is sent to other ranks, which expect the pair's dtype.
        return p if p.dtype == z_blk.dtype else p.to(dtype=z_blk.dtype)

    def out(x):
        return mod.output_projection(mod.center_norm(x))

    def gate(z_blk):
        return torch.sigmoid(mod.gating_linear(mod.left_norm_input(z_blk)))

    stock = C["TM"].TriMulFns(proj, out, gate, Cz)
    if not _kernel_on("trimul"):
        return stock
    RF = trimul_fused_module()
    if RF is None:
        _lever("trimul_rows", "fallback:core_without_trimul_fused")
        return stock
    _lever("trimul_rows", "fpf_v4")
    return RF.fused_trimul_fns(trimul_weights(mod, outgoing), stock, eps=TRIMUL_EPS)


def trimul_fused_module():
    try:
        from opt_core.mem.rowpair import trimul_fused as RF
    except ImportError:
        return None
    return RF if hasattr(RF, "fused_trimul_fns") else None


def trimul_weights(mod, outgoing: bool) -> dict:
    """Return xfold TriMul weights de-interleaved and keyed for the fused kernels."""
    Pw, Gw = mod.projection.weight.detach(), mod.gate.weight.detach()
    a_p, b_p, a_g, b_g = Pw[0::2].contiguous(), Pw[1::2].contiguous(), Gw[0::2].contiguous(), Gw[1::2].contiguous()
    if not outgoing:
        a_p, b_p, a_g, b_g = b_p, a_p, b_g, a_g
    return dict(
        ln_in_w=mod.left_norm_input.weight.detach(),
        ln_in_b=mod.left_norm_input.bias.detach(),
        w_ag=a_g,
        w_ap=a_p,
        w_bg=b_g,
        w_bp=b_p,
        ln_out_w=mod.center_norm.weight.detach(),
        ln_out_b=mod.center_norm.bias.detach(),
        w_o=mod.output_projection.weight.detach(),
        w_og=mod.gating_linear.weight.detach(),
    )


def trimul_rows_record() -> Optional[dict]:
    if STATE["stats"]["levers"].get("trimul_rows") != "fpf_v4":
        return None
    RF = trimul_fused_module()
    return RF.describe() if RF is not None else None


def emit_trimul_rows_line(tag: str):
    if STATE["stats"]["levers"].get("trimul_rows") != "fpf_v4":
        return None
    RF = trimul_fused_module()
    return RF.emit_line(tag) if RF is not None else None


def _bias_hnn(tb_full, dtype):
    """Return the bias as [1, 1, H, N, N] in `dtype`, caching the most recent result.

    The cache holds the source tensor and matches by identity, since freed storage addresses get reused.
    """
    memo = STATE["bias_memo"]
    if memo.get("src") is tb_full and memo.get("dtype") == dtype:
        return memo["v"]
    memo.clear()
    v = tb_full.permute(2, 0, 1).to(dtype=dtype).contiguous()[None, None]
    memo.update(src=tb_full, dtype=dtype, v=v)
    return v


def triatt_fns(mod, mask_rows_of: Callable[[int, int], object]):
    """Return TriAttFns for an xfold `GridSelfAttention` on local pair rows."""
    C = STATE["C"] if "C" in STATE else _core()
    K = STATE["K"]
    H, Cz = int(mod.num_head), int(mod.c_pair)
    Dh = Cz // H

    def plain(x, mask_rows, tb_full):
        if x.shape[-2] > 2048:  # Eager attention doesn't fit in memory at this size, so use xfold's Triton kernel.
            from unittest.mock import patch

            with patch("xfold.fastnn.config.dot_product_attention_implementation", "triton"):
                return mod._attention(x, mask_rows, tb_full.permute(2, 0, 1))
        return mod._attention(x, mask_rows, tb_full.permute(2, 0, 1))

    def flash(x, mask_rows, tb_full):
        import lnl_fused as RFU, flash_triattn as FT

        W = K._triattn_weights(mod)
        xx = x if x.is_contiguous() else x.contiguous()
        qkvg = F.linear(xx, W["Wcat"])  # [rows, N, 4C]: q, k, v and gate from one GEMM.

        def heads(t):
            return t.unflatten(-1, (H, Dh)).permute(0, 2, 1, 3)[None]

        q5, k5, v5 = heads(qkvg[..., 0:Cz]), heads(qkvg[..., Cz : 2 * Cz]), heads(qkvg[..., 2 * Cz : 3 * Cz])
        bias5 = _bias_hnn(tb_full, torch.bfloat16)
        mb = mask_rows if mask_rows.dtype == torch.bool else (mask_rows != 0)
        mask5 = mb[None, :, None, None, :]
        ok, why = FT.flash_supported(q5, k5, v5, bias5, mask5)
        if not ok:
            K._fallback("triattn", "flash:" + why)
            return plain(x, mask_rows, tb_full)
        o = FT.flash_triangle_attention(q5, k5, v5, bias=bias5, mask=mask5, scale=Dh**-0.5)
        y = RFU.gate_transpose(o, qkvg[None], 3 * Cz, transpose=False)[0]
        K._count("triattn", "served:%s_rowpair" % ("end" if mod.transpose else "start"))
        return F.linear(y, mod.output_projection.weight)

    def attend(x, mask_rows, tb_full, blk):
        if mask_rows is None:
            mask_rows = mask_rows_of(*blk)
        if _kernel_on("triattn"):
            try:
                return flash(x, mask_rows, tb_full)
            except Exception as e:  # noqa: BLE001 - This step involves no other GPU, so each can fall back by itself.
                if K.is_oom(e):
                    raise
                K._kernel_error("triattn", e)
        return plain(x, mask_rows, tb_full)

    return C["TA"].TriAttFns(mod.act_norm, mod.pair_bias_projection, attend)


def transition_fn(mod):
    return lambda x, _m: mod(x)


def _attn_bias_rows(blk, z_rows):
    """Project pair rows to the [H, rows, N] attention bias."""
    return blk.single_pair_logits_projection(blk.single_pair_logits_norm(z_rows)).permute(2, 0, 1)


def _attention_core(sa, xq, k, v, bias_q, mask):
    """Compute gated attention from the query rows `xq` to all tokens."""
    H = sa.num_head
    q = sa.q_projection(xq).unflatten(-1, (H, -1)).movedim(-2, 0).unsqueeze(0)
    if _kernel_on("apb"):
        am = bias_q.to(q.dtype).unsqueeze(0) + (1e9 * (mask.to(q.dtype) - 1.0))[None, None, None, :]
        wa = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=am, scale=q.shape[-1] ** -0.5)
    else:
        from xfold import fastnn

        wa = fastnn.dot_product_attention(q, k, v, mask=mask, bias=bias_q)
    wa = wa.squeeze(0).movedim(0, -2).flatten(-2)
    return wa * torch.sigmoid(sa.gating_query(xq))


def _kv_heads(sa, x):
    H = sa.num_head
    k = sa.k_projection(x).unflatten(-1, (H, -1)).movedim(-2, 0).unsqueeze(0)
    v = sa.v_projection(x).unflatten(-1, (H, -1)).movedim(-2, 0).unsqueeze(0)
    return k, v


def self_attention_rows(sa, x_q, x_all, bias_q, mask):
    """Compute xfold `SelfAttention.forward` for query rows `x_q` against all tokens `x_all`."""
    xq = sa.adaptive_layernorm(x_q, None)
    k, v = _kv_heads(sa, sa.adaptive_layernorm(x_all, None))
    return sa.adaptive_zero_init(_attention_core(sa, xq, k, v, bias_q, mask), None)


def apb_fn(blk):
    C = STATE["C"] if "C" in STATE else _core()

    def attn(q_rows, s_full, z_shard):
        lay = STATE["layout"]
        bias_q = _attn_bias_rows(blk, z_shard)
        return self_attention_rows(blk.single_attention_, q_rows, s_full, bias_q, STATE["seq_mask"])

    def apb(s, z_shard, lay):
        upd = C["TN"].apb_local_queries(attn, s, z_shard, lay, gather=True)
        return s + upd

    return apb


def pair_block_fns(blk, layout, *, with_single: bool, stats_key: str):
    """Bind one xfold block's pair modules as opt_core PairBlockFns."""
    C = STATE["C"] if "C" in STATE else _core()
    lay = layout

    def mask_rows(i0, i1):
        pm = STATE.get("mask_shard")
        return None if pm is None else pm[i0:i1]

    trimul_kw = {"inplace_chunk": _qblock()}
    fns = C["PS"].bind(
        trimul_out=trimul_fns(blk.triangle_multiplication_outgoing, True),
        trimul_in=trimul_fns(blk.triangle_multiplication_incoming, False),
        triatt_start=triatt_fns(blk.pair_attention1, mask_rows),
        triatt_end=triatt_fns(blk.pair_attention2, mask_rows),
        transition=transition_fn(blk.pair_transition),
        chunk=_qblock(),
        apb=apb_fn(blk) if with_single else None,
        single_transition=(lambda s: s + blk.single_transition(s)) if with_single else None,
        stats=STATE.setdefault("contract_stats", {}),
        trimul_kw=trimul_kw,
    )
    STATE["stats"]["presharded_calls"] += 1
    return fns


def run_pair_stack_sharded(
    blocks, z_shard, mask_shard, layout, *, s=None, seq_mask=None, with_single=False, key="pairformer"
):
    """Run xfold pair blocks in place on the row shard `z_shard` [R, N, C]."""
    C = STATE["C"] if "C" in STATE else _core()
    STATE["seq_mask"] = seq_mask
    STATE["mask_shard"] = mask_shard
    fns = [pair_block_fns(b, layout, with_single=with_single, stats_key=key) for b in blocks]
    z_shard, s = C["PS"].pair_stack_(fns, z_shard, mask_shard, layout, s=s, transition_mask=False)
    STATE["stats"]["pair_blocks"] += len(blocks)
    return z_shard, s


def _bond_pairs(evo, batch):
    """Return the (i, j) index pairs that Evoformer._embed_bonds scatters into its contact matrix.

    Repeats upstream's gather-index statements.
    """
    import xfold.of3 as OF3

    t2plb = batch.polymer_ligand_bond_info.tokens_to_polymer_ligand_bonds
    gi_pl = t2plb.gather_idxs
    gm_pl = t2plb.gather_mask.prod(dim=1).to(dtype=gi_pl.dtype)[:, None]
    gi_pl = gi_pl * gm_pl
    t2llb = batch.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds
    gi_ll = t2llb.gather_idxs
    gm_ll = t2llb.gather_mask.prod(dim=1).to(dtype=gi_ll.dtype)[:, None]
    gi_ll = gi_ll * gm_ll
    gather_idxs = torch.concatenate([gi_pl, gi_ll])
    ii, jj = gather_idxs[:, 0].long(), gather_idxs[:, 1].long()
    if getattr(OF3, "OF3", False):
        ii, jj = torch.concatenate([ii, jj]), torch.concatenate([jj, ii])
    return ii, jj


def _contact_rows(ii, jj, g0: int, g1: int, N: int, dtype, device):
    """Return rows [g0, g1) of the bond contact matrix."""
    cm = torch.zeros((g1 - g0, N), dtype=dtype, device=device)
    sel = (ii >= g0) & (ii < g1)
    if bool(sel.any()):
        cm[ii[sel] - g0, jj[sel]] = 1.0
    if g0 == 0:
        cm[0, 0] = 0.0
    return cm


def _template_precursors(ste, templates_t, dtype):
    """Compute the per-token part of SingleTemplateEmbedding.construct_input for one template.

    Repeats upstream's code.
    """
    from xfold import scoring, geometry, protein_data_processing
    from xfold.constants import residue_names
    from xfold.nn.template import make_backbone_rigid

    aatype = templates_t.aatype
    dense_atom_mask = templates_t.atom_mask
    dense_atom_positions = templates_t.atom_positions
    dense_atom_positions *= dense_atom_mask[..., None]
    pb_pos, pb_mask = scoring.pseudo_beta_fn(templates_t.aatype, dense_atom_positions, dense_atom_mask)
    from xfold.nn import template as T

    # Empty templates use the gap residue type, as in OpenFold3, but only in the one-hot features.
    aat_idx = T.template_restype_for_one_hot(aatype, dense_atom_mask)
    aat = torch.nn.functional.one_hot(
        aat_idx.to(dtype=torch.int64), residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
    ).to(dtype=dtype)
    tgi = torch.take_along_dim(
        protein_data_processing.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX.to(device=aatype.device),
        aatype.to(dtype=torch.int64)[..., None, None],
        dim=0,
    )
    rigid, backbone_mask = make_backbone_rigid(
        geometry.Vec3Array.from_array(dense_atom_positions), dense_atom_mask, tgi.to(dtype=torch.int32)
    )
    return dict(
        pb_pos=pb_pos, pb_mask=pb_mask, aat=aat, rigid=rigid, backbone_mask=backbone_mask, points=rigid.translation
    )


def _construct_input_rows(ste, z_rows, pre, asym_id, g0: int, g1: int, dtype):
    """Compute rows [g0, g1) of SingleTemplateEmbedding.construct_input."""
    from xfold import geometry

    TRm = (STATE["C"] if "C" in STATE else _core())["TR"]
    multichain_rows = TRm.same_rows(asym_id, g0, g1).to(dtype=dtype)
    pb_mask = pre["pb_mask"]
    pseudo_beta_mask_2d = pb_mask[g0:g1, None] * pb_mask[None, :]
    pseudo_beta_mask_2d *= multichain_rows
    dgram = _dgram_rows(pre["pb_pos"], g0, g1, ste.dgram_features_config)
    dgram *= pseudo_beta_mask_2d[..., None]
    dgram = dgram.to(dtype=dtype)
    pseudo_beta_mask_2d = pseudo_beta_mask_2d.to(dtype=dtype)
    to_concat = [(dgram, 1), (pseudo_beta_mask_2d, 0)]
    aat = pre["aat"]
    to_concat.append((aat[None, :, :], 1))
    to_concat.append((aat[g0:g1, None, :], 1))
    rg = pre["rigid"]
    R_ = rg.rotation
    rot_rows = geometry.Rot3Array(
        R_.xx[g0:g1, None], R_.xy[g0:g1, None], R_.xz[g0:g1, None],
        R_.yx[g0:g1, None], R_.yy[g0:g1, None], R_.yz[g0:g1, None],
        R_.zx[g0:g1, None], R_.zy[g0:g1, None], R_.zz[g0:g1, None],
    )
    T_ = rg.translation
    trans_rows = geometry.Vec3Array(T_.x[g0:g1, None], T_.y[g0:g1, None], T_.z[g0:g1, None])
    rigid_rows = geometry.Rigid3Array(rot_rows, trans_rows)
    rigid_vec = rigid_rows.inverse().apply_to_point(pre["points"])
    unit_vector = rigid_vec.normalized()
    unit_vector = [unit_vector.x, unit_vector.y, unit_vector.z]
    unit_vector = [x.to(dtype=dtype) for x in unit_vector]
    backbone_mask = pre["backbone_mask"].to(dtype=dtype)
    backbone_mask_2d = backbone_mask[g0:g1, None] * backbone_mask[None, :]
    backbone_mask_2d *= multichain_rows
    unit_vector = [x * backbone_mask_2d for x in unit_vector]
    to_concat.extend([(x, 0) for x in unit_vector])
    to_concat.append((backbone_mask_2d, 0))
    query_embedding = ste.query_embedding_norm(z_rows)
    to_concat.append((query_embedding, 1))
    act = 0
    for i, (x, n_input_dims) in enumerate(to_concat):
        if n_input_dims == 0:
            x = x[..., None]
        act += ste.__getattr__(f'template_pair_embedding_{i}')(x)
    return act


def template_rows_fn(evo, batch, layout, pair_mask_rows):
    """Return a function adding template embeddings to local pair rows.

    Templates are summed one at a time in the pair dtype to match upstream's rounding.

    Follows TemplateEmbedding.forward.
    """
    C = STATE["C"] if "C" in STATE else _core()
    te = evo.template_embedding
    ste = te.single_template_embedding
    templates = batch.templates
    asym_id = batch.token_features.asym_id
    T = int(templates.aatype.shape[0])

    def template_fn(z_loc, cycle):
        if T == 0:
            return z_loc
        dtype = z_loc.dtype
        pres = [_template_precursors(ste, templates[t], dtype) for t in range(T)]
        keys = [templates.aatype, templates.atom_positions, templates.atom_mask]
        groups = C["TP"].template_slot_groups(keys, T, layout, device=z_loc.device)

        def unit_rows_fn(z_rows, slot, g):
            return _construct_input_rows(ste, z_rows, pres[slot], asym_id, g[0], g[1], dtype)[None]

        def pair_stack_fn(u, mask_loc):
            zz, _ = run_pair_stack_sharded(
                ste.template_embedding_iteration, u[0], mask_loc, layout, with_single=False, key="template"
            )
            return zz[None]

        def finish_fn(t):
            acc = t.new_zeros(tuple(t.shape[1:]), dtype=dtype)
            for k in range(int(t.shape[0])):
                acc += ste.output_layer_norm(t[k])
            emb = acc / (1e-7 + T)
            emb = torch.relu(emb)
            return te.output_linear(emb)

        STATE["stats"]["template_rows"] += layout.R
        out = C["TP"].template_embed_rows(
            z_loc,
            layout,
            n_templ=T,
            c_t=int(te.num_channels),
            unit_rows_fn=unit_rows_fn,
            pair_stack_fn=pair_stack_fn,
            finish_fn=finish_fn,
            mask_loc=pair_mask_rows,
            slot_groups=groups,
            add=True,
        )
        _mark("after_template")
        return out

    return template_fn


def _opm_outer_fn(opm, mask):
    """Return `outer_fn` for output rows [g0, g1) of xfold `OuterProductMean.forward`."""

    def outer_fn(a_blk, b, g0, g1):
        left_act = a_blk.permute(0, 2, 1)
        act = torch.einsum('acb,ade->dceb', left_act, b)
        act = torch.einsum('dceb,cef->dbf', act, opm.output_w) + opm.output_b
        act = act.permute(1, 0, 2)
        norm = torch.einsum('abc,adc->bdc', mask[:, g0:g1], mask)
        return act / (opm.epsilon + norm)

    return outer_fn


def _opm_statement_bytes_per_row(N: int, opm) -> int:
    c = int(opm.num_outer_channel)
    F = int(opm.num_output_channel)
    return int(N) * (2 * c * c * 2 + 2 * F * 2)


def opm_rows_kernel_fn(KM, opm, msa, msa_mask):
    """Return `(outer_fn, bytes_per_row)` for row-chunked OPM using the `af3t_opm` kernels.

    The norm is rounded to bf16 to match the rounding in af3t_msa._mask_norm.
    """
    import af3t_opm as KO

    cell = KM.OPM_CELLS[torch.cuda.get_device_capability(msa.device)[0]]
    W = KM._opm_weights(opm)
    S, N, _ = (int(x) for x in msa.shape)
    c = int(opm.num_outer_channel)
    F = int(opm.num_output_channel)
    eps = float(opm.epsilon)
    msa_c = msa.contiguous()
    mask_c = msa_mask.contiguous()
    with torch.autocast("cuda", enabled=False):
        LT, R = KO.ln_proj2(
            msa_c, W["lnw"], W["lnb"], W["WT"], mask_c, W["eps"], BA=cell["BA"], num_warps=cell["warps"]
        )
    A = LT.view(N * c, S)
    B = R.view(S, N * c)
    m32 = mask_c.float()

    def outer_fn(_a_blk, _b, g0, g1):
        g0, g1 = int(g0), int(g1)
        nb = g1 - g0
        with torch.autocast("cuda", enabled=False):
            T = torch.mm(A[g0 * c : g1 * c], B)
            norm = torch.mm(m32[:, g0:g1].t(), m32).to(torch.bfloat16)
            out = torch.empty((nb, N, F), device=msa_c.device, dtype=torch.float32)
            KO.opm_out(T, W["W16"], W["bias"], norm, eps, 0, nb, N, out, False, BD=cell["BD"], num_warps=cell["warps"])
        del T, norm
        return out

    return outer_fn, N * (2 * c * c + 4 * F + 2 * F + 2)


def msa_rows_fn(evo, batch, layout, pair_mask_rows, target_feat):
    """Return a function running the MSA module on local pair rows.

    The MSA shuffle runs on every rank, so the torch RNG state must match across ranks.

    Follows Evoformer._embed_process_msa.
    """
    C = STATE["C"] if "C" in STATE else _core()
    from xfold.nn import featurization

    def msa_fn(z_loc, cycle):
        dtype = z_loc.dtype
        msa_batch = featurization.shuffle_msa(batch.msa)
        msa_batch = featurization.truncate_msa_batch(msa_batch, evo.num_msa)
        msa_mask = msa_batch.mask.to(dtype=dtype)
        msa_feat = featurization.create_msa_feat(msa_batch).to(dtype=dtype)
        msa = evo.msa_activations(msa_feat)
        msa += evo.extra_msa_target_feat(target_feat)[None]
        for blk in evo.msa_stack:
            opm = blk.outer_product_mean
            # Custom MSA kernels, imported only when the `opm` optimization is enabled.
            KM = sys.modules.get("af3t_msa")
            why = "absent" if KM is None else KM._opm_cell_reason(opm, msa, msa_mask, None)
            if why is None:
                outer_fn, per_row = opm_rows_kernel_fn(KM, opm, msa, msa_mask)
                a_op = b_op = msa
                KM._count("opm", "served:rows")
                _lever("opm_rows", "af3t_opm")
            else:
                mask = msa_mask.unsqueeze(-1)
                m_ln = opm.layer_norm_input(msa)
                a_op = mask * opm.left_projection(m_ln)
                b_op = mask * opm.right_projection(m_ln)
                del m_ln
                outer_fn, per_row = _opm_outer_fn(opm, mask), _opm_statement_bytes_per_row(layout.N, opm)
                if KM is not None and why not in ("off", "cpu"):
                    KM._fallback("opm", why)
                _lever("opm_rows", "statements:" + why)
            C["MS"].opm_rows_budgeted(
                a_op,
                b_op,
                layout,
                outer_fn,
                C_z=int(opm.num_output_channel),
                out=z_loc,
                add=True,
                global_rows=True,
                row_dim=1,
                bytes_per_row=per_row,
            )
            del a_op, b_op, outer_fn
            att = blk.msa_attention1
            key_bias = 1e9 * (torch.max(msa_mask, dim=0).values - 1.0)

            def prep_fn(z_rows, g0, g1, att=att, key_bias=key_bias):
                logits = att.pair_logits(att.pair_norm(z_rows)).permute(2, 0, 1)
                logits += key_bias
                return logits

            bias_shard = C["MS"].pwa_bias_rows(prep_fn, z_loc, layout)

            def values_fn(m_chunk, att=att):
                m_n = att.act_norm(m_chunk)
                v = att.v_projection(m_n).unflatten(-1, (att.num_head, att.value_dim))
                g = torch.sigmoid(att.gating_query(m_n))
                return (v, g)

            def attend_fn(w, state, g0, g1):
                v, g = state
                v_avg = torch.einsum(
                    'hqk,bkhc->bqhc', w.to(v.dtype) if w.dtype != v.dtype and not torch.is_autocast_enabled() else w, v
                )
                v_avg = torch.reshape(v_avg, v_avg.shape[:-2] + (-1,))
                return v_avg * g[:, g0:g1]

            upd = C["MS"].pwa_rows(
                msa, bias_shard, layout, values_fn=values_fn, attend_fn=attend_fn, out_fn=att.output_projection
            )
            msa += upd
            del upd, bias_shard
            msa += blk.msa_transition(msa)
            z_loc, _ = run_pair_stack_sharded([blk], z_loc, pair_mask_rows, layout, with_single=False, key="msa")
        STATE["stats"]["msa_blocks_rows"] += layout.R
        _mark("after_msa")
        return z_loc

    return msa_fn


def run_trunk_sharded_xfold(A, model, batch, layout, *, num_recycles: Optional[int] = None):
    """Run the trunk with the pair representation sharded by rows.

    Follows Evoformer.forward.
    """
    C = STATE["C"] if "C" in STATE else _core()
    lay = C["D"].require_sharded(layout, "run_trunk_sharded_xfold")
    evo = model.evoformer
    b = A._B(model, batch)
    n_iter = (model.num_recycles if num_recycles is None else int(num_recycles)) + 1
    tf = A.run_target_feat(model, b)
    N = int(tf.shape[0])
    if N != lay.N:
        raise C["Refused"](f"run_trunk_sharded_xfold: target_feat has N={N}, the item layout N={lay.N}")
    left = evo.left_single(tf)
    right = evo.right_single(tf)
    zdtype = left.dtype
    mask = b.token_features.mask
    pair_mask_rows = C["TR"].pair_mask_rows(mask, lay.r0, lay.r1).to(dtype=zdtype)
    ii, jj = _bond_pairs(evo, b)
    tfeat = b.token_features

    def init_rows_fn(g0, g1):
        return C["TR"].outer_sum_rows(left, right, g0, g1)

    def recycle_update_fn(z_rows):
        return evo.prev_embedding(evo.prev_embedding_layer_norm(z_rows.float()))

    template_fn_inner = template_rows_fn(evo, b, lay, pair_mask_rows)

    def relpos_rows(g0, g1):
        return evo.position_activations(_rel_feat_rows(tfeat, g0, g1, zdtype))

    def bond_rows(g0, g1):
        return evo.bond_embedding(_contact_rows(ii, jj, g0, g1, N, zdtype, tf.device)[:, :, None])

    def template_fn(z_loc, cycle):
        C["SH"].produce_rows_(z_loc, lay, relpos_rows, op="add")
        C["SH"].produce_rows_(z_loc, lay, bond_rows, op="add")  # A separate add, to match upstream's rounding order.
        STATE["stats"]["trunk_rows"] += lay.R
        _mark("trunk_entry") if cycle == 0 else None
        return template_fn_inner(z_loc, cycle)

    msa_fn = msa_rows_fn(evo, b, lay, pair_mask_rows, tf)

    def single_recycle_fn(s, cycle):
        out = evo.single_activations(tf)
        out += evo.prev_single_embedding(evo.prev_single_embedding_layer_norm(s.float()))
        return out

    def pairstack_fn(s, z_loc, cycle):
        z_loc, s = run_pair_stack_sharded(
            evo.trunk_pairformer, z_loc, pair_mask_rows, lay, s=s, seq_mask=mask, with_single=True, key="trunk"
        )
        _mark("after_pairstack")
        return s, z_loc

    s_init = torch.zeros(N, evo.seq_channel, device=tf.device)
    like = torch.empty((N, int(evo.pair_channel)), dtype=zdtype, device=tf.device)
    g_before = STATE["stats"]["gathers_in_trunk"]
    out = C["TR"].run_trunk_sharded(
        lay,
        n_cycles=n_iter,
        init_rows_fn=init_rows_fn,
        init_like=like,
        recycle_update_fn=recycle_update_fn,
        s_init=s_init,
        single_recycle_fn=single_recycle_fn,
        template_fn=template_fn,
        msa_fn=msa_fn,
        pairstack_fn=pairstack_fn,
        gather="none",
        log=_log,
    )
    STATE["stats"]["gathers_in_trunk"] = g_before
    STATE["trunk_record"] = out.record
    _mark("no_gather")
    return {"pair": out.z.float(), "single": out.s.float(), "target_feat": tf}


def rows_to_host_rank0(rows_shard, layout):
    """Gather [R, W] row shards into an [N, W] matrix in rank 0's pinned host memory.

    Collective. Returns None on other ranks.
    """
    C = STATE["C"] if "C" in STATE else _core()
    STATE["stats"]["host_matrices"] += 1
    return C["D"].gather_rows_to_rank0_host(rows_shard.contiguous(), layout)


def _pair_mask_rows(seq_mask, lay, dtype):
    C = STATE["C"] if "C" in STATE else _core()
    return C["TR"].pair_mask_rows(seq_mask.to(dtype=dtype), lay.r0, lay.r1)


def run_distogram_sharded(model, batch, emb_loc, layout, *, rows: Optional[int] = None):
    """Run DistogramHead.forward on the trunk pair shard.

    Collective. Rank 0 gets bin_edges and contact_probs [N, N] on the host, others get None.
    """
    C = STATE["C"] if "C" in STATE else _core()
    import af3_torch_api as A

    dh = model.distogram_head
    b = A._B(model, batch)
    lay = C["D"].require_sharded(layout, "run_distogram_sharded")
    z = emb_loc["pair"]
    plan = STATE.get("ztrunk")
    if plan is not None and plan.z is z:  # The distogram head needs the whole shard on the GPU.
        _ztrunk_close(need_device=True)
        if plan.consumed:
            raise XfoldTPRefused(
                "run_distogram_sharded: the distogram head needs this GPU's part of the pair representation, which "
                "was already freed or overwritten"
            )
    seq_mask = b.token_features.mask.to(dtype=torch.bool)
    pm_rows = seq_mask[lay.r0 : lay.r1, None] * seq_mask[None, :]
    nb = int(dh.is_contact_bin.shape[0])
    rows, _src = C["HD"].conf_rows(lay.N, nb, rows)
    contact_rows = None
    for i0, i1, logits in C["HD"].sym_logit_rows(dh.half_logits, z, lay, rows, bins=nb):
        probs = torch.softmax(logits, dim=-1)
        cp = torch.einsum('ijk,k->ij', probs, dh.is_contact_bin)
        cp = pm_rows[i0:i1] * cp
        if contact_rows is None:
            contact_rows = cp.new_empty((lay.R, lay.N))
        contact_rows[i0:i1] = cp
        del probs, logits, cp
    STATE["stats"]["distogram_rows"] += lay.R
    _mark("distogram")
    full = rows_to_host_rank0(contact_rows, lay)
    del contact_rows
    if full is None:
        return None
    return {"bin_edges": dh.breaks.cpu(), "contact_probs": full}


def _dgram_rows(positions, g0: int, g1: int, config):
    """Return rows [g0, g1) of xfold.nn.template.dgram_from_positions(positions, config)."""
    lower_breaks = torch.square(
        torch.linspace(config.min_bin, config.max_bin, config.num_bins, device=positions.device)
    )
    upper_breaks = torch.concatenate([lower_breaks[1:], torch.ones(1, device=lower_breaks.device) * 1e8], dim=-1)
    dist2 = torch.sum(torch.square(positions[g0:g1, None, :] - positions[None, :, :]), dim=-1, keepdims=True)
    return (dist2 > lower_breaks).to(dtype=torch.float32) * (dist2 < upper_breaks).to(dtype=torch.float32)


def run_confidence_sharded(model, batch, emb_loc, layout, positions, *, rows: Optional[int] = None):
    """Run ConfidenceHead.forward for one sample on the trunk pair shard.

    Collective. Rank 0 gets the outputs, with [N, N] matrices on the host.
    """
    if os.environ.get("XFOLD_TP_LEAKCHECK"):
        _leakreport("confidence_entry")
    C = STATE["C"] if "C" in STATE else _core()
    import af3_torch_api as A
    from xfold.nn import atom_layout

    ch = model.confidence_head
    b = A._B(model, batch)
    lay = C["D"].require_sharded(layout, "run_confidence_sharded")
    r0, r1, N = lay.r0, lay.r1, lay.N
    seq_mask = b.token_features.mask
    asym_id = b.token_features.asym_id
    dtype = positions.dtype
    seq_mask_cast = seq_mask.to(dtype=dtype)
    pm_rows = (seq_mask_cast[r0:r1, None] * seq_mask_cast[None, :]).to(dtype=dtype)
    target_feat = emb_loc["target_feat"].clone().to(dtype=dtype)
    single_act = emb_loc["single"].clone().to(dtype=dtype)
    left = ch.left_target_feat_project(target_feat)
    right = ch.right_target_feat_project(target_feat)
    pb_pos = atom_layout.convert(b.pseudo_beta_info.token_atoms_to_pseudo_beta, positions, layout_axes=(-3, -2))

    def embed(z_rows, g0, g1):
        # out[i, j] = left[j] + right[i], as in upstream's confidence head.
        out = left[None, :, :] + right[g0:g1, None, :]
        dg = _dgram_rows(pb_pos, g0, g1, ch.dgram_features_config)
        dg *= pm_rows[g0 - r0 : g1 - r0, :, None]
        out = out + ch.distogram_feat_project(dg)
        return z_rows.to(dtype=dtype) + out

    hb, _src = C["HD"].conf_rows(N, 64, rows)
    plan = STATE.get("ztrunk")
    ip = None
    if (
        plan is not None
        and not plan.closed
        and plan.z is emb_loc["pair"]
        and int(STATE.get("ztrunk_pass") or 0) < plan.passes
    ):
        ip = int(STATE["ztrunk_pass"])
        src, inplace = plan.begin(ip, last_use=False, out_dtype=torch.float32)
    else:
        src, inplace = emb_loc["pair"], False
    pair = C["HD"].embed_rows(embed, src, lay, hb, inplace=inplace, out_dtype=torch.float32)
    # On the last sample, free the trunk shard's host copy before the pair stack runs.
    if ip is not None and hasattr(plan, "retire"):
        _lever("ztrunk_retire", str(plan.retire(ip)))
    _mark("confidence")
    pair, single_act = run_pair_stack_sharded(
        ch.confidence_pairformer,
        pair,
        pm_rows,
        lay,
        s=single_act,
        seq_mask=seq_mask,
        with_single=True,
        key="confidence",
    )
    nb_pde = int(ch.bin_centers.shape[0])
    pde_rows = torch.empty((lay.R, N), dtype=torch.float32, device=pair.device)
    for i0, i1, logits in C["HD"].sym_logit_rows(
        lambda zz: ch.left_half_distance_logits(ch.logits_ln(zz)), pair, lay, hb, bins=nb_pde
    ):
        probs = torch.softmax(logits, dim=-1)
        pde_rows[i0:i1] = torch.sum(probs * ch.bin_centers, dim=-1) * pm_rows[i0:i1]
        del probs, logits
    nb_pae = int(ch.pae_bin_centers.shape[0])
    pae_rows = torch.empty((lay.R, N), dtype=torch.float32, device=pair.device)
    tmg_rows = torch.empty((lay.R, N), dtype=torch.float32, device=pair.device)
    tmi_rows = torch.empty((lay.R, N), dtype=torch.float32, device=pair.device)
    pm_bool = pm_rows.to(dtype=torch.bool)
    seq_mask_b = seq_mask_cast.to(dtype=torch.bool)
    _uniq, inv = torch.unique(asym_id, return_inverse=True)
    per_chain = torch.bincount(inv[seq_mask_b], minlength=int(_uniq.shape[0])).to(dtype=torch.int32)
    num_chain_tokens = per_chain[inv] * seq_mask_b.to(dtype=torch.int32)
    n_glob = seq_mask.sum()
    for i0, i1, logits in C["HD"].logit_rows(
        lambda zz: ch.pae_logits(ch.pae_logits_ln(zz)), pair, lay, hb, bins=nb_pae
    ):
        probs = torch.softmax(logits, dim=-1)
        g0, g1 = r0 + i0, r0 + i1
        pae_rows[i0:i1] = torch.sum(probs * ch.pae_bin_centers, dim=-1) * pm_bool[i0:i1]
        # Interface and global token counts, as in head.py _get_tmscore_adjusted_pae.
        xs = asym_id[g0:g1, None] == asym_id[None, :]
        nit = num_chain_tokens[None, :] + num_chain_tokens[g0:g1, None]
        nit -= xs * (nit // 2)
        nit = nit * pm_bool[i0:i1]
        ngt = torch.ones(size=xs.shape, dtype=torch.int32, device=xs.device)
        ngt *= n_glob
        tmg_rows[i0:i1] = _tm_term(ngt, ch.pae_bin_centers, probs)
        tmi_rows[i0:i1] = _tm_term(nit, ch.pae_bin_centers, probs)
        del probs, logits, xs, nit, ngt
    STATE["stats"]["conf_rows"] += lay.R
    import einops

    plddt_logits = einops.rearrange(
        ch.plddt_logits(ch.plddt_logits_ln(single_act)),
        '... (n_atom n_bins) -> ... n_atom n_bins',
        n_bins=ch.num_plddt_bins,
    )
    predicted_lddt = torch.sum(torch.softmax(plddt_logits, dim=-1) * ch.plddt_bin_centers, dim=-1) * 100.0
    er_logits = einops.rearrange(
        ch.experimentally_resolved_logits(ch.experimentally_resolved_ln(single_act)),
        '... (n_atom n_bins) -> ... n_atom n_bins',
        n_bins=2,
    )
    predicted_experimentally_resolved = torch.softmax(er_logits, dim=-1)[..., 1]
    sums = torch.stack([pde_rows.sum(dtype=torch.float32), pm_rows.sum(dtype=torch.float32)])
    C["D"].allreduce_(sums, op="sum")
    average_pde = sums[0] / sums[1]
    full_pde, full_pae, tmg, tmi = (rows_to_host_rank0(x, lay) for x in (pde_rows, pae_rows, tmg_rows, tmi_rows))
    del pde_rows, pae_rows, tmg_rows, tmi_rows, pair
    if ip is not None:
        plan.end(ip, device_needed_next=False)
        STATE["ztrunk_pass"] = ip + 1
        _lever("ztrunk", plan.words[ip])
    _mark("confidence")
    if full_pde is None:
        return None
    return {
        "predicted_lddt": predicted_lddt,
        "predicted_experimentally_resolved": predicted_experimentally_resolved,
        "full_pde": full_pde,
        "average_pde": average_pde,
        "full_pae": full_pae,
        "tmscore_adjusted_pae_global": tmg,
        "tmscore_adjusted_pae_interface": tmi,
    }


def _tm_term(num_interface_tokens, bin_centers, pae_probs):
    """Compute ConfidenceHead._get_tmscore_adjusted_pae.get_tmscore_adjusted_pae on a row block."""
    clipped_num_res = torch.clamp(num_interface_tokens, min=19)
    d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
    d0 = d0[:, :, None]
    bc = bin_centers[None, None, :]
    tm_per_bin = 1.0 / (1 + torch.square(bc) / torch.square(d0))
    return torch.sum(pae_probs * tm_per_bin, dim=-1)


def _rel_feat_rows(tf, g0: int, g1: int, dtype):
    """Return rows [g0, g1) of the relative encoding as [rows, N, 139].

    Follows xfold.nn.featurization.create_relative_encoding(token_features, 32, 2).
    """
    TR = (STATE["C"] if "C" in STATE else _core())["TR"]
    asym_same = TR.same_rows(tf.asym_id, g0, g1)
    rel_pos = TR.relpos_onehot_rows(tf.residue_index, g0, g1, 32, condition=asym_same, dtype=dtype)
    res_same = asym_same & TR.same_rows(tf.residue_index, g0, g1)
    rel_token = TR.relpos_onehot_rows(tf.token_index, g0, g1, 32, condition=res_same, dtype=dtype)
    ent_same = TR.same_rows(tf.entity_id, g0, g1)
    rel_chain = TR.relpos_onehot_rows(tf.sym_id, g0, g1, 2, condition=ent_same, dtype=dtype)
    return torch.concatenate([rel_pos, rel_token, ent_same.to(dtype=dtype)[..., None], rel_chain], dim=-1)


def dit_block_fns(tr, i: int, mask):
    """Build DiTBlockFns for block i of an xfold DiffusionTransformer."""
    C = STATE["C"] if "C" in STATE else _core()
    sa, tb = tr.self_attention[i], tr.transition_block[i]
    if not tr.of3:
        raise XfoldTPRefused(
            "dit_block_fns: multi-GPU runs only support the OpenFold3 weight layout, but xfold.of3.OF3 is False"
        )

    def norm(a, s):
        return sa.adaptive_layernorm(a, s)

    def kv(x):
        return _kv_heads(sa, x)

    def attn(x_q, kvh, bias_q, g):
        return _attention_core(sa, x_q, kvh[0], kvh[1], bias_q, mask)

    def update(a, o_rows, s, rr):
        q0, q1 = rr
        s_rows = s[q0:q1]
        a_rows = a[q0:q1] + sa.adaptive_zero_init(o_rows, s_rows)
        a_rows += tb(a_rows, s_rows)
        return a_rows

    def bias(z_rows):
        return tr.pair_logits_projection[i](tr.pair_input_layer_norm[i](z_rows))

    return C["DF"].DiTBlockFns(norm, kv, attn, update, bias)


DIFF_CACHE_RESERVE_GB = 18.0  # GB of memory to keep free in addition to the bias cache and pair conditioning.


def _bias_cache_rule(C, lay, *, n_blocks: int, H: int, elt: int = 2, c_cond: int = 128) -> Optional[bool]:
    """Check whether the pair-bias cache fits in free memory on all ranks.

    Returns None when an environment variable sets the choice or CUDA is unavailable. Every rank
    must call it.
    """
    for k in ("ROWPAIR_DIFF_BIAS_CACHE", "ROWPAIR_DIFF_BIAS_CACHE_GB"):
        v = (os.environ.get(k) or "").strip().lower()
        if v not in ("", "auto"):
            STATE["stats"]["diff_bias_cache_rule"] = f"env:{k}"
            return None
    try:
        free = C["D"].agreed_free_bytes()
    except Exception:  # noqa: BLE001
        free = None
    if free is None:
        STATE["stats"]["diff_bias_cache_rule"] = "core:no_cuda"
        return None
    R = int(getattr(lay, "Rmax", None) or lay.R)
    need = int(n_blocks) * int(H) * R * int(lay.N) * int(elt)
    zc = R * int(lay.N) * int(c_cond) * int(elt)
    on = need + zc + int(DIFF_CACHE_RESERVE_GB * 1e9) <= int(free)
    STATE["stats"]["diff_bias_cache_rule"] = (
        f"kit:{'on' if on else 'off'}:need={need / 1e9:.1f}+{zc / 1e9:.1f}GB:free={free / 1e9:.1f}"
        f"GB:reserve={DIFF_CACHE_RESERVE_GB:.0f}GB"
    )
    return bool(on)


class _DiffCtx(object):
    """Sharded DiffusionHead conditioning for one rollout, built on the first denoiser call."""

    def __init__(self, model, layout):
        self.model, self.lay = model, layout
        self.primed = False


def _encoder_static_banded(enc, batch, trunk_single_cond, zc_shard, lay, sched):
    """Run `AtomCrossAttEncoder.compute_static` using the sharded trunk pair conditioning.

    Apart from the trunk pair term, the code is upstream's, verbatim, as it appears in the kit's
    modified xfold.
    """
    C = STATE["C"] if "C" in STATE else _core()
    from xfold.nn import atom_layout

    token_atoms_single_cond, _ = enc._per_atom_conditioning(batch)
    token_atoms_mask = batch.predicted_structure_info.atom_mask
    queries_single_cond = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, token_atoms_single_cond, layout_axes=(-3, -2)
    )
    queries_mask = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, token_atoms_mask, layout_axes=(-2, -1)
    )
    if trunk_single_cond is not None:
        tsc = enc.embed_trunk_single_cond(enc.lnorm_trunk_single_cond(trunk_single_cond))
        queries_single_cond += atom_layout.convert(batch.atom_cross_att.tokens_to_queries, tsc, layout_axes=(-2,))
    queries_single_cond = queries_single_cond * queries_mask[..., None]
    keys_single_cond = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_single_cond, layout_axes=(-3, -2)
    )
    keys_mask = atom_layout.convert(batch.atom_cross_att.queries_to_keys, queries_mask, layout_axes=(-2, -1))
    row_act = enc.single_to_pair_cond_row_1(torch.relu(queries_single_cond))
    pair_cond_keys_input = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_single_cond, layout_axes=(-3, -2)
    )
    col_act = enc.single_to_pair_cond_col_1(torch.relu(pair_cond_keys_input))
    pair_act = row_act[:, :, None, :] + col_act[:, None, :, :]
    t2q, t2k = batch.atom_cross_att.tokens_to_queries, batch.atom_cross_att.tokens_to_keys
    q_idx, k_idx = t2q.gather_idxs.long()[None], t2k.gather_idxs.long()[None]
    gmask = t2q.gather_mask[:, :, None] & t2k.gather_mask[:, None, :]
    plan = C["DF"].band_plan(q_idx, k_idx, gmask[None], lay.N, max_w=None, max_extra_rows=None)
    proj = lambda z_rows: enc.embed_trunk_pair_cond(enc.lnorm_trunk_pair_cond(z_rows))  # noqa: E731
    band, extras = C["DF"].pair_band_rows(proj, zc_shard, lay, plan, rows=sched.band_rows if sched else None)
    tp = C["DF"].band_lookup(band, extras, plan)[0]
    tp *= gmask.reshape(gmask.shape + (1,))  # Apply atom_layout.convert's mask multiply.
    pair_act += tp
    del band, extras, tp
    STATE["stats"]["band_rows"] += lay.R
    # The rest is upstream's code, verbatim.
    queries_ref_pos = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, batch.ref_structure.positions, layout_axes=(-3, -2)
    )
    queries_ref_space_uid = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, batch.ref_structure.ref_space_uid, layout_axes=(-2, -1)
    )
    keys_ref_pos = atom_layout.convert(batch.atom_cross_att.queries_to_keys, queries_ref_pos, layout_axes=(-3, -2))
    keys_ref_space_uid = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_ref_space_uid, layout_axes=(-2, -1)
    )
    return _encoder_static_tail(
        enc, pair_act, queries_ref_pos, queries_ref_space_uid, keys_ref_pos, keys_ref_space_uid,
        token_atoms_mask, queries_single_cond, queries_mask, keys_single_cond, keys_mask,
    )


def _encoder_static_tail(
    enc, pair_act, queries_ref_pos, queries_ref_space_uid, keys_ref_pos, keys_ref_space_uid,
    token_atoms_mask, queries_single_cond, queries_mask, keys_single_cond, keys_mask,
):
    import xfold.of3 as OF3

    offsets_valid = queries_ref_space_uid[:, :, None] == keys_ref_space_uid[:, None, :]
    if getattr(OF3, "OF3", False):  # With OpenFold3 weights, exclude padded key atoms.
        offsets_valid = offsets_valid & keys_mask[:, None, :].to(dtype=torch.bool)
    offsets = queries_ref_pos[:, :, None, :] - keys_ref_pos[:, None, :, :]
    pair_act += enc.embed_pair_offsets_1(offsets) * offsets_valid[:, :, :, None]
    sq_dists = torch.sum(torch.square(offsets), dim=-1)
    pair_act += enc.embed_pair_distances_1(1.0 / (1 + sq_dists[:, :, :, None])) * offsets_valid[:, :, :, None]
    pair_act += enc.embed_pair_offsets_valid(offsets_valid[:, :, :, None].to(dtype=torch.float32))
    pair_act2 = enc.pair_mlp_1(torch.relu(pair_act))
    pair_act2 = enc.pair_mlp_2(torch.relu(pair_act2))
    pair_act += enc.pair_mlp_3(torch.relu(pair_act2))
    enc_pair_logits = enc.atom_transformer_encoder.compute_pair_logits(pair_act)
    return dict(
        token_atoms_mask=token_atoms_mask,
        queries_single_cond=queries_single_cond,
        queries_mask=queries_mask,
        keys_single_cond=keys_single_cond,
        keys_mask=keys_mask,
        pair_cond=pair_act,
        enc_pair_logits=enc_pair_logits,
    )


def _prime_diffusion(ctx: _DiffCtx, batch, embeddings, use_conditioning: bool):
    C = STATE["C"] if "C" in STATE else _core()
    DF = C["DF"]
    model, lay = ctx.model, ctx.lay
    dh = model.diffusion_head
    z = embeddings["pair"]  # [R, N, 128] fp32 shard
    adt = _act_dtype(z)
    elt = torch.empty((), dtype=adt).element_size()
    ctx.sched = DF.DiffusionSchedule.decide(
        lay,
        c_z=int(z.shape[-1]),
        c_in=int(dh.c_pair_cond_initial),
        c_cond=int(dh.pair_channel),
        H=int(dh.transformer.num_head),
        S=1,
        n_blocks=int(dh.transformer.num_blocks),
        c_pair=int(dh.atom_cross_att_encoder.per_atom_pair_channels),
        elt=elt,
        bias_cache=_bias_cache_rule(
            C,
            lay,
            n_blocks=int(dh.transformer.num_blocks),
            H=int(dh.transformer.num_head),
            elt=elt,
            c_cond=int(dh.pair_channel),
        ),
    )
    tf = batch.token_features

    def embed(z_rows, g0, g1):
        pe = use_conditioning * z_rows
        rel = _rel_feat_rows(tf, g0, g1, pe.dtype)
        f2d = torch.concatenate([pe, rel], dim=-1)
        return dh.pair_cond_initial_projection(dh.pair_cond_initial_norm(f2d))

    trans = [lambda x, g0, g1: dh.pair_transition_0(x), lambda x, g0, g1: dh.pair_transition_1(x)]
    out = torch.empty((lay.R, lay.N, int(dh.pair_channel)), dtype=adt, device=z.device)
    ctx.zc = DF.pair_cond_rows(
        embed,
        _ztrunk_source(z),
        lay,
        c_out=int(dh.pair_channel),
        rows=ctx.sched.cond_rows or None,
        transitions=trans,
        out=out,
    )
    STATE["stats"]["zcond_rows"] += lay.R
    ctx.cache = DF.PairBiasCache(enabled=ctx.sched.bias_cache)
    seq_mask = batch.token_features.mask
    ctx.blocks = [dit_block_fns(dh.transformer, i, seq_mask) for i in range(int(dh.transformer.num_blocks))]
    ctx.enc_static = _encoder_static_banded(
        dh.atom_cross_att_encoder, batch, embeddings["single"], ctx.zc, lay, ctx.sched
    )
    ctx.dec_pl = dh.atom_cross_att_decoder.atom_transformer_decoder.compute_pair_logits(ctx.enc_static["pair_cond"])
    ctx.primed = True
    _mark("diffusion_start")


def _dh_forward_sharded(ctx: _DiffCtx, positions_noisy, noise_level, batch, embeddings, use_conditioning: bool):
    """Run `DiffusionHead.forward` with the pair conditioning sharded by rows.

    The single conditioning, atom encoder and decoder steps repeat upstream's code.
    """
    C = STATE["C"] if "C" in STATE else _core()
    # Ranks can round differently, so broadcast rank 0's positions on every call.
    synced = C["DF"].sync_replicated(
        positions_noisy.contiguous(), "diffusion.positions_noisy", mode=_positions_sync_mode()
    )
    if synced.data_ptr() != positions_noisy.data_ptr():
        positions_noisy.copy_(synced)  # Copy in place so the sampler's update uses rank 0's state.
    del synced

    C = STATE["C"] if "C" in STATE else _core()
    from xfold.nn import diffusion_head as DHM

    dh, lay = ctx.model.diffusion_head, ctx.lay
    if not ctx.primed:
        _prime_diffusion(ctx, batch, embeddings, use_conditioning)
    trunk_single_cond = dh._single_conditioning(batch, embeddings, noise_level, use_conditioning)
    sequence_mask = batch.token_features.mask
    atom_mask = batch.predicted_structure_info.atom_mask
    act = positions_noisy * atom_mask[..., None]
    act = act / torch.sqrt(noise_level**2 + DHM.SIGMA_DATA**2)
    enc = dh.atom_cross_att_encoder(
        batch=batch,
        token_atoms_act=act,
        trunk_single_cond=embeddings['single'],
        trunk_pair_cond=ctx.zc,
        static=ctx.enc_static,
    )
    act = enc.token_act
    act += dh.single_cond_embedding_projection(dh.single_cond_embedding_norm(trunk_single_cond))
    act = C["DF"].diffusion_transformer_sharded(
        ctx.blocks, act, trunk_single_cond, ctx.zc, lay, schedule=ctx.sched, bias_cache=ctx.cache
    )
    STATE["stats"]["dit_blocks"] += len(ctx.blocks)
    act = dh.output_norm(act)
    position_update = dh.atom_cross_att_decoder(batch=batch, token_act=act, enc=enc, pair_logits=ctx.dec_pl)
    skip_scaling = DHM.SIGMA_DATA**2 / (noise_level**2 + DHM.SIGMA_DATA**2)
    out_scaling = noise_level * DHM.SIGMA_DATA / torch.sqrt(noise_level**2 + DHM.SIGMA_DATA**2)
    out = (skip_scaling * positions_noisy + out_scaling * position_update.to(torch.float32)) * atom_mask[..., None]
    # Use rank 0's denoised output on every rank.
    out = C["DF"].sync_replicated(out.contiguous(), "diffusion.denoised", mode=_positions_sync_mode())
    return out


POSITIONS_SYNC = "bcast"


def det_level() -> int:
    try:
        return 1 if torch.are_deterministic_algorithms_enabled() else 0
    except Exception:
        return 0


def _positions_sync_mode() -> str:
    m = POSITIONS_SYNC
    if not STATE.get("sync_recorded"):
        C = STATE["C"] if "C" in STATE else _core()
        C["EV"].record_schedule(det=det_level(), noise_sync=m, diff_noise="bcast_rank0_state")
        STATE["sync_recorded"] = True
    _lever("positions_sync", m)
    return m


def _dh_dispatch(dh):
    def forward(positions_noisy, noise_level, batch, embeddings, use_conditioning=True):
        ctx = STATE.get("diff_ctx")
        if ctx is None:
            return type(dh).forward(dh, positions_noisy, noise_level, batch, embeddings, use_conditioning)
        return _dh_forward_sharded(ctx, positions_noisy, noise_level, batch, embeddings, use_conditioning)

    forward._rowpair_dispatch = True
    return forward


# Encoder tensors to free after the rollout. Must not include tensors owned by the batch.
ROLLOUT_PRIVATE_STATICS = ("pair_cond", "enc_pair_logits", "queries_single_cond", "keys_single_cond")


def _release_rollout(ctx) -> float:
    """Free the rollout's GPU tensors and return their size in GB.

    Storage is released explicitly because torch.compile can keep the tensors alive.
    """
    from opt_core.mem.rowpair.shard import release_storage_

    freed = 0
    seen = set()

    def rel(t):
        nonlocal freed
        if not torch.is_tensor(t) or not t.is_cuda:
            return
        st = t.untyped_storage()
        key = int(st.data_ptr()) if st.nbytes() else id(st)
        if key in seen or st.nbytes() == 0:
            return
        seen.add(key)
        nb = int(st.nbytes())
        try:
            release_storage_(t)
            freed += nb
        except Exception:  # noqa: BLE001  # Skip storage that cannot be resized, such as shared or external storage.
            pass

    rel(getattr(ctx, "zc", None))
    cache = getattr(ctx, "cache", None)
    store = getattr(cache, "store", None)
    if isinstance(store, dict):
        for t in list(store.values()):
            rel(t)
        store.clear()
    rel(getattr(ctx, "dec_pl", None))
    es = getattr(ctx, "enc_static", None)
    if isinstance(es, dict):
        for k in ROLLOUT_PRIVATE_STATICS:
            rel(es.get(k))
    for k in ("zc", "cache", "dec_pl", "enc_static", "blocks", "sched"):
        if hasattr(ctx, k):
            setattr(ctx, k, None)
    gb = freed / 1e9
    st = STATE["stats"]
    st["rollout_released_gb"] = round(float(st.get("rollout_released_gb") or 0.0) + gb, 3)
    return gb


def _leakcheck(ctx) -> None:
    import weakref

    refs = []
    for k in ("zc", "dec_pl"):
        v = getattr(ctx, k, None)
        if v is not None:
            try:
                refs.append((k, weakref.ref(v)))
            except TypeError:
                pass
    es = getattr(ctx, "enc_static", None)
    if isinstance(es, dict):
        for k, v in es.items():
            if torch.is_tensor(v) and v.is_cuda and v.numel() * v.element_size() > (64 << 20):
                refs.append((f"enc_static[{k}]", weakref.ref(v)))
    cache = getattr(ctx, "cache", None)
    for attr in ("entries", "_entries", "cache", "_cache", "store", "_store", "blocks", "_blocks"):
        v = getattr(cache, attr, None)
        if isinstance(v, (list, dict)) and len(v):
            e0 = (list(v.values()) if isinstance(v, dict) else list(v))[0]
            if torch.is_tensor(e0):
                refs.append((f"cache.{attr}[0]", weakref.ref(e0)))
            break
    try:
        refs.append(("ctx", weakref.ref(ctx)))
    except TypeError:
        pass
    STATE["_leak_refs"] = refs


def _leakreport(where: str) -> None:
    refs = STATE.get("_leak_refs") or []
    if not refs:
        return
    import gc

    def desc(r):
        if isinstance(r, dict):
            return "dict[" + ",".join(str(k)[:28] for k in list(r.keys())[:10]) + "]"
        if type(r).__name__ == "frame":
            return f"frame:{r.f_code.co_name}@{os.path.basename(r.f_code.co_filename)}:{r.f_lineno}"
        if isinstance(r, (list, tuple)):
            return f"{type(r).__name__}(len={len(r)})"
        if type(r).__name__ in ("cell", "method", "function", "builtin_function_or_method", "partial"):
            return (
                f"{type(r).__name__}:"
                f"{getattr(r, '__qualname__', getattr(getattr(r, 'func', None), '__qualname__', '?'))}"
            )
        return f"{type(r).__module__}.{type(r).__qualname__}"

    def chain(obj, depth, seen):
        out = []
        if depth == 0:
            return out
        for r in gc.get_referrers(obj):
            if (
                id(r) in seen
                or r is refs
                or type(r).__name__ == "frame"
                and r.f_code.co_name in ("chain", "_leakreport")
            ):
                continue
            seen.add(id(r))
            out.append(("  " * (4 - depth)) + desc(r))
            if isinstance(r, (dict, list, tuple)) or type(r).__name__ in ("cell", "partial", "traceback", "frame"):
                out.extend(chain(r, depth - 1, seen))
        return out

    alive = [(k, w()) for k, w in refs if w() is not None]
    _log(f"[leakcheck] at {where}: alive={[k for k, _ in alive]} of {[k for k, _ in refs]}")
    for k, obj in alive:
        lines = chain(obj, 3, {id(alive), id(obj)})
        _log(
            f"[leakcheck] {k} {tuple(obj.shape) if torch.is_tensor(obj) else type(obj).__name__} referrers:\n"
            + "\n".join(lines[:40])
        )
    STATE["_leak_refs"] = []


RANK_SPREAD_REFUSE_A = 1.0  # Raise if ranks' samples differ by more than this, in Angstroms.


def _rank_spread_A(C, xyz) -> float:
    D = C["D"]
    if not D.is_dist():
        return 0.0
    # Get a copy of rank 0's samples.
    ref = C["BC"].broadcast_tensordict({"xyz": xyz.detach().clone().contiguous()}, src=0)["xyz"].to(xyz.device)
    d = (xyz.float() - ref.float()).abs().amax().reshape(1)
    D.allreduce_(d, op="max")
    v = float(d.item())
    C["EV"].record_schedule(diff_rank_spread_A=round(v, 6), diff_noise="bcast_rank0_state")
    STATE["stats"]["diff_rank_spread_A"] = v
    return v


def run_diffusion_sharded(
    model, batch, emb_loc, layout, seed, *, num_samples: Optional[int] = None, steps: Optional[int] = None
):
    """Run the AF3 sampler with the denoiser's pair conditioning sharded by rows."""
    C = STATE["C"] if "C" in STATE else _core()
    import af3_torch_api as A

    lay = C["D"].require_sharded(layout, "run_diffusion_sharded")
    dh = model.diffusion_head
    if not getattr(dh.__dict__.get("forward"), "_rowpair_dispatch", False):
        dh.forward = _dh_dispatch(dh)  # The sampler calls self.diffusion_head(...), so hook the instance forward.
    saved = (getattr(dh, "use_hoist", False), getattr(dh, "use_step_graph", False), getattr(model, "sample_batch", 0))
    dh.use_hoist = False  # _DiffCtx already caches the conditioning, and a CUDA graph would contain collectives.
    dh.use_step_graph = False
    model.sample_batch = 0  # The sharded denoiser handles one sample per call.
    _lever("hoist", "replaced:rowpair_zcond_rows+bias_cache+band_statics")
    _lever("stepgraph", "off:n_gpu>1")
    _lever("sbatch", "skipped:rowpair_sampler")
    if getattr(model.diffusion_head, "use_atom_window", False):
        model.diffusion_head.use_atom_window = False
    _lever("atom_window", "skipped:rowpair_hoist")
    _lever("atom_rows", "skipped:rowpair_hoist")
    if getattr(model, "batched_prologue", False):
        model.batched_prologue = False
    _lever("prologue", "skipped:rowpair_sampler")
    plan = _ztrunk_new(C, emb_loc["pair"], passes=int(num_samples or model.num_samples))
    _lever("ztrunk_entry", plan.park_now())
    STATE["diff_ctx"] = _DiffCtx(model, lay)
    try:
        xyz = A.run_diffusion(model, batch, emb_loc, seed=seed, steps=steps, num_samples=num_samples)
    finally:
        ctx, STATE["diff_ctx"] = STATE["diff_ctx"], None
        dh.use_hoist, dh.use_step_graph, model.sample_batch = saved
        if ctx is not None:
            if os.environ.get("XFOLD_TP_LEAKCHECK"):
                _leakcheck(ctx)
            _release_rollout(ctx)
        del ctx
    _mark("diffusion_peak")
    xyz = xyz.contiguous()
    spread = _rank_spread_A(C, xyz)
    if spread > RANK_SPREAD_REFUSE_A:
        raise XfoldTPRefused(
            f"diffusion.positions: the atom positions on different GPUs differ by {spread:.3g} A (limit: "
            f"{RANK_SPREAD_REFUSE_A} A), which is more than rounding can explain"
        )
    # Use rank 0's samples on every rank so the heads see the same structure.
    xyz = C["DF"].sync_replicated(xyz.contiguous(), "diffusion.positions", mode=_positions_sync_mode())
    return xyz


class ConsumeOnce(dict):
    def __init__(self, src):
        super().__init__(src)
        self._src = src
        self.freed = 0

    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            raise KeyError(f"prev[{k!r}] read twice under prev_free (the reference was released on the first read)")
        v = dict.pop(self, k)
        self._src.pop(k, None)
        self.freed += 1
        return v


def assert_params_replicated(model) -> str:
    """Check that model parameters match on every rank, via an fp64 checksum."""
    from opt_core.mem.rowpair import bcast

    n, tot, cnt = 0, torch.zeros((), dtype=torch.float64), 0
    for t in list(model.parameters()) + list(model.buffers()):
        tot = tot + t.detach().to(dtype=torch.float64).sum().cpu()
        cnt += int(t.numel())
        n += 1
    bcast.assert_replicated(
        {"param_checksum": torch.stack([tot, torch.tensor(float(cnt), dtype=torch.float64)])}, "params@install"
    )
    return f"ok:{n}"


def assert_features_replicated(batch) -> str:
    from opt_core.mem.rowpair import bcast

    leaves = {k: v for k, v in dict(batch).items() if torch.is_tensor(v)}
    bcast.assert_replicated(leaves, "features@S1")
    return "ok:%d" % len(leaves)


def assert_rng_replicated(torch_mod) -> str:
    from opt_core.mem.rowpair import dist as D

    D.allreduce_checksum(torch_mod.get_rng_state(), "rng_state@trunk.cpu")
    if torch_mod.cuda.is_available():
        D.allreduce_checksum(torch_mod.cuda.get_rng_state(), "rng_state@trunk.cuda")
    return "ok"


def barrier():
    from opt_core.mem.rowpair import dist as D

    if D.is_dist():
        D.barrier()


BOUNDARY_SYNC = "barrier"


def stage_boundary(name: str):
    """Synchronize devices and wait for all ranks at a stage boundary."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    barrier()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    st = STATE["stats"]
    st["boundary_sync"] = BOUNDARY_SYNC
    st["boundaries"] = list(st.get("boundaries") or []) + [str(name)]
    return BOUNDARY_SYNC


def gather_peaks(value: Optional[float] = None) -> dict:
    """Gather {rank: peak GiB} over all ranks.

    This is a collective, so every rank must call it.
    """
    from opt_core.mem.rowpair import evidence as EV

    if value is None:
        return EV.gather_peaks()
    C = STATE["C"] if "C" in STATE else _core()
    if not C["D"].is_dist():
        return {0: float(value)}
    P, r = C["D"].world()
    return {int(rr): float(g) for rr, g in C["D"].comm().allgather_obj((r, float(value)))}


def census() -> dict:
    out = dict(STATE["stats"])
    out["xfold_replicated"] = (
        "single,target_feat,msa,token_features,atoms,diffusion_positions,triangle_bias[N,N,4],conf_full_matrices_rank0"
    )
    return out
