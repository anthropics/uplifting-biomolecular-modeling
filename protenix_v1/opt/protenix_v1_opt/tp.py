# Parts are from Protenix's diffusion.py, sample_confidence.py, pairformer.py and other files.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): splits the pair representation by
# rows across several GPUs.
"""Row-sharded tensor-parallel Protenix inference for `--mode big` with `--n_gpu` above 1.

The pair representation z [N, N, c_z] stays sharded by rows, so no rank holds the full tensor.

Stages handled here follow protenix/model/protenix.py `get_pairformer_output` / `main_inference_loop`:
    Relative positions, as in RelativePositionEncoding.generate_relp and embedders.py:150-201.
    Pair initialization, as in protenix.py:209-228.
    Recycling, as in protenix.py:230, :246.
    Template embedding, as in pairformer.py:982-1098.
    MSA module, as in pairformer.py's MSAModule(z) (:809-917).
    Pairformer, as in PairformerStack(s, z).
    Contact probabilities, as in head.py:44-56.
    Confidence, as in ConfidenceHead (confidence.py:133-348).
    Diffusion conditioning, as in DiffusionConditioning.prepare_cache (diffusion.py:86-107).
    Token-pair windows, as in AtomAttentionEncoder.prepare_cache.
    Diffusion blocks, as in DiffusionTransformer.
    Summary, as in compute_full_data_and_summary (sample_confidence.py:811).

Above `PROTENIX_V1_TP_MC_DROPOUT_FULL_MAX` tokens, MC dropout masks come from per-rank generators
and differ from upstream's.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional, Tuple

from . import _relp as RL

try:  # Optional instrumentation.
    from opt_core.mem.rowpair import census as CENSUS
except ImportError:
    CENSUS = None

ALIGN_ENV = "ROWPAIR_CHUNK_ALIGN"
MSA_M_ENV = "PROTENIX_V1_TP_MSA_M"  # MSA representation layout: token_sharded (default) or replicated.
MSA_M_LAYOUTS = ("token_sharded", "replicated")
MC_DROPOUT_FULL_MAX_ENV = "PROTENIX_V1_TP_MC_DROPOUT_FULL_MAX"
MC_DROPOUT_FULL_MAX_DEFAULT = 2048
MC_DROPOUT_FORMS = ("stock_mask", "rank_streams")
TRIMUL_INPLACE_CHUNK = 256  # Matches triangular.py:476 `_inplace_chunk_size=256` for in-place triangle multiplication.
CONF_FINISH_ENV = "PROTENIX_V1_TP_CONF_FINISH"
BAND_W_ENV = "ROWPAIR_DIFF_BAND_W"

STATE: Dict[str, object] = {
    "P": 1,
    "rank": 0,
    "kernel": "torch",
    "chunk": 128,
    "installed": False,
    "undo": [],
    "contact_rows": {},
    "model": None,
}
COUNTS: Dict[str, int] = {
    k: 0
    for k in (
        "items", "trunk_inits", "recycles", "template_calls", "template_rows", "msa_blocks_rows",
        "opm_rows", "pwa_calls", "pairstack_calls", "pair_blocks", "gathers_in_trunk", "distogram_rows",
        "conf_samples", "conf_rows", "zcond_rows", "band_calls", "dit_blocks", "dit_calls", "summaries",
        "weights_guard", "mc_dropout_items", "msa_host_calls", "dit_sdpa", "dit_stock_attn",
        "dit_rows_attn", "dit_rollouts", "dit_bias_computes",
    )
}
REPLICATED: Dict[str, int] = {}
PARKS: Dict[str, dict] = {}
SYNC = {"mode": "bcast", "det": False, "source": "default"}


TP_TRIMUL_KERNELS = "fpf_v4"
TP_TRIATT_CORE = "tier:big"
_TPX: Dict[str, object] = {}


def tp_kernels() -> Dict[str, object]:
    """Return the available row-sharded kernels, and the reason if they are missing."""
    if _TPX:
        return _TPX
    want_trimul, want_triatt = TP_TRIMUL_KERNELS != "torch", TP_TRIATT_CORE is not None
    RF = RA_core = None
    reason = None
    if want_trimul or want_triatt:
        try:
            import opt_core

            ver = str(getattr(opt_core, "__version__", "?"))
            if want_trimul:
                from opt_core.mem.rowpair import trimul_fused as RF  # noqa: N812
            if want_triatt:
                from opt_core.mem.rowpair import triatt as _RA

                RA_core = _RA.attention_core
        except (ImportError, AttributeError) as e:
            RF = RA_core = None
            reason = "core_%s_lacks_row_kernels" % ver
            _note_once(
                "tp_kernels",
                f"row-sharded fused kernels not found in the installed opt_core ({e}). Falling back to the torch "
                "contraction for triangle multiplication and to the --triatt_kernel kernel in the original module "
                f"for triangle attention (requested trimul={TP_TRIMUL_KERNELS!r} triatt_core={TP_TRIATT_CORE!r})",
            )
    _TPX.update(
        RF=RF,
        RA_core=RA_core,
        reason=reason,
        trimul_word=("rowpair_fpf_v4" if RF is not None else "rowpair_torch"),
        triatt_word=(TP_TRIATT_CORE if RA_core is not None else None),
    )
    return _TPX


def emit_tp_kernel_lines() -> List[str]:
    """Log and return a status line for each row-sharded kernel in use."""
    out: List[str] = []
    if not _TPX:
        return out
    from . import report as R

    tag = R.PREFIX.strip("[]")
    if _TPX.get("RF") is not None:
        out.append(_TPX["RF"].emit_line(tag))
    if _TPX.get("RA_core") is not None:
        from opt_core.mem.rowpair import triatt as _RA

        out.append(_RA.emit_core_line(tag))
    return out


def sync(t, name: str):
    """Broadcast rank 0's copy of a replicated tensor, or in `guard` mode check that ranks agree.

    Replicated kernels may not be bit-reproducible, so copies can diverge.
    """
    return C("DF").sync_replicated(t.contiguous(), name, mode=SYNC["mode"])


def synced_denoiser(fn, state_kw: str = "r_noisy"):
    """Wrap a denoiser so its input state and output are synced across ranks."""

    def call(*a, **kw):
        if state_kw in kw:
            kw[state_kw] = sync(kw[state_kw], "diffusion_state")
        else:
            a = (a[0], sync(a[1], "diffusion_state")) + tuple(a[2:])
        return sync(fn(*a, **kw), "diffusion_update")

    call.__wrapped__ = getattr(fn, "__wrapped__", fn)
    return call


class TPRefused(RuntimeError):
    """A condition that the row-sharded path does not support."""


def _refuse(what: str):
    raise TPRefused(f"rowpair tp: {what}")


_NOTED: set = set()


def _note_once(key: str, text: str) -> None:
    if key in _NOTED:
        return
    _NOTED.add(key)
    from . import report as R

    R.log(R.note_line(text))


def _mark(stage: str) -> None:
    if CENSUS is not None:
        CENSUS.mark(stage)


class PairShard(object):
    """This rank's rows `t` [R, N, C] of the pair representation, with its layout."""

    __slots__ = ("t", "layout", "plan", "contact")

    def __init__(self, t, layout):
        self.t, self.layout, self.plan, self.contact = t, layout, None, None

    @property
    def shape(self):
        return tuple(self.t.shape)

    @property
    def dtype(self):
        return self.t.dtype

    def clone(self):
        return PairShard(self.t.clone(), self.layout)

    def rows_source(self):
        """Return the host copy of the rows if offloaded, else `t`."""
        return self.plan.source() if self.plan is not None else self.t

    def float_rows(self):
        import torch

        return self.t if self.t.dtype == torch.float32 else self.t.to(torch.float32)


class RelpRows(object):
    """Relative position features built per row block, avoiding the full [N, N, 139] tensor."""

    __slots__ = ("rpe", "feats", "N", "width")

    def __init__(self, rpe, feats):
        self.rpe, self.feats = rpe, feats
        self.N = int(feats["asym_id"].shape[-1])
        self.width = RL.relp_width(rpe)

    def rows(self, g0: int, g1: int):
        import torch

        asym = self.feats["asym_id"]
        out = torch.empty(
            tuple(asym.shape[:-1]) + (int(g1) - int(g0), self.N, self.width), dtype=torch.float32, device=asym.device
        )
        RL.relp_rows_into(self.rpe, self.feats, int(g0), int(g1), out)
        return out


def _core():
    from opt_core.mem.rowpair import (
        dist as D,
        shard as SH,
        trunk as TK,
        pairstack as PS,
        trimul as TM,
        triatt as TA,
        transition as TR,
    )  # noqa: E401
    from opt_core.mem.rowpair import (
        msa as MS,
        msa_host as MH,
        template as TE,
        heads as HD,
        confidence as CF,
        diffusion as DF,
        evidence as EV,
        bcast as BC,
    )  # noqa: E401

    return dict(D=D, SH=SH, TK=TK, PS=PS, TM=TM, TA=TA, TR=TR, MS=MS, MH=MH, TE=TE, HD=HD, CF=CF, DF=DF, EV=EV, BC=BC)


_C: Dict[str, object] = {}


def C(name: str):
    if not _C:
        _C.update(_core())
    return _C[name]


def choose_align(N: int, P: int, chunk: int) -> int:
    """Return the row alignment `a`, halving `chunk` until a * P <= N.

    Raise if `a` would fall below 4, since triangle attention query blocks must be multiples of 4.
    """
    a = int(chunk)
    while a >= 4:
        if a * P <= N:
            return a
        a //= 2
    _refuse(f"N={N} tokens cannot be row-sharded over P={P} ranks (needs N >= {4 * P}): run --n_gpu 1")


def world() -> Tuple[int, int]:
    P, rank = C("D").world()
    return int(P), int(rank)


def layout_for(N: int):
    D = C("D")
    P, rank = world()
    if P <= 1:
        _refuse("row-sharded layout requires n_gpu > 1")
    align = choose_align(N, P, int(STATE["chunk"]))
    os.environ[ALIGN_ENV] = str(align)
    lay = D.Layout.checked(N, P, rank, B=align, lever="rowpair", align=align)
    D.require_sharded(lay, "protenix_v1 tp.layout_for")
    C("EV").record_schedule(
        tp_align=align, tp_layout=f"N={N},P={P},bounds={';'.join(f'{a}-{b}' for a, b in lay.bounds)}"
    )
    STATE["layout"] = lay
    return lay


def _record_replicated(**named) -> None:
    for k, t in named.items():
        if t is not None and hasattr(t, "numel"):
            REPLICATED[k] = int(t.numel()) * int(t.element_size())
    C("EV").record_schedule(tp_replicated=",".join(f"{k}:{v}" for k, v in sorted(REPLICATED.items())))


def _record_park(rec) -> None:
    if not rec:
        return
    PARKS[str(rec.get("name") or "shard")] = dict(rec)


def trimul_fns(mod):
    """Build TriMulFns for a TriangleMultiplicativeUpdate.

    Follows triangular/triangular.py forward.
    """
    import torch

    TM = C("TM")

    def proj(z_blk, mask_blk, is_a):
        x = mod.layer_norm_in(z_blk)
        g, p = (mod.linear_a_g, mod.linear_a_p) if is_a else (mod.linear_b_g, mod.linear_b_p)
        out = mask_blk
        out = out * torch.sigmoid(g(x))
        out = out * p(x)
        return out.to(z_blk.dtype)  # Cast to z's dtype so every rank sends the same number of bytes.

    def out(x):
        return mod.linear_z(mod.layer_norm_out(x))

    def gate(z_blk):
        return torch.sigmoid(mod.linear_g(mod.layer_norm_in(z_blk)))

    fns = TM.TriMulFns(proj, out, gate, int(mod.linear_a_p.weight.shape[0]))
    RF = tp_kernels()["RF"]
    if RF is None:
        return fns
    return RF.fused_trimul_fns(
        trimul_weights(mod), fns, eps=float(getattr(mod.layer_norm_in, "eps", 1e-5)), cells=None, ledger=None
    )


def trimul_weights(mod) -> Dict[str, object]:
    """Map a TriangleMultiplicativeUpdate's weights to opt_core's TriMul names."""
    return dict(
        ln_in_w=mod.layer_norm_in.weight,
        ln_in_b=mod.layer_norm_in.bias,
        w_ag=mod.linear_a_g.weight,
        w_ap=mod.linear_a_p.weight,
        w_bg=mod.linear_b_g.weight,
        w_bp=mod.linear_b_p.weight,
        ln_out_w=mod.layer_norm_out.weight,
        ln_out_b=mod.layer_norm_out.bias,
        w_o=mod.linear_z.weight,
        w_og=mod.linear_g.weight,
    )


def _tb_operand(tb_full):
    """Convert gathered bias [N, N, H] to upstream's `triangle_bias` [1, H, N, N]."""
    return tb_full.permute(2, 0, 1).unsqueeze(0)


def triatt_fns(mod, kernel: str):
    """Build TriAttFns for a Protenix TriangleAttention."""
    TA = C("TA")
    core = triatt_core(mod, kernel)

    def attend(x_rows, mask_rows, tb_full, _ii):
        m = mask_rows if mask_rows is not None else x_rows.new_ones(x_rows.shape[:-1])
        mask_bias = (mod.inf * (m - 1))[..., :, None, None, :]  # [rows, 1, 1, N]
        # Leave short inputs to upstream's layers.Attention.forward, which switches to torch.
        if core is None or int(x_rows.shape[-2]) <= SMALL_Q:
            return mod.mha(q_x=x_rows, kv_x=x_rows, biases=[mask_bias, _tb_operand(tb_full)], triangle_attention=kernel)
        return attend_rows_core(mod.mha, core, x_rows, mask_bias, _tb_operand(tb_full))

    return TA.TriAttFns(mod.layer_norm, mod.linear, attend)


SMALL_Q = 16  # Query length at or below which protenix layers.Attention.forward uses torch.


def stock_attention_core(mha, kernel: str):
    """Return upstream's attention kernel as opt_core's fallback `stock(q, k, v, biases)`.

    This reproduces layers.Attention.forward's own dispatch after `_prep_qkv`. Pass `q` unscaled.
    """
    import math
    from protenix.model.triangular import layers as LY

    root = math.sqrt(mha.c_hidden)
    # The kernels return 4-D or 5-D tensors, so reshape to match q.
    if kernel == "cuequivariance":

        def stock(q, k, v, biases):
            return LY.cuequivariance_triangular_attn(
                q[0], k[0], v[0], biases[1][0].float(), (biases[0][0] == 0).bool(), 1.0 / root
            ).reshape(q.shape)
    elif kernel == "torch":

        def stock(q, k, v, biases):
            # Scale q by division to match upstream's `_prep_qkv`.
            return LY._attention(q[0] / root, k[0], v[0], [b[0] for b in biases]).reshape(q.shape)
    else:
        raise C("D").RowpairRefused(
            f"triangle attention on rows: --triatt_kernel {kernel!r} not supported, expected torch or cuequivariance"
        )
    return stock


def triatt_core(mod, kernel: str):
    """Return opt_core's row-block attention for this module, or None to use upstream's."""
    make = tp_kernels()["RA_core"]
    if make is None:
        return None
    # After an error, rather than a refusal, go straight to the fallback, since each new core would try again.
    failed = C("EV").schedule().get("triatt_core_tier_off", "").partition(":")[0].endswith("Error")
    return make(
        stock_attention_core(mod.mha, kernel),
        kernel="flash_triattn" if failed else str(TP_TRIATT_CORE),
        min_tokens=0,
        ledger=None,
        scale=None,
        layout="bnhsd",
        mask_from="bias0",
        tri_bias="bias1",
    )


def attend_rows_core(mha, core, x_rows, mask_bias, tb):
    """Run layers.Attention.forward's statements with `core` in place of upstream's kernel.

    `q` stays unscaled because `core` or its fallback applies the scale.
    """
    q, k, v = mha._prep_qkv(x_rows, x_rows, apply_scale=False)  # [rows, H, N, D] each
    o = core(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), [mask_bias.unsqueeze(0), tb.unsqueeze(0)])
    o = o.squeeze(0).transpose(-2, -3)  # [rows, N, H, D]
    return mha._wrap_up(o, x_rows)


def apb_fn(apb):
    """Build the pair-biased attention update for the single representation.

    Follows AttentionPairBias with has_s=False, pairformer.py:218.
    """
    from protenix.model.utils import permute_final_dims

    TR = C("TR")

    def attn_fn(s_q, s_all, z_rows):
        a_q = apb.layernorm_a(s_q)
        a_kv = apb.layernorm_a(s_all)
        bias = permute_final_dims(apb.linear_nobias_z(apb.layernorm_z(z_rows)), [2, 0, 1])  # [H, rows, N]
        while bias.dim() < a_q.dim() + 1:  # Add the leading batch dims that upstream expects.
            bias = bias.unsqueeze(0)
        return apb.attention(q_x=a_q, kv_x=a_kv, attn_bias=bias)

    def apb_update(s, z_loc, lay):
        return s + TR.apb_local_queries(attn_fn, s, z_loc, lay, gather=True)

    return apb_update


def pair_block_fns(blk, kernel: str, chunk: int):
    """Build PairBlockFns for one PairformerBlock (pairformer.py:103-224)."""
    PS = C("PS")
    has_s = bool(getattr(blk, "c_s", 0)) and blk.c_s > 0
    return PS.bind(
        trimul_out=trimul_fns(blk.tri_mul_out),
        trimul_in=trimul_fns(blk.tri_mul_in),
        triatt_start=triatt_fns(blk.tri_att_start, kernel),
        triatt_end=triatt_fns(blk.tri_att_end, kernel),
        transition=lambda x_rows, _mask_u: blk.pair_transition(x_rows),
        chunk=int(chunk),
        apb=apb_fn(blk.attention_pair_bias) if has_s else None,
        single_transition=(lambda s: s + blk.single_transition(s)) if has_s else None,
        trimul_kw={"inplace_chunk": TRIMUL_INPLACE_CHUNK},
    )


def pair_stack_tp(stack, s, z_loc, lay, kernel: str, chunk: int, what: str):
    """Run PairformerStack.forward on pre-sharded rows and return (s, z_loc)."""
    PS = C("PS")
    blocks = [pair_block_fns(b, kernel, chunk) for b in stack.blocks]
    COUNTS["pairstack_calls"] += 1
    COUNTS["pair_blocks"] += len(blocks)
    z_loc, s = PS.pair_stack_(blocks, z_loc, None, lay, s=s, transition_mask=False)
    return s, z_loc


CONSTRAINT_KINDS = ("pocket", "contact", "contact_atom", "substructure")


def constraint_embedders_enabled(source) -> List[str]:
    """Return the enabled sub-embedders of a ConstraintEmbedder or run config."""
    out = []
    for kind in CONSTRAINT_KINDS:
        cfg = None
        if source is not None and hasattr(source, f"{kind}_embedder_config"):
            cfg = getattr(source, f"{kind}_embedder_config")
        elif source is not None:
            try:
                cfg = source.model.constraint_embedder[f"{kind}_embedder"]
            except (AttributeError, KeyError, TypeError):
                cfg = None
        try:
            on = bool(cfg.get("enable", False)) if cfg is not None else False
        except AttributeError:
            on = bool(getattr(cfg, "enable", False))
        if on:
            out.append(kind)
    return out


def _check_trunk_inputs(model, feats, s_inputs, mc_dropout: bool) -> None:
    import torch

    if model.training:
        _refuse("training mode not supported, inference only")
    enabled = constraint_embedders_enabled(getattr(model, "constraint_embedder", None))
    if enabled and "constraint_feature" in feats:
        _refuse(
            f"tp_constraint_unsupported: constraint embedders {','.join(enabled)} are enabled and constraint_feature "
            "is present, which is not supported with n_gpu > 1. Use --n_gpu 1"
        )
    if s_inputs.dim() != 2:
        _refuse(
            f"s_inputs has shape {tuple(s_inputs.shape)}, but n_gpu > 1 supports one input per call with no batch "
            "dimension. Run the inputs separately or use --n_gpu 1"
        )
    if torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.float16:
        _note_once("fp16", "fp16 autocast with n_gpu > 1 is not verified, only bf16 and fp32 are. Continuing in fp16")
    if not isinstance(feats.get("relp"), RelpRows):
        _refuse(
            "input_feature_dict['relp'] is not a RelpRows: the tensor-parallel generate_relp patch is not installed"
        )


def msa_m_layout(environ=None) -> str:
    env = os.environ if environ is None else environ
    v = (env.get(MSA_M_ENV) or "token_sharded").strip()
    if v not in MSA_M_LAYOUTS:
        _refuse(f"invalid {MSA_M_ENV}={v!r}, expected one of {'|'.join(MSA_M_LAYOUTS)}")
    return v


def mc_dropout_full_max(environ=None) -> int:
    env = os.environ if environ is None else environ
    v = (env.get(MC_DROPOUT_FULL_MAX_ENV) or "").strip()
    if not v:
        return MC_DROPOUT_FULL_MAX_DEFAULT
    try:
        n = int(v)
    except ValueError:
        n = -1
    if n < 0:
        _refuse(f"invalid {MC_DROPOUT_FULL_MAX_ENV}={v!r}, expected a non-negative token count")
    return n


def mc_dropout_form(N: int, environ=None) -> str:
    return "stock_mask" if int(N) <= mc_dropout_full_max(environ) else "rank_streams"


def make_mc_dropout_rows(lay, p: float, device, form: str):
    """Return a dropout function for the recycling update on this rank's rows, as in protenix.py:240-245.

    Call it on consecutive row blocks. `stock_mask` reproduces upstream's mask and RNG state, and
    `rank_streams` does not.

    `stock_mask` draws the mask with `torch.native_dropout` and applies it with upstream's
    arithmetic (fp32: x · mask · 1/(1−p) -> dtype).
    """
    import torch

    p = float(p)
    scale = 1.0 / (1.0 - p)
    if form == "stock_mask":
        cur = {"g": int(lay.r0), "mask": None}

        def drop_stock(upd):
            if cur["mask"] is None:  # Draw upstream's mask for the full [N, N, C] tensor once per cycle.
                plane = torch.empty((int(lay.N), int(lay.N), int(upd.shape[-1])), dtype=upd.dtype, device=upd.device)
                # The mask depends on `plane`'s size, dtype and device, not its values.
                _out, cur["mask"] = torch.native_dropout(plane, p, True)
                del _out, plane
            g0 = int(cur["g"])
            g1 = g0 + int(upd.shape[-3])
            out = (upd.float() * cur["mask"][g0:g1].to(torch.float32) * scale).to(upd.dtype)
            if g1 >= int(lay.r1):
                cur["g"], cur["mask"] = int(lay.r0), None
            else:
                cur["g"] = g1
            return out

        return drop_stock
    if form != "rank_streams":
        _refuse(f"invalid MC dropout form {form!r}, expected one of {'|'.join(MC_DROPOUT_FORMS)}")
    gen = torch.Generator(device=device)  # Per-rank generator that leaves the global generator untouched.
    gen.manual_seed((int(torch.initial_seed()) * 1000003 + 7919 * (int(lay.rank) + 1)) % (2**63))

    def drop_streams(upd):  # Rank-local replacement for F.dropout(upd, p) using a private generator.
        keep = torch.rand(upd.shape, generator=gen, device=upd.device, dtype=torch.float32) >= p
        return upd * keep.to(upd.dtype) * scale

    return drop_streams


def msa_module_tp(msa, feats, z_loc, s_inputs, lay, kernel: str, chunk: int):
    """Run MSAModule.forward (pairformer.py:809-917) with z sharded by rows."""
    import torch
    from protenix.model.modules.pairformer import sample_msa_feature_dict_random_without_replacement

    MS, MH, PS, TK, SH, EV = C("MS"), C("MH"), C("PS"), C("TK"), C("SH"), C("EV")
    if msa.n_blocks < 1:
        return z_loc
    N = int(z_loc.shape[-2])
    hm = None
    md = MH.host_mode()
    if md is not None:  # The raw MSA features are in host memory, not in `feats`.
        host = host_inputs()
        hm = host.get("msa")
        if hm is None or host.get("N") != N:
            _refuse(
                f"msa_host {md}: no host-side MSA record for this input on rank {lay.rank} (got "
                f"N={host.get('N')}, expected N={N}). The raw MSA features were removed from the input at entry, "
                "so the MSA module cannot run without them"
            )
        if hm.get("absent"):
            EV.record_schedule(msa_raw=f"absent:{md}")
            return z_loc
    elif "msa" not in feats or feats["msa"].dim() < 2:
        return z_loc
    layout_word = msa_m_layout()
    tok = layout_word == "token_sharded"
    r0, r1 = (lay.r0, lay.r1) if tok else (0, N)
    sample_kw = dict(
        cutoff=msa.msa_configs["test_cutoff"],
        lower_bound=msa.msa_configs["test_lowerb"],
        strategy=msa.msa_configs["strategy"],
    )
    if hm is None:
        msa_feat = sample_msa_feature_dict_random_without_replacement(
            feat_dict=feats, dim_dict={feat_name: -2 for feat_name in msa.input_feature}, **sample_kw
        )
        for name in sorted(msa.input_feature):  # Sync the sampled MSA features across ranks before slicing.
            if name in msa_feat and hasattr(msa_feat[name], "dim"):
                msa_feat[name] = sync(msa_feat[name], f"msa.sample.{name}")
        _record_replicated(msa_raw=feats["msa"])
        EV.record_schedule(msa_raw="device")
    else:
        dev = s_inputs.device
        S_msa = int(hm["n_rows"])
        # Draw row indices on the compute device, as upstream does, then copy only those MSA rows.
        stand_in = {"msa": torch.arange(S_msa, device=dev).unsqueeze(-1)}
        idx = sample_msa_feature_dict_random_without_replacement(feat_dict=stand_in, dim_dict={"msa": -2}, **sample_kw)[
            "msa"
        ].reshape(-1)
        idx = sync(idx, "msa.sample.index")
        k_sel = int(idx.numel())
        msa_feat = {}
        for name in msa.input_feature:
            shape, dtype_word = hm["meta"][name]
            ht = hm["parked"].get(name)
            if ht is None and not (hm["mode"] == "rank0" and lay.rank != 0):
                _refuse(f"msa_host {hm['mode']}: rank {lay.rank} has no host copy of {name!r}")
            rows = MH.rows_to_device(
                (lambda _ht=ht: _ht.rows_to(idx, dev)),
                shape=tuple(shape[:-2]) + (k_sel, int(shape[-1])),
                dtype=getattr(torch, dtype_word),
                device=dev,
                mode=hm["mode"],
                name=f"msa_rows.{name}",
            )
            msa_feat[name] = rows
            COUNTS["msa_host_calls"] += 1
        REPLICATED["msa_raw"] = f"host:{sum(h.nbytes for h in hm['parked'].values())}" if hm["parked"] else "rank0"
        EV.record_schedule(msa_raw=f"host:{hm['mode']}", msa_sample_rows=k_sel)
    if tok:
        msa_feat = {
            name: (t[..., r0:r1] if t.dim() == 2 else t[..., r0:r1, :]) if name in msa.input_feature else t
            for name, t in msa_feat.items()
        }
    if N > 2000:
        msa_feat["msa"] = msa.one_hot_fp32(msa_feat["msa"], num_classes=msa.input_feature["msa"])
    else:
        msa_feat["msa"] = torch.nn.functional.one_hot(msa_feat["msa"], num_classes=msa.input_feature["msa"])
    target_shape = msa_feat["msa"].shape[:-1]
    msa_sample = torch.cat([msa_feat[name].reshape(*target_shape, d) for name, d in msa.input_feature.items()], dim=-1)
    del msa_feat
    m = msa.linear_no_bias_m(msa_sample)
    del msa_sample
    m = m + msa.linear_no_bias_s(s_inputs[r0:r1] if tok else s_inputs)
    if tok:
        REPLICATED.pop("msa_m", None)
        EV.record_schedule(msa_m="token_sharded", msa_m_shard_bytes=int(m.numel()) * m.element_size())
    else:
        _record_replicated(msa_m=m)
        EV.record_schedule(msa_m="replicated")
    S_ = int(m.shape[-3])
    for i, blk in enumerate(msa.blocks):
        # Outer product mean, added into the z shard in place (pairformer.py:660; triangular/layers.py:724-765).
        opm = blk.outer_product_mean_msa
        ln = opm.layer_norm(m)
        a = opm.linear_1(ln)
        b = opm.linear_2(ln)
        del ln
        a = a.transpose(-2, -3)
        b = b.transpose(-2, -3)
        if tok:
            b = SH.unshard_rows(b.contiguous(), lay, dim=0).contiguous()
            EV.record_schedule(opm_b_gather_bytes=int(b.numel()) * b.element_size())

        def outer_fn(a_blk, b_all, _opm=opm, _S=S_):
            outer = torch.einsum("...bac,...dae->...bdce", a_blk, b_all)
            outer = outer.reshape(outer.shape[:-2] + (-1,))
            outer = _opm.linear_out(outer)
            return outer / (_opm.eps + float(_S))

        MS.opm_rows_budgeted(
            a,
            b,
            lay,
            outer_fn,
            rows=None,
            C_z=int(z_loc.shape[-1]),
            out=z_loc,
            add=True,
            align=lay.align if getattr(lay, "align", None) else None,
            row_dim=0,
            a_local=tok,
        )
        del a, b
        COUNTS["opm_rows"] += 1
        if not blk.is_last_block:
            # Pair-weighted averaging and transition, following upstream (pairformer.py:547-573
            # chunk loop, :385-422 statements).
            st = blk.msa_stack
            pwa = st.msa_pair_weighted_averaging
            H, c = int(pwa.n_heads), int(pwa.c)
            # `bias_loc` is [H, R, N].
            bias_loc = MS.pwa_bias_rows(
                lambda z_rows, g0, g1: pwa.linear_no_bias_z(pwa.layernorm_z(z_rows)).permute(2, 0, 1), z_loc, lay
            )

            def values_fn(m_chunk):
                m_ln = pwa.layernorm_m(m_chunk)
                v = pwa.linear_no_bias_mv(m_ln).reshape(*m_ln.shape[:-1], H, c)
                g = torch.sigmoid(pwa.linear_no_bias_mg(m_ln)).reshape(*m_ln.shape[:-1], H, c)
                return (v, g)

            def attend_fn(w, state, g0, g1):
                v, g = state
                wv = torch.einsum("hij,mjhc->mihc", w, v)
                o = g[:, g0:g1] * wv
                return o.reshape(*o.shape[:-2], H * c)

            # Matches upstream's Softmax(dim=-2), whose input has the head dimension last.
            softmax_fn = lambda x: torch.softmax(x, dim=-1)  # noqa: E731
            chunk_size = st.msa_chunk_size or S_
            for s0 in range(0, S_, chunk_size):
                s1 = min(S_, s0 + chunk_size)
                upd = MS.pwa_rows(
                    m[s0:s1],
                    bias_loc,
                    lay,
                    values_fn=values_fn,
                    attend_fn=attend_fn,
                    out_fn=pwa.linear_no_bias_out,
                    softmax_fn=softmax_fn,
                    s_chunk=None,
                    m_layout=layout_word,
                )
                m[s0:s1] += upd
                del upd
                m[s0:s1] += MS.msa_transition_rows(
                    lambda mm, t0, t1: st.transition_m(mm),
                    m[s0:s1],
                    lay,
                    shard_tokens=tok,
                    token_dim=-2,
                    m_layout=layout_word,
                )
            del bias_loc
            COUNTS["pwa_calls"] += 1
        # Pair block on local rows (pairformer.py:667).
        fns = pair_block_fns(blk.pair_stack, kernel, chunk)
        z_loc, _ = PS.pair_block_(fns, z_loc, None, lay, s=None, transition_mask=False, census=(i == 0))
        COUNTS["msa_blocks_rows"] += 1
        COUNTS["pair_blocks"] += 1
        if N > 2000:
            torch.cuda.empty_cache() if z_loc.is_cuda else None
    del m
    return z_loc


def template_tp(te, feats, z_loc, lay, kernel: str, chunk: int):
    """Run TemplateEmbedder.forward (pairformer.py:982-1098) with z sharded by rows."""
    import torch
    import torch.nn.functional as F
    from protenix.model.modules.pairformer import STD_RESIDUES_WITH_GAP  # noqa: F401

    TE, TK = C("TE"), C("TK")
    if te.n_blocks < 1 or "template_aatype" not in feats:
        return z_loc
    n_templ = int(feats["template_aatype"].shape[0])
    N = lay.N
    r0 = lay.r0
    all_keys = (
        "template_distogram",
        "template_pseudo_beta_mask",
        "template_unit_vector",
        "template_backbone_frame_mask",
    )
    host = host_inputs()
    if host.get("N") == N and "template_rows" in host:
        rows = host["template_rows"]
        pair_keys = tuple(rows.keys())
    else:
        pair_keys = tuple(k for k in all_keys if feats[k].dim() >= 3)
        if "_tp_template_rows" not in feats:
            dense = {k: (feats[k] if feats[k].dim() == 4 else feats[k].unsqueeze(-1)) for k in pair_keys}
            sl = TE.slice_template_inputs_to_rows(dense, lay, pair_keys)
            feats["_tp_template_rows"] = {k: (sl[k] if feats[k].dim() == 4 else sl[k].squeeze(-1)) for k in pair_keys}
            del dense, sl
            COUNTS["template_rows"] += 1
        rows = feats["_tp_template_rows"]
    asym = feats["asym_id"]
    aatype_oh = F.one_hot(feats["template_aatype"], num_classes=len(STD_RESIDUES_WITH_GAP))

    def feat_rows(key, slot, b0, b1, device):
        if key in pair_keys:
            return rows[key][slot][b0:b1].to(device, non_blocking=False)
        return feats[key][slot].to(device)

    def unit_rows_fn(z_rows, slot, gg):
        g0, g1 = gg
        b0, b1 = g0 - r0, g1 - r0
        mc = (asym[g0:g1, None] == asym[None, :]).to(z_rows.dtype)
        pm = z_rows.new_ones(mc.shape)
        dgram = feat_rows("template_distogram", slot, b0, b1, z_rows.device) * mc[..., None] * pm[..., None]
        pbm = feat_rows("template_pseudo_beta_mask", slot, b0, b1, z_rows.device) * mc * pm
        uv = feat_rows("template_unit_vector", slot, b0, b1, z_rows.device) * mc[..., None] * pm[..., None]
        bbm = feat_rows("template_backbone_frame_mask", slot, b0, b1, z_rows.device) * mc * pm
        aa = aatype_oh[slot]
        at = torch.concat(
            [
                dgram,
                pbm.unsqueeze(-1),
                aa[None, :, :].expand(g1 - g0, -1, -1),
                aa[g0:g1, None, :].expand(-1, N, -1),
                uv,
                bbm.unsqueeze(-1),
            ],
            dim=-1,
        )
        v = te.linear_no_bias_z(te.layernorm_z(z_rows)) + te.linear_no_bias_a(at)
        return v.unsqueeze(0)

    def pair_stack_fn(u, _mask_loc):
        u2 = u[0]
        _, u2 = pair_stack_tp(te.pairformer_stack, None, u2.contiguous(), lay, kernel, chunk, "template")
        return te.layernorm_v(u2).unsqueeze(0)

    def finish_fn(t):
        u = 0
        for k in range(int(t.shape[0])):  # Add templates in index order to match upstream's summation order.
            u = u + t[k]
        u = u / (1e-7 + n_templ)
        return te.linear_no_bias_u(te.relu(u))

    COUNTS["template_calls"] += 1
    return TE.template_embed_rows(
        z_loc,
        lay,
        n_templ=n_templ,
        c_t=int(te.c),
        unit_rows_fn=unit_rows_fn,
        pair_stack_fn=pair_stack_fn,
        finish_fn=finish_fn,
        mask_loc=None,
        slot_groups=None,
        add=True,
    )


def get_pairformer_output_tp(
    self, input_feature_dict, N_cycle, inplace_safe=False, chunk_size=None, mc_dropout=False, mc_dropout_rate=0.4
):
    """Run Protenix.get_pairformer_output (protenix.py:170-303) with row-sharded z.

    Returns (s_inputs, s, PairShard).
    """
    import torch

    TK, EV = C("TK"), C("EV")
    feats = input_feature_dict
    s_inputs = self.input_embedder(feats, inplace_safe=False, chunk_size=chunk_size)
    _check_trunk_inputs(self, feats, s_inputs, mc_dropout)
    _bind_model(self, chunk_size)
    params = getattr(self, "parameters", None)
    if not STATE.get("weights_guarded") and callable(params):  # Check once that the weights match on every rank.
        with torch.no_grad():
            checksum = torch.stack([p.detach().float().sum() for p in params()]).sum().reshape(1)
        TK.guard_replicated(checksum, name="tp_weights_checksum")
        STATE["weights_guarded"] = True
        COUNTS["weights_guard"] += 1
    COUNTS["items"] += 1
    N = int(s_inputs.shape[-2])
    lay = layout_for(N)
    kernel, chunk = str(STATE["kernel"]), int(STATE["chunk"])
    _mark("trunk_entry")
    s_init = self.linear_no_bias_sinit(s_inputs)
    zi1 = self.linear_no_bias_zinit1(s_init)
    zi2 = self.linear_no_bias_zinit2(s_init)
    relp: RelpRows = feats["relp"]
    host = host_inputs()
    bonds = host["token_bonds"] if host.get("N") == N and "token_bonds" in host else feats["token_bonds"]
    _record_replicated(s_inputs=s_inputs)
    REPLICATED["token_bonds"] = (
        f"host:{int(bonds.numel()) * bonds.element_size()}"
        if bonds.device.type == "cpu"
        else int(bonds.numel()) * bonds.element_size()
    )

    def init_rows_fn(g0, g1):
        z = TK.outer_sum_rows(zi1, zi2, g0, g1)
        z = z + self.relative_position_encoding(relp.rows(g0, g1))
        tb = TK.feature_rows(bonds, g0, g1, device=zi1.device, row_dim=-2, non_blocking=False).to(dtype=z.dtype)
        z = z + self.linear_no_bias_token_bond(tb.unsqueeze(-1))
        return z

    mc = bool(
        sync(torch.tensor([int(bool(mc_dropout))], dtype=torch.int64, device=zi1.device), "mc_dropout_decision").item()
    )
    mc_rows = None
    if mc:
        p_drop = float(self.configs.mc_dropout_rate)
        COUNTS["mc_dropout_items"] += 1
        form = mc_dropout_form(int(lay.N))
        mc_rows = make_mc_dropout_rows(lay, p_drop, zi1.device, form)
        EV.record_schedule(tp_mc_dropout=f"{form}(p={p_drop})")
        if form == "rank_streams":
            _note_once(
                "tp_mc_dropout_rank_streams",
                f"tp_mc_dropout=rank_streams(p={p_drop}) at N={int(lay.N)} > "
                f"{MC_DROPOUT_FULL_MAX_ENV}={mc_dropout_full_max()}: each GPU draws its own dropout mask from a "
                "separate generator, so the dropout mask and all later random draws in this process (MSA "
                "sampling, diffusion noise, for this input and the following ones) differ from the original "
                "Protenix for the same seed",
            )

    def recycle_update_fn(z_rows):
        upd = self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z_rows))
        return mc_rows(upd) if mc_rows is not None else upd

    def single_recycle_fn(s, _cycle):
        return s_init + self.linear_no_bias_s(self.layernorm_s(s))

    def template_fn(z_loc, _cycle):
        out = template_tp(self.template_embedder, feats, z_loc, lay, kernel, chunk)
        _mark("after_template")
        return out

    def msa_fn(z_loc, _cycle):
        out = msa_module_tp(self.msa_module, feats, z_loc, s_inputs, lay, kernel, chunk)
        _mark("after_msa")
        return out

    def pairstack_fn(s, z_loc, _cycle):
        s, z_loc = pair_stack_tp(self.pairformer_stack, s, z_loc, lay, kernel, chunk, "trunk")
        _mark("after_pairstack")
        COUNTS["recycles"] += 1
        return s, z_loc

    COUNTS["trunk_inits"] += 1
    if N_cycle < 1:  # Match upstream, which returns zeros when N_cycle < 1.
        feats.pop("_tp_template_rows", None)
        return s_inputs, torch.zeros_like(s_init), PairShard(zi1.new_zeros(lay.r1 - lay.r0, lay.N, zi1.shape[-1]), lay)
    out = TK.run_trunk_sharded(
        lay,
        n_cycles=int(N_cycle),
        init_rows_fn=init_rows_fn,
        init_like=zi1,
        recycle_update_fn=recycle_update_fn,
        s_init=s_init,
        single_recycle_fn=single_recycle_fn,
        template_fn=template_fn,
        msa_fn=msa_fn,
        pairstack_fn=pairstack_fn,
        s_input=s_inputs,
        init_channels=3 * int(zi1.shape[-1]) + relp.width,
        gather="none",
    )
    s, z_loc = out.s, out.z
    _record_park(out.record.get("park"))
    _mark("no_gather")
    feats.pop("_tp_template_rows", None)
    zsh = PairShard(z_loc, lay)
    return s_inputs, s, zsh


def n_conf_passes() -> int:
    model = STATE.get("model")
    try:
        return max(1, int(model.configs.sample_diffusion["N_sample"]))
    except (AttributeError, KeyError, TypeError):
        return 1


def conf_plan(zsh: PairShard, passes: int):
    """Return the trunk shard's ZTrunkPlan for the confidence passes, creating it on first use."""
    if zsh.plan is None:
        zsh.plan = C("HD").ZTrunkPlan(zsh.t, passes=int(passes), name="z_trunk", log=_say_conf)
    elif zsh.plan.passes != int(passes):
        _refuse(
            f"confidence: the trunk shard plan has {zsh.plan.passes} passes, but the confidence head runs {passes} "
            "(N_sample changed after sampling started)"
        )
    return zsh.plan


def _say_conf(msg: str) -> None:
    C("D").comm().log(msg)


def rollout_entry(zsh: PairShard) -> str:
    """Compute contact probabilities if missing, then optionally offload the pair shard to host memory."""
    model = STATE.get("model")
    if model is not None and getattr(model, "distogram_head", None) is not None and zsh.contact is None:
        zsh.contact = distogram_tp(model.distogram_head, zsh)
        STATE["contact_rows"][world()[1]] = zsh.contact
    plan = conf_plan(zsh, n_conf_passes())
    return plan.park_now()


class ContactRows(object):
    """This rank's contact probability rows [R, N] fp32, with their layout."""

    __slots__ = ("rows", "layout")

    def __init__(self, rows, layout):
        self.rows, self.layout = rows, layout


def distogram_tp(head, zsh: PairShard):
    """Compute this rank's contact probability rows, following DistogramHead.forward (head.py:44-56)."""
    import torch
    from protenix.model import sample_confidence as SC

    HD = C("HD")
    lay, z_loc = zsh.layout, zsh.t
    model = STATE.get("model")
    bins = (
        SC.get_bin_params(model.configs.loss.distogram)
        if model is not None
        else {"min_bin": 2.3125, "max_bin": 21.6875, "no_bins": 64}
    )
    R, N = lay.R, lay.N
    out = torch.empty((R, N), dtype=torch.float32, device=z_loc.device)
    dev_type = "cuda" if z_loc.is_cuda else "cpu"
    logits_fn = head_rows_fn(head.linear, z_loc)
    C("EV").record_schedule(disto_gemm=logits_fn.word)
    for i0, i1, logits in HD.sym_logit_rows(logits_fn, z_loc, lay, rows=None, bins=int(head.linear.weight.shape[0])):
        with torch.autocast(device_type=dev_type, enabled=False):
            out[i0:i1] = SC.compute_contact_prob(distogram_logits=logits.to(torch.float32), **bins)
        del logits
        COUNTS["distogram_rows"] += 1
    _mark("distogram")
    return ContactRows(out, lay)


def head_rows_fn(module, z_shard):
    """Wrap a head for pair row blocks, matching the single-GPU arithmetic.

    bf16 and fp16 shards run under autocast in the shard's dtype, even if the caller disabled autocast.
    """
    import torch

    amp = z_shard.dtype if z_shard.dtype in (torch.bfloat16, torch.float16) else None
    w = next((p for p in module.parameters()), None)
    w_dtype = w.dtype if w is not None else z_shard.dtype

    def fn(rows):
        if amp is not None:
            with torch.autocast(device_type="cuda" if rows.is_cuda else "cpu", dtype=amp, enabled=True):
                return module(rows)
        return module(rows if rows.dtype == w_dtype else rows.to(w_dtype))

    fn.word = (
        f"autocast:{str(amp).replace('torch.', '')}"
        if amp is not None
        else str(w_dtype).replace("torch.", "").replace("float32", "fp32")
    )
    return fn


def compute_contact_prob_tp(stock):
    def compute_contact_prob(distogram_logits, *a, **k):
        if isinstance(distogram_logits, ContactRows):
            return distogram_logits
        return stock(distogram_logits, *a, **k)

    compute_contact_prob.__wrapped__ = stock
    return compute_contact_prob


class TPHead(object):
    __slots__ = ("reducers", "chains", "layout")

    def __init__(self, reducers, chains, layout):
        self.reducers, self.chains, self.layout = reducers, chains, layout


def _token_is_ligand(token_asym_id, atom_to_token_idx, atom_is_polymer):
    import torch

    atom_is_ligand = (1 - atom_is_polymer).long()
    til = torch.zeros_like(token_asym_id).long().scatter_add(0, atom_to_token_idx.long(), atom_is_ligand)
    return til > 0


def confidence_tp(
    head,
    input_feature_dict,
    s_inputs,
    s_trunk,
    zsh: PairShard,
    pair_mask,
    x_pred_coords,
    use_embedding=True,
    triangle_multiplicative="torch",
    triangle_attention="torch",
    inplace_safe=False,
    chunk_size=None,
):
    """Run the confidence head on this rank's pair rows.

    Follows ConfidenceHead.forward (confidence.py:133-256) and memory_efficient_forward :258-348.
    Returns (plddt, pae, pde, resolved), where pae and pde are the same TPHead.
    """
    import torch
    from protenix.model.utils import broadcast_token_to_atom, one_hot
    from protenix.model import sample_confidence as SC

    HD, CF, TK, EV = C("HD"), C("CF"), C("TK"), C("EV")
    feats = input_feature_dict
    lay = zsh.layout
    kernel, chunk = str(STATE["kernel"]), int(STATE["chunk"])
    if pair_mask is not None:
        _refuse("confidence pair_mask must be None at inference")
    # Upstream casts inputs to fp32 when autocast is off, so match that here, per row block.
    conf_dtype = torch.float32 if not torch.is_autocast_enabled() else zsh.t.dtype
    r0, r1, R, N = lay.r0, lay.r1, lay.R, lay.N
    dev = zsh.t.device
    dev_type = "cuda" if zsh.t.is_cuda else "cpu"
    s_trunk = head.input_strunk_ln(torch.clamp(s_trunk, min=-512, max=512))
    x_rep_atom_mask = feats["distogram_rep_atom_mask"].bool()
    x_pred_rep_coords = x_pred_coords[..., x_rep_atom_mask, :]
    N_sample = int(x_pred_rep_coords.size(-3))
    s1 = head.linear_no_bias_s1(s_inputs)  # s1 is the column term of z_init = s1[None, :, :] + s2[:, None, :].
    s2 = head.linear_no_bias_s2(s_inputs)

    def zrows_fn(z_blk, g0, g1):
        zi = TK.outer_sum_rows(s2, s1, g0, g1).to(conf_dtype)
        return zi + (z_blk.to(conf_dtype) if use_embedding else 0 * z_blk.to(conf_dtype))

    model = STATE.get("model")
    cfg = model.configs if model is not None else None
    pae_bins = SC.get_bin_params(cfg.loss.pae) if cfg is not None else {"min_bin": 0.0, "max_bin": 32.0, "no_bins": 64}
    pde_bins = SC.get_bin_params(cfg.loss.pde) if cfg is not None else {"min_bin": 0.0, "max_bin": 32.0, "no_bins": 64}
    contact = zsh.contact if zsh.contact is not None else STATE["contact_rows"].get(world()[1])
    if not isinstance(contact, ContactRows) or contact.layout.N != N:
        _refuse("confidence head ran before the distogram rows of this input were computed")
    atom_is_polymer = 1 - feats["is_ligand"]
    chains = CF.ChainIndex(
        feats["asym_id"],
        feats["has_frame"],
        _token_is_ligand(feats["asym_id"], feats["atom_to_token_idx"], atom_is_polymer),
    )
    finish = os.environ.get(CONF_FINISH_ENV, "exact").strip() or "exact"
    plddt_preds, resolved_preds, reducers = [], [], []
    atom_to_token_idx, atom_to_tokatom_idx = feats["atom_to_token_idx"], feats["atom_to_tokatom_idx"]
    plan = conf_plan(zsh, N_sample)
    d_bins = int(head.linear_no_bias_d.weight.shape[1])
    stack_form = None
    for i in range(N_sample):
        COUNTS["conf_samples"] += 1
        src, inplace = plan.begin(i, out_dtype=conf_dtype)
        z_pair = HD.embed_rows(zrows_fn, src, lay, inplace=inplace, out_dtype=conf_dtype, bins=d_bins)
        plan.retire(i)
        with torch.autocast(device_type=dev_type, enabled=False):
            xr = x_pred_rep_coords[..., i, :, :].to(torch.float32)
            d_rows = torch.cdist(xr[r0:r1], xr)
        rb, _src = HD.conf_rows(N, d_bins + int(z_pair.shape[-1]), None, 1)
        for b0 in range(0, R, rb):
            b1 = min(R, b0 + rb)
            z_pair[b0:b1] += head.linear_no_bias_d(
                one_hot(x=d_rows[b0:b1], lower_bins=head.lower_bins, upper_bins=head.upper_bins)
            )
            z_pair[b0:b1] += head.linear_no_bias_d_wo_onehot(d_rows[b0:b1].unsqueeze(dim=-1))
        del d_rows
        s_single, z_out = pair_stack_tp(
            head.pairformer_stack,
            s_trunk.clone() if inplace_safe else s_trunk,
            z_pair,
            lay,
            kernel,
            chunk,
            "confidence",
        )
        stack_form = "inplace" if z_out is z_pair else "copy"
        z_pair = z_out
        del z_out
        s_single = s_single.to(torch.float32)
        with torch.autocast(device_type=dev_type, enabled=False):
            a = broadcast_token_to_atom(x_token=s_single, atom_to_token_idx=atom_to_token_idx)
            plddt_pred = torch.einsum("...nc,ncb->...nb", head.plddt_ln(a), head.plddt_weight[atom_to_tokatom_idx])
            resolved_pred = torch.einsum(
                "...nc,ncb->...nb", head.resolved_ln(a), head.resolved_weight[atom_to_tokatom_idx]
            )
            red = CF.RowBlockReducer(
                chains,
                r0,
                r1,
                dev,
                pae_bins=(pae_bins["min_bin"], pae_bins["max_bin"], pae_bins["no_bins"]),
                pde_bins=(pde_bins["min_bin"], pde_bins["max_bin"], pde_bins["no_bins"]),
                finish=finish,
                keep_value_rows=True,
            )
            for i0, i1, zsym in HD.sym_logit_rows(
                lambda t: t, z_pair, lay, rows=None, bins=2 * int(z_pair.shape[-1]) + 128
            ):
                pae = head.linear_no_bias_pae(head.pae_ln(z_pair[i0:i1].to(torch.float32)))
                pde = head.linear_no_bias_pde(head.pde_ln(zsym.to(torch.float32).contiguous()))
                red.consume(r0 + i0, r0 + i1, pae, pde, contact.rows[i0:i1])
                COUNTS["conf_rows"] += 1
                del pae, pde, zsym
        reducers.append(red)
        del z_pair, s_single, a, src
        plddt_preds.append(plddt_pred)
        resolved_preds.append(resolved_pred)
        if N > 2000 and zsh.t.is_cuda:
            torch.cuda.empty_cache()
        plan.end(i, device_needed_next=False)
    del s1, s2
    PARKS["z_trunk"] = plan.record()
    EV.record_schedule(conf_pairstack=stack_form or "-", conf_dtype=str(conf_dtype).replace("torch.", ""))
    _mark("confidence")
    th = TPHead(reducers, chains, lay)
    return torch.stack(plddt_preds, dim=-3), th, th, torch.stack(resolved_preds, dim=-3)


def _assemble_rank0(
    configs,
    stats: dict,
    red,
    *,
    plddt_logits,
    token_asym_id,
    token_has_frame,
    atom_coordinate,
    atom_to_token_idx,
    atom_is_polymer,
    N_recycle,
    return_full_data,
    interested_atom_mask,
    mol_id,
    elements_one_hot,
):
    """Finish one sample's summary on rank 0 from the reducer's statistics.

    Follows sample_confidence._compute_full_data_and_summary (sample_confidence.py:84-140).
    """
    import torch
    from protenix.model import sample_confidence as SC

    full_data = {}
    full_data["atom_plddt"] = SC.logits_to_score(plddt_logits, **SC.get_bin_params(configs.loss.plddt))
    if "token_pair_pde_f16" in stats:
        full_data["token_pair_pde"] = stats["token_pair_pde_f16"].float().unsqueeze(0)
        full_data["contact_probs"] = stats["contact_probs_f16"].float()
        full_data["token_pair_pae"] = stats["token_pair_pae_f16"].float().unsqueeze(0)
    summary = {}
    summary["plddt"] = full_data["atom_plddt"].mean(dim=-1) * 100
    if red.finish == "exact":
        token_pair_pde, contact_probs = stats["token_pair_pde_f32"], stats["contact_probs_f32"]
        summary["gpde"] = (token_pair_pde * contact_probs).sum(dim=[-1, -2]) / contact_probs.sum(dim=[-1, -2])
    else:
        summary["gpde"] = stats["gpde"]
    summary["ptm"], summary["iptm"] = stats["ptm"], stats["iptm"]
    if red.finish == "exact":
        summary.update(
            SC.calculate_chain_based_gpde(
                token_pair_pde=token_pair_pde, contact_probs=contact_probs, asym_id=token_asym_id
            )
        )
    else:
        summary.update({"chain_gpde": stats["chain_gpde"], "chain_pair_gpde": stats["chain_pair_gpde"]})
    summary.update(
        {
            "chain_ptm": stats["chain_ptm"],
            "chain_iptm": stats["chain_iptm"],
            "chain_pair_iptm": stats["chain_pair_iptm"],
            "chain_pair_iptm_global": stats["chain_pair_iptm_global"],
        }
    )
    summary.update(SC.calculate_chain_based_plddt(full_data["atom_plddt"], token_asym_id, atom_to_token_idx))
    summary["has_clash"] = SC.calculate_clash(
        atom_coordinate, token_asym_id, atom_to_token_idx, atom_is_polymer, configs.metrics.clash.af3_clash_threshold
    )
    summary["num_recycles"] = torch.tensor(N_recycle, device=atom_coordinate.device)
    summary["disorder"] = torch.zeros_like(summary["ptm"])
    summary["ranking_score"] = (
        0.8 * summary["iptm"] + 0.2 * summary["ptm"] + 0.5 * summary["disorder"] - 100 * summary["has_clash"]
    )
    if interested_atom_mask is not None:
        token_idx = atom_to_token_idx[interested_atom_mask[0].bool()].long()
        asym_ids = token_asym_id[token_idx]
        if len(torch.unique(asym_ids)) != 1:
            _refuse("interested_atom_mask must cover a single chain, got more than one")
        interested_asym_id = asym_ids[0].item()
        N_chains = token_asym_id.max().long().item() + 1
        pb = summary["chain_pair_iptm_global"][:, interested_asym_id, torch.arange(N_chains) != interested_asym_id]
        summary["pb_ranking_score"] = pb[:, 0]
        if elements_one_hot is not None and mol_id is not None:
            vdw = SC.calculate_vdw_clash(
                pred_coordinate=atom_coordinate,
                asym_id=token_asym_id,
                mol_id=mol_id,
                is_polymer=atom_is_polymer,
                atom_token_idx=atom_to_token_idx,
                elements_one_hot=elements_one_hot,
                threshold=configs.metrics.clash.vdw_clash_threshold,
            )
            flag = vdw[:, interested_asym_id, :].reshape(atom_coordinate.shape[0], -1).max(dim=-1)[0]
            summary["has_vdw_pl_clash"] = flag
            summary["pb_ranking_score_vdw_penalized"] = summary["pb_ranking_score"] - 100 * flag
    summary = SC.break_down_to_per_sample_dict(summary, shared_keys=["num_recycles"])
    if not return_full_data:
        return summary, [{}]
    full_data["token_has_frame"] = token_has_frame.clone()
    full_data["token_asym_id"] = token_asym_id.clone()
    full_data["atom_to_token_idx"] = atom_to_token_idx.clone()
    full_data["atom_is_polymer"] = atom_is_polymer.clone()
    full_data["atom_coordinate"] = atom_coordinate.clone()
    full_data = SC.break_down_to_per_sample_dict(
        full_data,
        shared_keys=["contact_probs", "token_has_frame", "token_asym_id", "atom_to_token_idx", "atom_is_polymer"],
    )
    return summary, full_data


def compute_full_data_and_summary_tp(stock):
    def compute_full_data_and_summary(
        configs, pae_logits, plddt_logits, pde_logits, contact_probs, token_asym_id, token_has_frame,
        atom_coordinate, atom_to_token_idx, atom_is_polymer, N_recycle,
        interested_atom_mask=None,
        return_full_data=False,
        mol_id=None,
        elements_one_hot=None,
    ):
        if not isinstance(pae_logits, TPHead):
            return stock(
                configs=configs,
                pae_logits=pae_logits,
                plddt_logits=plddt_logits,
                pde_logits=pde_logits,
                contact_probs=contact_probs,
                token_asym_id=token_asym_id,
                token_has_frame=token_has_frame,
                atom_coordinate=atom_coordinate,
                atom_to_token_idx=atom_to_token_idx,
                atom_is_polymer=atom_is_polymer,
                N_recycle=N_recycle,
                interested_atom_mask=interested_atom_mask,
                return_full_data=return_full_data,
                mol_id=mol_id,
                elements_one_hot=elements_one_hot,
            )
        import torch

        th: TPHead = pae_logits
        lay = th.layout
        rank = world()[1]
        N_sample = len(th.reducers)
        summaries: List[dict] = []
        fulls: List[dict] = []
        bounds = [tuple(b) for b in lay.bounds]
        dev_type = "cuda" if atom_coordinate.is_cuda else "cpu"
        for i, red in enumerate(th.reducers):
            stats = red.finalize(bounds, collect_full=bool(return_full_data))  # Collective call on every rank.
            COUNTS["summaries"] += 1
            if rank != 0:
                continue
            with torch.autocast(device_type=dev_type, enabled=False):
                s_i, f_i = _assemble_rank0(
                    configs,
                    stats,
                    red,
                    plddt_logits=plddt_logits[i : i + 1].float(),
                    token_asym_id=token_asym_id,
                    token_has_frame=token_has_frame,
                    atom_coordinate=atom_coordinate[i : i + 1].float(),
                    atom_to_token_idx=atom_to_token_idx,
                    atom_is_polymer=atom_is_polymer,
                    N_recycle=N_recycle,
                    return_full_data=return_full_data,
                    interested_atom_mask=interested_atom_mask,
                    mol_id=mol_id,
                    elements_one_hot=elements_one_hot,
                )
            summaries.extend(s_i)
            fulls.extend(f_i)
            del stats
        STATE["contact_rows"].pop(rank, None)
        _mark("done")
        if rank != 0:  # Ranks other than 0 write nothing, so return empty placeholders.
            return [{} for _ in range(N_sample)], [{} for _ in range(N_sample)]
        return summaries, (fulls if return_full_data else [{}])

    compute_full_data_and_summary.__wrapped__ = stock
    return compute_full_data_and_summary


def prepare_cache_cond_tp(cond, relp: RelpRows, zsh: PairShard, inplace_safe=False):
    """Run DiffusionConditioning.prepare_cache (diffusion.py:86-107) on this rank's pair rows."""
    import torch

    DF = C("DF")
    lay = zsh.layout
    entry = rollout_entry(zsh)  # May offload the trunk shard before the output is allocated.
    src = zsh.rows_source()
    # Upstream casts z to fp32 when autocast is off, so match that here, per row block.
    want = torch.float32 if not torch.is_autocast_enabled() else zsh.t.dtype

    def embed_fn(z_rows, g0, g1):
        z_rows = z_rows.to(want)
        p = torch.cat(
            [
                z_rows,
                cond.relpe(relp.rows(g0, g1).to(z_rows.dtype) if z_rows.dtype != torch.float32 else relp.rows(g0, g1)),
            ],
            dim=-1,
        )
        return cond.linear_no_bias_z(cond.layernorm_z(p))

    def t1(x_rows, g0, g1):
        return cond.transition_z1(x_rows)

    def t2(x_rows, g0, g1):
        return cond.transition_z2(x_rows)

    out = torch.empty((lay.R, lay.N, int(cond.linear_no_bias_z.weight.shape[0])), dtype=want, device=zsh.t.device)
    out = DF.pair_cond_rows(
        embed_fn, src, lay, c_out=int(cond.linear_no_bias_z.weight.shape[0]), rows=256, transitions=[t1, t2], out=out
    )
    COUNTS["zcond_rows"] += 1
    C("EV").record_schedule(
        conf_ztrunk_entry_site=f"prepare_cache:{entry}",
        zcond_src="parked" if hasattr(src, "zrows") else "device",
        zcond_dtype=str(want).replace("torch.", ""),
    )
    _mark("diffusion_start")
    return PairShard(out, lay)


def encoder_prepare_cache_tp(stock):
    """Wrap the encoder's prepare_cache to gather token-pair windows from row-sharded z.

    Follows AtomAttentionEncoder.prepare_cache (transformer.py:728-830): everything verbatim except
    those windows.
    """

    def prepare_cache(
        self, ref_pos, ref_charge, ref_mask, ref_element, ref_atom_name_chars, atom_to_token_idx, d_lm, v_lm, pad_info,
        r_l=None,
        z=None,
        inplace_safe=False,
    ):
        if not isinstance(z, PairShard):
            return stock(
                self, ref_pos, ref_charge, ref_mask, ref_element, ref_atom_name_chars,
                atom_to_token_idx, d_lm, v_lm, pad_info,
                r_l=r_l,
                z=z,
                inplace_safe=inplace_safe,
            )
        import torch
        from protenix.model.modules.primitives import rearrange_qk_to_dense_trunk

        DF = C("DF")
        p_lm, c_l = stock(
            self, ref_pos, ref_charge, ref_mask, ref_element, ref_atom_name_chars,
            atom_to_token_idx, d_lm, v_lm, pad_info,
            r_l=None,
            z=None,
            inplace_safe=inplace_safe,
        )
        if r_l is None:
            return p_lm, c_l
        lay = z.layout
        z_loc = z.float_rows() if not torch.is_autocast_enabled() else z.t
        idx_q, idx_k, _pad = rearrange_qk_to_dense_trunk(
            atom_to_token_idx,
            atom_to_token_idx,
            dim_q=-1,
            dim_k=-1,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            compute_mask=False,
        )
        q3 = idx_q.long().reshape(1, *idx_q.shape[-2:])
        k3 = idx_k.long().reshape(1, *idx_k.shape[-2:])
        valid = (
            pad_info["mask_trunked"].bool().reshape(1, *pad_info["mask_trunked"].shape[-3:])
            if "mask_trunked" in pad_info
            else torch.ones(q3.shape + (k3.shape[-1],), dtype=torch.bool, device=q3.device)
        )
        w_env = os.environ.get(BAND_W_ENV, "").strip()
        plan = DF.band_plan(q3, k3, valid, lay.N, max_w=int(w_env) if w_env else None)
        band, extras = DF.pair_band_rows(lambda zr: self.linear_no_bias_z(self.layernorm_z(zr)), z_loc, lay, plan)
        zg = DF.band_lookup(band, extras, plan)[0]  # [n_blocks, n_queries, n_keys, c_atompair]
        del band, extras
        COUNTS["band_calls"] += 1
        p_lm = (
            p_lm.unsqueeze(dim=-5) + zg.reshape(idx_q.shape[:-2] + zg.shape[-4:])
            if idx_q.dim() > 2
            else p_lm.unsqueeze(dim=-5) + zg
        )
        return p_lm, c_l

    prepare_cache.__wrapped__ = stock
    return prepare_cache


DIT_ATTN_ENV = "ROWPAIR_DIT_ATTN"
DIT_ATTN_CORES = ("rows", "sdpa", "stock")
DIT_ROWS_ENV = "ROWPAIR_DIT_ROWS"
DIT_ROWS_DEFAULT = "big"
DIT_CACHE_POLICY_ENV = "ROWPAIR_DIFF_BIAS_CACHE_POLICY"
DIT_CACHE_POLICIES = ("fit", "core")
DIT_CACHE_DTYPE_ENV = "ROWPAIR_DIFF_BIAS_CACHE_DTYPE"
DIT_CACHE_DTYPES = ("fp16", "bf16", "fp32")
DIT_FIT_FRAC = 0.9
DIT_FILL_ROWS = 256
DIT_ZCOND_RELEASE_ENV = "ROWPAIR_DIFF_ZCOND_RELEASE"
DIT_FIT_MARGIN_GB = 4.0


def dit_attn_core() -> str:
    word = (os.environ.get(DIT_ATTN_ENV) or "rows").strip().lower()
    if word not in DIT_ATTN_CORES:
        _refuse(f"invalid {DIT_ATTN_ENV}={word!r}, expected one of {'|'.join(DIT_ATTN_CORES)}")
    if word == "rows" and not hasattr(C("DF"), "dit_attention_rows"):
        return "sdpa"
    return word


def dit_rows_word() -> str:
    w = (os.environ.get(DIT_ROWS_ENV) or DIT_ROWS_DEFAULT).strip().lower()
    return "" if w in ("engine", "off", "none", "stock", "0") else w


def dit_cache_dtype():
    import torch

    word = (os.environ.get(DIT_CACHE_DTYPE_ENV) or "fp16").strip().lower()
    if word not in DIT_CACHE_DTYPES:
        _refuse(f"invalid {DIT_CACHE_DTYPE_ENV}={word!r}, expected one of {'|'.join(DIT_CACHE_DTYPES)}")
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[word]


def dit_bias_cache_decision(cache_bytes: int):
    """Decide whether to cache the DiT bias rows and return (decision, label).

    A decision of None defers to opt_core. The `fit` policy uses the minimum usable memory across ranks.
    """
    import torch
    from opt_core.mem.budget import within_cap

    D, DF = C("D"), C("DF")
    pin = (os.environ.get(DF.ENV_BIAS_CACHE) or "").strip().lower()
    if pin in ("0", "1", "on", "off"):
        return None, "env"
    policy = (os.environ.get(DIT_CACHE_POLICY_ENV) or "fit").strip().lower()
    if policy not in DIT_CACHE_POLICIES:
        _refuse(f"invalid {DIT_CACHE_POLICY_ENV}={policy!r}, expected one of {'|'.join(DIT_CACHE_POLICIES)}")
    if policy == "core" or not torch.cuda.is_available():
        return None, policy
    free, _total = torch.cuda.mem_get_info()
    room = int(free) + int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
    room = within_cap(room, cache_bytes)
    if D.is_dist():
        c = D.comm()
        t = torch.tensor([room], dtype=torch.int64, device=c.device)
        c.allreduce_(t, "min")
        room = int(t.item())
    on = int(cache_bytes) + int(DIT_FIT_MARGIN_GB * 2**30) <= int(room * DIT_FIT_FRAC)
    return on, "fit:%s:%.1f/%.1fGiB" % ("on" if on else "off", cache_bytes / 2**30, room / 2**30)


def dit_rollout(dm, zsh: "PairShard", N_sample: int, fusion: bool) -> dict:
    """Return this rank's DiT state for one `sample_diffusion` call, building it on first use.

    Every rank must call this, since it may run a collective. `dit_rollout_clear` must be called
    when `sample_diffusion` ends.
    """
    import torch

    DF = C("DF")
    lay = zsh.layout
    st = STATE.get("dit")
    if st is not None:
        # Upstream's last group of samples can be smaller.
        if st["key"][:2] != (int(lay.N), int(lay.P)) or N_sample > st["key"][2]:
            _refuse("dit_rollout: the layout changed, or the sample count grew, inside one sample_diffusion call")
        return st
    key = (int(lay.N), int(lay.P), int(N_sample))
    dt = dm.diffusion_transformer
    H = int(dt.n_heads)
    dtype = dit_cache_dtype()
    elt = torch.empty((), dtype=dtype).element_size()
    cache_bytes = len(dt.blocks) * H * int(lay.Rmax) * int(lay.N) * elt
    on, word = dit_bias_cache_decision(cache_bytes)
    fill_rows = None if not on else DIT_FILL_ROWS
    core = dit_attn_core()
    rows_word, attn_core, rows_why = "", None, "engine"
    if core == "rows":
        att0 = dt.blocks[0].attention_pair_bias.attention
        rows_word = dit_rows_word()
        attn_core, _sel, rows_why = DF.dit_rows_core(
            rows_word, dtype=torch.float32, heads=H, head_dim=int(att0.c_hidden), samples=max(1, int(N_sample))
        )
        if not (attn_core == "kernel" or rows_word == "naive"):
            core, rows_word = "sdpa", ""
    kw = {} if attn_core is None else {"attn_core": attn_core}
    sched = DF.DiffusionSchedule.decide(
        lay,
        c_z=int(dm.c_z),
        c_in=2 * int(dm.c_z),
        c_cond=int(dm.c_z),
        H=H,
        S=max(1, int(N_sample)),
        n_blocks=len(dt.blocks),
        elt=4,
        bias_cache=on,
        bias_rows=fill_rows,
        **kw,
    )
    cache = DF.PairBiasCache(enabled=bool(sched.bias_cache))
    bias_dtype = dtype if cache.enabled else None
    q_stock = int(getattr(sched, "q_rows_stock", 0) or 0) or None
    blocks = [
        dit_fns(
            b,
            fusion,
            bias_dtype=bias_dtype,
            core=core,
            normalize=dm.normalize if fusion else None,
            rows_word=rows_word,
            stock_q_rows=q_stock,
        )
        for b in dt.blocks
    ]
    dtype_word = str(dtype).replace("torch.", "") if cache.enabled else "fp32:recompute"
    entry_gib = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    C("EV").record_schedule(
        diff_bias_cache_policy=word,
        diff_bias_cache_dtype=dtype_word,
        dit_attn=core if core != "rows" else f"rows:{rows_word}",
        diff_entry_alloc_gib=round(entry_gib, 2),
        diff_bias_cache_gib=round(cache_bytes / 2**30, 2) if cache.enabled else 0,
    )
    os.write(
        2,
        (
            f"[protenix-v1-opt] TP-DIFF sampler_entry rank={lay.rank}/{lay.P} diff_bias_cache={int(cache.enabled)} "
            f"diff_bias_cache_policy={word} diff_bias_cache_dtype={dtype_word} "
            f"dit_attn={core}{(':' + rows_word) if rows_word else ''}({rows_why}) q_rows={sched.q_rows} "
            f"bias_rows={sched.bias_rows} entry_alloc_gib={entry_gib:.2f} N={lay.N} R={lay.R} S={int(N_sample)}\n"
        ).encode(),
    )
    COUNTS["dit_rollouts"] += 1
    st = {
        "key": key,
        "sched": sched,
        "cache": cache,
        "blocks": blocks,
        "fusion": bool(fusion),
        "n_blocks": len(dt.blocks),
        "core": core,
        "zcond_released": False,
        "lay": lay,
    }
    STATE["dit"] = st
    return st


def dit_zcond_release(st: dict, zsh: "PairShard") -> None:
    """Free the conditioned pair rows' device storage once all bias rows are cached."""
    import torch

    if st["zcond_released"] or not (st["cache"].enabled and len(st["cache"].store) == st["n_blocks"]):
        return
    if (os.environ.get(DIT_ZCOND_RELEASE_ENV) or "1").strip() not in ("1", "on", "true"):
        return
    t = zsh.t
    gib = t.untyped_storage().nbytes() / 2**30
    t.untyped_storage().resize_(0)
    st["zcond_released"] = True
    C("EV").record_schedule(zcond_released_gib=round(gib, 2))
    if torch.cuda.is_available():
        os.write(
            2,
            (
                f"[protenix-v1-opt] TP-DIFF bias_cache_filled rank={zsh.layout.rank}/{zsh.layout.P} "
                f"cache_gib={st['cache'].nbytes / 2**30:.2f} zcond_released_gib={gib:.2f} "
                f"alloc_gib={torch.cuda.memory_allocated() / 2**30:.2f} "
                f"max_alloc_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}\n"
            ).encode(),
        )


def dit_rollout_clear() -> None:
    """Drop the roll-out's DiT state and its cached bias rows."""
    st = STATE.pop("dit", None)
    if st is not None:
        DF, EV = C("DF"), C("EV")
        if hasattr(DF, "dit_rows_census"):
            rows_c, bias_c = DF.dit_rows_census(), DF.dit_bias_census()
            EV.record_schedule(dit_rows=rows_c, dit_bias=bias_c)
            lay = st.get("lay")
            if lay is not None:
                os.write(
                    2,
                    (
                        f"[protenix-v1-opt] TP-DIFF sampler_done rank={lay.rank}/{lay.P} dit_rows={rows_c} "
                        f"dit_bias={bias_c} cache_gib={st['cache'].nbytes / 2**30:.2f}\n"
                    ).encode(),
                )
        st["cache"].clear()
        st["blocks"] = []


def dit_fns(
    block,
    fusion: bool,
    bias_dtype=None,
    core: Optional[str] = None,
    normalize=None,
    rows_word: str = "",
    stock_q_rows: Optional[int] = None,
):
    """Build the DiTBlockFns for one protenix DiffusionTransformerBlock (transformer.py:257-355).

    With `fusion`, the bias uses upstream's conv2d with the LayerNorm weight folded in.
    """
    import torch
    import torch.nn.functional as F

    DF = C("DF")
    apb = block.attention_pair_bias
    core = dit_attn_core() if core is None else core
    if core == "rows" and not rows_word:
        core = "sdpa"
    mod = apb.attention
    H = int(mod.num_heads)

    def norm(a, s):
        return apb.layernorm_a(a=a, s=s)

    def kv(x):
        return x

    def attn(x_q, x_all, bias_q, gg):
        bias = bias_q
        while bias.dim() < x_q.dim() + 1:
            bias = bias.unsqueeze(0)
        if core == "stock":
            COUNTS["dit_stock_attn"] += 1
            return apb.attention(
                q_x=x_q, kv_x=x_all, attn_bias=bias if bias.dtype == x_q.dtype else bias.to(dtype=x_q.dtype)
            )
        # Leave q unscaled, since SDPA's default scale matches the module's.
        q, k, v = mod._prep_qkv(q_x=x_q, kv_x=x_all, apply_scale=False)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias if bias.dtype == q.dtype else bias.to(dtype=q.dtype))
        COUNTS["dit_sdpa"] += 1
        # Apply gating and the output projection, as in primitives.Attention.forward's tail.
        return mod._wrap_up(o.transpose(-2, -3), x_q)

    if core == "rows":
        stock_attn = attn

        def kv(x):
            k = mod.linear_k(x)
            v = mod.linear_v(x)
            k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3)
            v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3)
            return DF.DitKV(DF.cast16(k), DF.cast16(v), None, x)

        def q_fn(x_q):  # Leave q unscaled, since `dit_attention_rows` applies the scale.
            q = mod.linear_q(x_q)
            return q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3)

        def out_fn(o, x_q):
            COUNTS["dit_rows_attn"] += 1
            return mod._wrap_up(o.view(o.shape[:-1] + (H, -1)), x_q)

        attn = DF.dit_attention_rows(
            q_fn=q_fn,
            out_fn=out_fn,
            stock_fn=stock_attn,
            num_heads=H,
            core_word=rows_word,
            scale=None,
            stock_q_rows=stock_q_rows,
        )

    def update(a, o_rows, s, rr):
        r0, r1 = rr
        s_r = s[..., r0:r1, :]
        o = o_rows * torch.sigmoid(apb.linear_a_last(s_r))  # Output gate, as in transformer.py:249-253.
        attn_out = o + a[..., r0:r1, :]
        ff = block.conditioned_transition_block(a=attn_out, s=s_r)
        return ff + attn_out

    if fusion:

        def bias(zn_rows):
            if normalize is not None:
                zn_rows = normalize(zn_rows.to(dtype=torch.float32))
            weight = (apb.linear_nobias_z.weight * apb.layernorm_z.weight[None, :])[:, :, None, None]
            y = F.conv2d(zn_rows.permute(2, 0, 1).unsqueeze(0), weight)[0]  # [H, rows, N]
            y = y.permute(1, 2, 0)
            COUNTS["dit_bias_computes"] += 1
            return y if bias_dtype is None else y.to(dtype=bias_dtype)
    else:

        def bias(z_rows):
            y = apb.linear_nobias_z(apb.layernorm_z(z_rows.to(dtype=torch.float32)))  # [rows, N, H]
            COUNTS["dit_bias_computes"] += 1
            return y if bias_dtype is None else y.to(dtype=bias_dtype)

    if not hasattr(DF, "DitBias"):
        return DF.DiTBlockFns(norm, kv, attn, update, bias)
    ln = apb.layernorm_z
    # Pass the weights so that opt_core's optional `ln_proj` kernel can replace `bias`.
    bias_into = DF.DitBias(
        engine=bias,
        ln_weight=getattr(ln, "weight", None),
        ln_bias=None if fusion else getattr(ln, "bias", None),
        weight=apb.linear_nobias_z.weight,
        linear_bias=None,
        eps=float(getattr(ln, "eps", 1e-5)),
    )
    return DF.DiTBlockFns(norm, kv, attn, update, bias, bias_into=bias_into)


def f_forward_tp(stock):
    """Return a version of DiffusionModule.f_forward (diffusion.py:350-478) for a row-sharded conditioned pair.

    Conditioning, the atom encoder and the token transformer handle the sharded pair, with
    everything else verbatim.
    """

    def f_forward(
        self,
        r_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        pair_z=None,
        p_lm=None,
        c_l=None,
        inplace_safe=False,
        chunk_size=None,
        use_conditioning=True,
        enable_efficient_fusion=False,
    ):
        if not isinstance(pair_z, PairShard) and not isinstance(z_trunk, PairShard):
            return stock(
                self,
                r_noisy=r_noisy,
                t_hat_noise_level=t_hat_noise_level,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
                enable_efficient_fusion=enable_efficient_fusion,
            )
        import torch

        DF = C("DF")
        if pair_z is None or p_lm is None or c_l is None:
            _refuse(
                "tp_needs_shared_vars_cache: the diffusion shared-variable cache must be enabled with n_gpu > 1 "
                "(got --enable_cache false)"
            )
        if not use_conditioning:
            _refuse("use_conditioning=False is not supported with n_gpu > 1")
        N_sample = r_noisy.size(-3)
        s_single, z_pair = self.diffusion_conditioning(
            t_hat_noise_level,
            input_feature_dict["relp"],
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=None,
            pair_z=pair_z,
            inplace_safe=inplace_safe,
            use_conditioning=use_conditioning,
        )
        lay = z_pair.layout
        from protenix.model.utils import expand_at_dim

        s_trunk_e = expand_at_dim(s_trunk, dim=-3, n=1)
        a_token, q_skip, c_skip, p_skip = self.atom_attention_encoder(
            input_feature_dict["atom_to_token_idx"],
            input_feature_dict["ref_pos"],
            input_feature_dict["ref_charge"],
            input_feature_dict["ref_mask"],
            input_feature_dict["ref_atom_name_chars"],
            input_feature_dict["ref_element"],
            input_feature_dict["d_lm"],
            input_feature_dict["v_lm"],
            input_feature_dict["pad_info"],
            r_l=r_noisy,
            s=s_trunk_e,
            z=z_pair,
            p_lm=p_lm,
            c_l=c_l,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        a_token = a_token.to(dtype=torch.float32)
        if inplace_safe:
            a_token += self.linear_no_bias_s(self.layernorm_s(s_single))
        else:
            a_token = a_token + self.linear_no_bias_s(self.layernorm_s(s_single))
        fusion = bool(enable_efficient_fusion)
        ro = dit_rollout(self, z_pair, N_sample, fusion)
        if ro["fusion"] != fusion:
            _refuse("enable_efficient_fusion changed during sampling")
        z_loc = z_pair.t
        blocks = ro["blocks"]
        COUNTS["dit_calls"] += 1
        COUNTS["dit_blocks"] += len(blocks)
        a_token = DF.diffusion_transformer_sharded(
            blocks,
            a_token.to(dtype=torch.float32),
            s_single.to(dtype=torch.float32),
            z_loc,
            lay,
            schedule=ro["sched"],
            bias_cache=ro["cache"],
        )
        dit_zcond_release(ro, z_pair)
        _mark("diffusion_peak")
        a_token = self.layernorm_a(a_token)
        r_update = self.atom_attention_decoder(
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            a=a_token,
            q_skip=q_skip,
            c_skip=c_skip,
            p_skip=p_skip,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        return r_update

    f_forward.__wrapped__ = stock
    body = f_forward

    def f_forward(self, r_noisy, *a, **kw):  # noqa: F811  # Sync across ranks only when a PairShard is passed.
        pair_z, z_trunk = kw.get("pair_z"), kw.get("z_trunk", a[4] if len(a) > 4 else None)
        if not isinstance(pair_z, PairShard) and not isinstance(z_trunk, PairShard):
            return body(self, r_noisy, *a, **kw)
        return synced(self, r_noisy, *a, **kw)

    synced = synced_denoiser(body)
    f_forward.__wrapped__ = stock
    return f_forward


def install(P: int, rank: int) -> List[str]:
    """Patch Protenix for one rank of a multi-GPU run and return the patched function names."""
    if int(P) <= 1:
        _refuse("install requires n_gpu > 1")
    import protenix.model.protenix as PX
    import protenix.model.modules.embedders as EM
    import protenix.model.modules.diffusion as DM
    import protenix.model.modules.transformer as TF
    import protenix.model.modules.head as HDM
    import protenix.model.modules.confidence as CO
    from protenix.model import sample_confidence as SC

    STATE.update(P=int(P), rank=int(rank), model=None, contact_rows={})
    sites: List[str] = []

    def patch(obj, name, new):
        old = getattr(obj, name)
        setattr(obj, name, new)
        STATE["undo"].append(lambda o=obj, n=name, v=old: setattr(o, n, v))
        sites.append(f"{getattr(obj, '__name__', obj.__class__.__name__)}.{name}")
        return old

    stock_gen = EM.RelativePositionEncoding.generate_relp

    def generate_relp(self, input_feature_dict):
        input_feature_dict["relp"] = RelpRows(self, input_feature_dict)
        return input_feature_dict

    generate_relp.__wrapped__ = stock_gen
    patch(EM.RelativePositionEncoding, "generate_relp", generate_relp)
    get_pairformer_output_tp.__wrapped__ = PX.Protenix.get_pairformer_output
    patch(PX.Protenix, "get_pairformer_output", get_pairformer_output_tp)
    stock_dh = HDM.DistogramHead.forward

    def distogram_forward(self, z):
        if not isinstance(z, PairShard):
            return stock_dh(self, z)
        cr = z.contact if z.contact is not None else distogram_tp(self, z)
        STATE["contact_rows"][world()[1]] = cr
        return cr

    distogram_forward.__wrapped__ = stock_dh
    patch(HDM.DistogramHead, "forward", distogram_forward)
    patch(SC, "compute_contact_prob", compute_contact_prob_tp(SC.compute_contact_prob))
    stock_cf = CO.ConfidenceHead.forward

    def confidence_forward(
        self,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        pair_mask,
        x_pred_coords,
        use_embedding=True,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        if not isinstance(z_trunk, PairShard):
            return stock_cf(
                self,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_mask=pair_mask,
                x_pred_coords=x_pred_coords,
                use_embedding=use_embedding,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        return confidence_tp(
            self,
            input_feature_dict,
            s_inputs,
            s_trunk,
            z_trunk,
            pair_mask,
            x_pred_coords,
            use_embedding=use_embedding,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

    confidence_forward.__wrapped__ = stock_cf
    patch(CO.ConfidenceHead, "forward", confidence_forward)
    patch(SC, "compute_full_data_and_summary", compute_full_data_and_summary_tp(SC.compute_full_data_and_summary))
    stock_pc = DM.DiffusionConditioning.prepare_cache

    def prepare_cache(self, relp_feature, z_trunk, inplace_safe=False):
        if not isinstance(z_trunk, PairShard):
            return stock_pc(self, relp_feature, z_trunk, inplace_safe)
        return prepare_cache_cond_tp(self, relp_feature, z_trunk, inplace_safe)

    prepare_cache.__wrapped__ = stock_pc
    patch(DM.DiffusionConditioning, "prepare_cache", prepare_cache)
    patch(TF.AtomAttentionEncoder, "prepare_cache", encoder_prepare_cache_tp(TF.AtomAttentionEncoder.prepare_cache))
    patch(DM.DiffusionModule, "f_forward", f_forward_tp(DM.DiffusionModule.f_forward))
    import importlib

    TFZ = importlib.import_module(TEMPLATE_FEATURIZER_MODULE)
    patch(TFZ.Templates, TEMPLATE_DENSE_SITE, templates_as_precursors(getattr(TFZ.Templates, TEMPLATE_DENSE_SITE)))
    STATE["installed"] = True
    tk = tp_kernels()
    C("EV").record_schedule(
        tp_sites=";".join(sites),
        tp_msa_m=msa_m_layout(),
        tp_conf_finish=os.environ.get(CONF_FINISH_ENV, "exact") or "exact",
        tp_trimul=tk["trimul_word"],
        tp_trimul_inplace_chunk=TRIMUL_INPLACE_CHUNK,
    )
    if tk["triatt_word"] is not None:
        C("EV").record_schedule(tp_triatt_core=tk["triatt_word"])
    if tk["reason"] is not None:
        C("EV").record_schedule(tp_kernels_fallback=tk["reason"])
    return sites


def _bind_model(model, chunk_size, configs=None) -> None:
    """Record the run's triangle-attention kernel and chunk size from the model or configs."""
    cfg = configs if configs is not None else getattr(model, "configs", None)
    kernel = str(getattr(cfg, "triangle_attention", "torch")) if cfg is not None else "torch"
    chunk = (
        chunk_size
        if chunk_size
        else (getattr(getattr(cfg, "infer_setting", None), "chunk_size", None) if cfg is not None else None)
    )
    if model is not None or STATE.get("model") is None:
        STATE["model"] = model if model is not None else _ConfigsOnly(cfg)
    STATE.update(kernel=kernel, chunk=int(chunk or 128))
    C("EV").record_schedule(tp_triatt_kernel=kernel, tp_chunk=int(chunk or 128))


class _ConfigsOnly(object):
    __slots__ = ("configs",)

    def __init__(self, configs):
        self.configs = configs


# Each rank builds only its rows of the template pair features, with a copy of upstream's numpy code
# applied to row slices. It uses the same ufuncs, dtypes and reduction axes as
# data/template/template_utils.py:196-311.
TEMPLATE_FEATURIZER_MODULE = "protenix.data.template.template_featurizer"
TEMPLATE_DENSE_SITE = "as_protenix_dict"
# Keys dropped once the template pair features are built. `template_aatype` stays for the template embedder.
TEMPLATE_PRECURSOR_KEYS = ("template_atom_positions", "template_atom_mask")


def template_token_precursors(aatype, atom_positions, atom_mask) -> list:
    """Return per-token pseudo-beta positions and backbone frames for each template.

    The computation is token-local and is all upstream's code, with positions masked as in
    template_featurizer.py:590 and frames built as in template_utils.py:262-292. Inputs and outputs
    are numpy arrays.
    """
    import importlib
    import numpy as np

    TF = importlib.import_module(TEMPLATE_FEATURIZER_MODULE).TemplateFeatures
    table = importlib.import_module(TF.__module__).RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX
    out = []
    for t in range(int(aatype.shape[0])):
        aa, mask = aatype[t], atom_mask[t]
        pos = atom_positions[t] * mask[..., None]
        pb_pos, pb_mask = TF.pseudo_beta_fn(aa, pos, mask)
        bb = table[aa, 0]
        idx = np.arange(aa.shape[0])
        c_pos, ca_pos, n_pos = pos[idx, bb[:, 0]], pos[idx, bb[:, 1]], pos[idx, bb[:, 2]]
        bb_mask = (mask[idx, bb[:, 0]] * mask[idx, bb[:, 1]] * mask[idx, bb[:, 2]]).astype(np.float32)
        eps = 1e-6
        v1 = c_pos - ca_pos
        v2 = n_pos - ca_pos
        e1 = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + eps)
        e2 = v2 - np.sum(v2 * e1, axis=-1, keepdims=True) * e1
        e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + eps)
        e3 = np.cross(e1, e2)
        out.append(
            {"pb_pos": pb_pos, "pb_mask": pb_mask, "ca_pos": ca_pos, "e1": e1, "e2": e2, "e3": e3, "bb_mask": bb_mask}
        )
    return out


def template_token_masks(prec) -> dict:
    """Return per-token pseudo-beta and backbone-frame masks [T, N] as float32."""
    import numpy as np

    return {
        "template_pseudo_beta_mask": np.stack([p["pb_mask"] for p in prec]),
        "template_backbone_frame_mask": np.stack([p["bb_mask"] for p in prec]),
    }


def template_pair_rows(prec, g0: int, g1: int) -> dict:
    """Return the four template pair features for global rows [g0, g1) against all columns.

    Computed with the featuriser's dense statements (template_featurizer.py:595-618;
    `dgram_from_positions` template_utils.py:229-249, `compute_template_unit_vector` :252-311) with
    the row operand sliced.
    """
    import numpy as np

    # Bin edges from DistogramFeaturesConfig defaults (template_utils.py, used in template_featurizer.py).
    lower = np.square(np.linspace(3.25, 50.75, 39))
    upper = np.concatenate([lower[1:], np.array([1e8], dtype=np.float32)], axis=-1)
    rows = slice(int(g0), int(g1))
    dg, pbm, uv, bbm = [], [], [], []
    for p in prec:
        dist2 = np.sum(
            np.square(np.expand_dims(p["pb_pos"][rows], axis=-2) - np.expand_dims(p["pb_pos"], axis=-3)),
            axis=-1,
            keepdims=True,
        )
        dgram = (dist2 > lower).astype(np.float32) * (dist2 < upper).astype(np.float32)
        pb2 = p["pb_mask"][rows][:, None] * p["pb_mask"][None, :]
        dg.append(dgram * pb2[..., None])
        pbm.append(pb2)
        diff = p["ca_pos"][None, :, :] - p["ca_pos"][rows][:, None, :]
        u = np.stack(
            [
                np.sum(p["e1"][rows][:, None, :] * diff, axis=-1),
                np.sum(p["e2"][rows][:, None, :] * diff, axis=-1),
                np.sum(p["e3"][rows][:, None, :] * diff, axis=-1),
            ],
            axis=-1,
        )
        u = u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-6)
        bb2 = p["bb_mask"][rows][:, None] * p["bb_mask"][None, :]
        uv.append(u * bb2[..., None])
        bbm.append(bb2)
    return {
        "template_distogram": np.stack(dg),
        "template_pseudo_beta_mask": np.stack(pbm),
        "template_unit_vector": np.stack(uv),
        "template_backbone_frame_mask": np.stack(bbm),
    }


def templates_as_precursors(stock_fn):
    """Return a `Templates` method that outputs per-token features instead of dense pair features."""

    def as_precursor_dict(self):
        feats = self.as_data_dict()
        prec = template_token_precursors(
            feats["template_aatype"], feats["template_atom_positions"], feats["template_atom_mask"]
        )
        feats.update(template_token_masks(prec))
        return feats

    as_precursor_dict.__wrapped__ = stock_fn
    return as_precursor_dict


TEMPLATE_PAIR_KEYS = (
    "template_distogram",
    "template_pseudo_beta_mask",
    "template_unit_vector",
    "template_backbone_frame_mask",
)
MSA_HOST_KEYS = ("msa", "has_deletion", "deletion_value")


def host_inputs() -> dict:
    return (STATE.get("host_inputs") or {}).get(world()[1]) or {}


def msa_host_take(feats: dict) -> dict:
    """Remove and return the raw MSA features if `ROWPAIR_MSA_HOST` keeps them in host memory."""
    import torch

    P, _rank = world()
    if C("MH").host_mode() is None or P <= 1:
        return {}
    return {k: feats.pop(k) for k in MSA_HOST_KEYS if torch.is_tensor(feats.get(k)) and feats[k].dim() >= 2}


def msa_host_hold(feats: dict, mine: Optional[dict] = None):
    """Set aside the raw MSA features and broadcast their shapes and dtypes from rank 0.

    Must be called on every rank.
    """
    MH, BC = C("MH"), C("BC")
    P, rank = world()
    md = MH.host_mode()
    if md is None or P <= 1:
        return None
    if mine is None:
        mine = msa_host_take(feats)
    meta = BC.broadcast_obj(
        {k: (tuple(int(d) for d in v.shape), str(v.dtype).replace("torch.", "")) for k, v in mine.items()}
        if rank == 0
        else None,
        src=0,
    )
    hold = {"mode": md, "meta": dict(meta or {}), "mine": mine if rank == 0 else {}}
    STATE.setdefault("msa_hold", {})[rank] = hold
    return hold


def msa_host_land(feats: dict, hold, device=None) -> None:
    if not hold:
        return
    feats.update(hold["mine"])
    if hold["mode"] == "all" and hold["meta"]:
        C("MH").sync_host_features_(
            feats, list(hold["meta"]), device if device is not None else "cpu", src=0, mode="all"
        )


def _msa_host_place(feats: dict, host: dict, facts: dict) -> None:
    import torch

    MH = C("MH")
    P, rank = world()
    md = MH.host_mode()
    hold = (STATE.get("msa_hold") or {}).pop(rank, None)
    if md is None:
        return
    present = tuple(k for k in MSA_HOST_KEYS if torch.is_tensor(feats.get(k)) and feats[k].dim() >= 2)
    meta = (
        dict(hold["meta"])
        if hold
        else {k: (tuple(int(d) for d in feats[k].shape), str(feats[k].dtype).replace("torch.", "")) for k in present}
    )
    if "msa" not in meta:
        host["msa"] = {"mode": md, "absent": True}
        facts["tp_msa_host"] = f"{md}:absent"
        return
    if md == "rank0" and rank != 0 and present:
        _refuse(
            f"msa_host rank0: rank {rank} has raw MSA features {present}, expected none (rowpair.replicate_inputs "
            "removes them before the broadcast)"
        )
    if (md == "all" or rank == 0) and tuple(meta) != present:
        _refuse(f"msa_host {md}: rank {rank} is missing raw MSA features {sorted(set(meta) - set(present))}")
    MH.park_features(feats, present, mode=md, row_dims=-2)
    parked = {k: MH.HostTensor(feats.pop(k), name=k, row_dim=-2, log=False) for k in present}
    host["msa"] = {"mode": md, "n_rows": int(meta["msa"][0][-2]), "meta": meta, "parked": parked}
    facts["tp_host_inputs"] += f",msa:{md}"
    facts["tp_msa_host"] = f"{md}:S={int(meta['msa'][0][-2])}:keys={len(meta)}:parked={len(parked)}"


def _host(t, name: str):
    return C("MH").to_host(t.contiguous(), name=name)


def host_side_inputs(feats: dict, configs=None) -> dict:
    """Take pair-shaped features out of `feats` so that they stay in host memory."""
    TE = C("TE")
    N = int(feats["token_index"].shape[-1])
    if configs is not None:
        chunk = None
        # The row layout depends on the trunk's dynamic chunk size.
        if getattr(getattr(configs, "infer_setting", None), "dynamic_chunk_size", False):
            from protenix.model.protenix import Protenix

            chunk = Protenix._get_dynamic_chunk_size(_ConfigsOnly(configs), N)
        _bind_model(None, chunk, configs=configs)
    lay = layout_for(N)
    host: Dict[str, object] = {"N": N}
    facts = {"tp_host_inputs": "token_bonds"}
    if "token_bonds" in feats:
        host["token_bonds"] = _host(feats.pop("token_bonds"), "token_bonds")
    tkeys = tuple(k for k in TEMPLATE_PAIR_KEYS if k in feats and hasattr(feats[k], "dim") and feats[k].dim() >= 3)
    if tkeys:
        dense = {k: (feats[k] if feats[k].dim() == 4 else feats[k].unsqueeze(-1)) for k in tkeys}
        sl = TE.slice_template_inputs_to_rows(dense, lay, tkeys)
        host["template_rows"] = {
            k: _host(sl[k] if feats[k].dim() == 4 else sl[k].squeeze(-1), f"template_rows.{k}") for k in tkeys
        }
        for k in tkeys:
            feats.pop(k)
        del dense, sl
        facts["tp_host_inputs"] = "token_bonds,template_pair_rows"
        COUNTS["template_rows"] += 1
    elif "template_aatype" in feats and all(k in feats for k in TEMPLATE_PRECURSOR_KEYS):
        import torch

        arrs = {
            k: (feats[k].detach().cpu().numpy() if torch.is_tensor(feats[k]) else feats[k])
            for k in ("template_aatype",) + TEMPLATE_PRECURSOR_KEYS
        }
        prec = template_token_precursors(
            arrs["template_aatype"], arrs["template_atom_positions"], arrs["template_atom_mask"]
        )
        born = template_pair_rows(prec, lay.r0, lay.r1)
        host["template_rows"] = {k: _host(torch.from_numpy(born[k]), f"template_rows.{k}") for k in TEMPLATE_PAIR_KEYS}
        for k in TEMPLATE_PRECURSOR_KEYS:
            feats.pop(k)
        del arrs, prec, born
        C("EV").record_schedule(templ_pair_keys=",".join(TEMPLATE_PAIR_KEYS), templ_pair_rows=lay.R)
        facts["tp_host_inputs"] = "token_bonds,template_pair_rows"
        COUNTS["template_rows"] += 1
    # The pair-shaped constraint features are unused when all constraint embedders are off.
    if "constraint_feature" in feats and not constraint_embedders_enabled(configs):
        feats.pop("constraint_feature")
        facts["tp_host_inputs"] += ",constraint_feature_dropped"
    _msa_host_place(feats, host, facts)
    STATE.setdefault("host_inputs", {})[world()[1]] = host
    C("EV").record_schedule(**facts)
    return facts


def undo() -> None:
    while STATE["undo"]:
        STATE["undo"].pop()()
    STATE["installed"] = False
    dit_rollout_clear()
    for k in ("model", "layout", "host_inputs", "msa_hold", "host_facts", "weights_guarded", "kernel", "chunk"):
        STATE.pop(k, None)


def record() -> dict:
    lay = STATE.get("layout")
    return {
        "installed": bool(STATE["installed"]),
        "P": STATE["P"],
        "rank": STATE["rank"],
        "counts": dict(COUNTS),
        "replicated_bytes": dict(REPLICATED),
        "parks": {k: dict(v) for k, v in PARKS.items()},
        "rows": None if lay is None else {"r0": lay.r0, "r1": lay.r1, "N": lay.N, "align": getattr(lay, "align", None)},
    }
