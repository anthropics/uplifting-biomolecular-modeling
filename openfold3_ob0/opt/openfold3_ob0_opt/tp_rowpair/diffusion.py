"""Run OpenFold3's diffusion sampler with the pair conditioning split by rows across GPUs.

Follows `SampleDiffusion` / `DiffusionModule` (`structure/diffusion_module.py`),
`DiffusionConditioning` (`layers/diffusion_conditioning.py`), `DiffusionTransformer`
(`layers/diffusion_transformer.py`) and the token-pair term of `NoisyPositionEmbedder.forward`'s
`convert_pair_rep_to_blocks(linear_z(layer_norm_z(zij)))`,
`core/utils/atom_attention_block_utils.py`. The atom-window indexing and masking, the rest of
`NoisyPositionEmbedder.forward` and the single half of the conditioning repeat OpenFold3's code.

No rank holds a full `[N, N, c]` pair tensor. When samples run in chunks, the roll-out is
`rollout_drawn`, which repeats OpenFold3's code for AF3 Alg. 18.
"""

from __future__ import annotations

import math
import os
import time
import sys
from contextlib import contextmanager
from typing import Optional

import torch

from . import core as C
from . import pairstack as PS
from . import trunk as TR

C.register(
    "diffusion",
    (
        "DiffusionSchedule", "pair_cond_rows", "pair_bias_rows", "PairBiasCache", "DiTBlockFns", "dit_block_sharded",
        "diffusion_transformer_sharded", "band_plan", "pair_band_rows", "band_lookup", "sync_replicated", "BandPlan",
    ),
)

ENV_BAND_W = "ROWPAIR_DIFF_BAND_W"  # Max half-width, in tokens, of the diagonal pair band that atom attention reads.
ENV_BAND_EXTRA_MAX = "ROWPAIR_DIFF_BAND_EXTRA_MAX"  # Print a note when more pair rows than this fall outside the band.


class DiffusionRefused(RuntimeError):
    pass


class RolloutCache(object):
    """Step-invariant state that one rollout computes once on this rank."""

    __slots__ = ("lay", "schedule", "z_cond_loc", "bias_cache", "win", "plan", "plm_z", "steps", "rows_core")

    def __init__(self, lay, schedule, z_cond_loc, bias_cache, win, plan, plm_z, rows_core=None):
        self.lay, self.schedule, self.z_cond_loc, self.bias_cache = lay, schedule, z_cond_loc, bias_cache
        self.win, self.plan, self.plm_z = win, plan, plm_z
        self.steps = 0
        self.rows_core = rows_core


ENV_DIT_ROWS = "OF3TP_DIT_ROWS"
DIT_ROWS_DEFAULT = "big"


def dit_rows_word() -> str:
    """Return the requested DiT row attention kernel, or "" for upstream's `_attention`."""
    w = os.environ.get(ENV_DIT_ROWS, DIT_ROWS_DEFAULT).strip().lower()
    return "" if w in ("off", "engine", "0", "none", "stock") else w


def _c_in(ln) -> int:
    c = getattr(ln, "c_in", None)
    if c is None:
        return int(ln.weight.shape[-1])
    return int(c[0] if isinstance(c, (tuple, list)) else c)


_DECIDED_ROWS = [None]  # Row attention kernel chosen by the last `decide_schedule` call, or None.


def decide_schedule(dm, lay, no_rollout_samples: int, z_loc):
    """Choose the diffusion row-block schedule from OpenFold3's module dimensions."""
    D = C.seam("diffusion")
    dc, dt = dm.diffusion_conditioning, dm.diffusion_transformer
    apb0 = dt.blocks[0].attention_pair_bias
    npe = dm.atom_attn_enc.noisy_position_embedder
    attn_core, w = None, dit_rows_word()
    if w and hasattr(D, "dit_rows_core"):
        act_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else z_loc.dtype
        attn_core, _sel, why = D.dit_rows_core(
            w,
            dtype=act_dtype,
            heads=int(apb0.mha.no_heads),
            head_dim=int(apb0.mha.c_hidden),
            samples=int(no_rollout_samples),
            device=getattr(z_loc, "device", None),
        )
        C.comm().log(
            f"[diffusion] row attention kernel selection: word={w!r} act_dtype={str(act_dtype).rsplit('.', 1)[-1]} "
            f"attn_core={attn_core} ({why})"
        )
    _DECIDED_ROWS[0] = w if attn_core == "kernel" or w == "naive" else None
    kw = {} if attn_core is None else dict(attn_core=attn_core)
    # An offloaded `z_loc` has no `element_size()`, so use its dtype instead.
    return D.DiffusionSchedule.decide(
        lay,
        c_z=int(z_loc.shape[-1]),
        c_in=_c_in(dc.layer_norm_z),
        c_cond=int(dc.linear_z.out_features),
        H=int(apb0.mha.no_heads),
        S=int(no_rollout_samples),
        n_blocks=len(dt.blocks),
        c_pair=int(npe.linear_z.out_features),
        elt=int(torch.empty((), dtype=z_loc.dtype).element_size()),
        **kw,
    )


def conditioning_pair_rows(dc, batch, z_loc, lay, rows: Optional[int] = None):
    """Compute this rank's rows of the conditioning pair tensor, [1, 1, n_loc, N, c_z].

    Follows `DiffusionConditioning.forward` (`_embed_trunk_inputs` :141-149 + `_forward` :169-173),
    with OpenFold3's code as the callables.
    """
    D, T = C.seam("diffusion"), C.seam("trunk")
    token_mask = batch["token_mask"]

    def embed_fn(z_rows, g0, g1):
        relpos_zij = TR.relpos_rows(batch, g0, g1, dc.max_relative_idx, dc.max_relative_chain, dtype=z_rows.dtype)
        zij = torch.cat([z_rows, relpos_zij], dim=-1)
        return dc.linear_z(dc.layer_norm_z(zij))

    def transition_fn(l):
        def t(x_rows, g0, g1):
            return l._transition(
                x=x_rows, mask=T.pair_mask_rows(token_mask, g0, g1).unsqueeze(-1).to(dtype=x_rows.dtype)
            )

        return t

    return D.pair_cond_rows(
        embed_fn,
        z_loc,
        lay,
        c_out=int(dc.linear_z.out_features),
        rows=rows,
        transitions=[transition_fn(l) for l in dc.transition_z],
    )


def conditioning_single(dc, batch, t, si_input, si_trunk, chunk_size=None):
    """Compute the replicated single conditioning, which depends on the noise level.

    Follows `DiffusionConditioning.forward` (`_embed_trunk_inputs` :158-165 + `_forward` :172-174).
    """
    token_mask = batch["token_mask"]
    si = torch.cat([si_trunk, si_input], dim=-1)
    si = dc.linear_s(dc.layer_norm_s(si))
    n = 0.25 * torch.log(t / dc.sigma_data)
    n = dc.fourier_emb(n.unsqueeze(-1))
    si = si + dc.linear_n(dc.layer_norm_n(n)).unsqueeze(-2)
    for l in dc.transition_s:
        si = si + l(si, mask=token_mask, chunk_size=chunk_size)
    return si


def dit_block_fns(
    blk,
    mask,
    layer_norm_z,
    use_high_precision_attention: bool = False,
    _mask_trans: bool = True,
    rows_core=None,
    stock_q_rows=None,
):
    """Build the `DiTBlockFns` for one DiT block.

    Splits upstream's statements from `DiffusionTransformerBlock`
    (`diffusion_transformer.py:142-176`), `DiffusionAttentionPairBias`,
    `attention_pair_bias.py:212-330` and `primitives/attention.py` `_prep_qkv` / `_attention` /
    `_wrap_up` into the `norm`, `kv`, `attn`, `update` and `bias` stages. The transformer's shared
    `layer_norm_z` (`diffusion_transformer.py:246,303`) is applied to each row block of `z`.
    """
    F = C.fn("diffusion", "DiTBlockFns")
    apb = blk.attention_pair_bias
    mha = apb.mha
    H = int(mha.no_heads)
    attention = PS._attention_core()

    def norm(a, s):
        return apb.layer_norm_a(a, s)

    def kv(x):
        m = mask
        if m is None:
            m = x.new_ones(x.shape[:-1])
        batch_dims = x.shape[:-2]
        m = m.expand((*batch_dims, -1))
        mask_bias = (apb.inf * (m - 1))[..., None, None, :]
        k = mha.linear_k(x)
        v = mha.linear_v(x)
        k = k.view(k.shape[:-1] + (H, -1))
        v = v.view(v.shape[:-1] + (H, -1))
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        return k, v, mask_bias

    def attn(x_q, kv_, bias_q, rows):
        k, v, mask_bias = kv_
        q = mha.linear_q(x_q)
        q = q.view(q.shape[:-1] + (H, -1))
        q = q.transpose(-2, -3)
        q /= math.sqrt(mha.c_hidden)
        o = attention(q, k, v, [mask_bias, bias_q], use_high_precision=use_high_precision_attention)
        o = o.transpose(-2, -3)
        return mha._wrap_up(o, x_q)

    def update(a, o_rows, s, rows):
        # Gate, residual and transition on rows r0:r1, per DiffusionTransformerBlock.forward :160-187.
        r0, r1 = rows
        s_rows = s[..., r0:r1, :]
        o_rows = apb.sigmoid(apb.linear_ada_out(s_rows)) * o_rows
        a_rows = a[..., r0:r1, :] + o_rows
        trans_mask = (mask[..., r0:r1] if mask is not None else None) if _mask_trans else None
        return a_rows + blk.conditioned_transition(a=a_rows, s=s_rows, mask=trans_mask)

    def bias(z_rows):
        return apb.linear_z(layer_norm_z(z_rows))

    D = C.seam("diffusion")
    bias_into = None
    if hasattr(D, "DitBias"):
        _ln = layer_norm_z
        bias_into = D.DitBias(
            engine=bias,
            ln_weight=getattr(_ln, "weight", None),
            ln_bias=getattr(_ln, "bias", None),
            weight=apb.linear_z.weight,
            linear_bias=getattr(apb.linear_z, "bias", None),
            eps=float(getattr(_ln, "eps", 1e-5)),
        )
    if rows_core and hasattr(D, "dit_attention_rows"):
        stock_attn, stock_kv = attn, kv

        def kv(x):  # noqa: F811
            k, v, mask_bias = stock_kv(x)
            return D.DitKV(D.cast16(k), D.cast16(v), mask, (k, v, mask_bias))

        def q_fn(x_q):
            q = mha.linear_q(x_q)
            q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3)
            return q / math.sqrt(mha.c_hidden)

        def out_fn(o, x_q):
            return mha._wrap_up(o.view(o.shape[:-1] + (H, -1)), x_q)

        attn = D.dit_attention_rows(
            q_fn=q_fn,
            out_fn=out_fn,
            stock_fn=stock_attn,
            num_heads=H,
            core_word=rows_core,
            scale=1.0,
            inf=float(apb.inf),
            stock_q_rows=stock_q_rows,
        )
    if bias_into is None:
        return F(norm=norm, kv=kv, attn=attn, update=update, bias=bias)
    return F(norm=norm, kv=kv, attn=attn, update=update, bias=bias, bias_into=bias_into)


def diffusion_transformer_rows(
    dt, a, s, z_cond_loc, mask, cache: RolloutCache, use_high_precision_attention=False, _mask_trans=True, **flags
):
    """Run the DiffusionTransformer with queries limited to this rank's rows."""
    PS.refuse_kernel_flags("DiffusionTransformer", **flags)
    if any(getattr(b, "use_cross_attention", False) for b in dt.blocks):
        raise DiffusionRefused(
            "DiffusionTransformer blocks with cross attention (n_query set) are not supported with sharded pair rows"
        )
    D = C.seam("diffusion")
    fns = [
        dit_block_fns(
            b,
            mask,
            dt.layer_norm_z,
            use_high_precision_attention=use_high_precision_attention,
            _mask_trans=_mask_trans,
            rows_core=getattr(cache, "rows_core", None),
            stock_q_rows=getattr(cache.schedule, "q_rows_stock", None),
        )
        for b in dt.blocks
    ]
    return D.diffusion_transformer_sharded(
        fns, a, s, z_cond_loc, cache.lay, schedule=cache.schedule, bias_cache=cache.bias_cache
    )


class AtomWindows(object):
    """Token indices for atom attention windows.

    Follows `convert_pair_rep_to_blocks`' index statements (`atom_attention_block_utils.py`).
    """

    __slots__ = (
        "batch_dims", "flat", "n_atom", "num_blocks", "pad", "q_idx", "k_idx", "key_block_idxs", "invalid_mask",
        "invalid_mask_f", "atom_mask_e", "pair_valid", "k_valid", "n_query", "n_key",
    )

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw[k])


def atom_window_plan(batch, lead_shape, n_query: int, n_key: int, device) -> AtomWindows:
    from openfold3.core.utils.atom_attention_block_utils import get_block_indices, get_query_block_padding

    atom_to_token_index = batch["atom_to_token_index"]
    atom_mask = batch["atom_mask"]
    batch_dims = tuple(lead_shape)
    n_atom = atom_to_token_index.shape[-1]
    flat_batch_size = int(math.prod(batch_dims))
    num_blocks = math.ceil(n_atom / n_query)
    pad_len_right_q = get_query_block_padding(n_atom=n_atom, n_query=n_query)
    atom_to_token_index_q = torch.nn.functional.pad(atom_to_token_index, (0, pad_len_right_q), value=0.0)
    q_indices = atom_to_token_index_q.reshape((flat_batch_size, num_blocks, n_query)).long()
    atom_mask_e = atom_mask.expand(*batch_dims, -1)
    key_block_idxs, invalid_mask = get_block_indices(atom_mask=atom_mask_e, n_query=n_query, n_key=n_key, device=device)
    atom_to_token_index_flat = atom_to_token_index.reshape(flat_batch_size, n_atom)
    key_block_idxs_flat = key_block_idxs.reshape(flat_batch_size, num_blocks * n_key)
    k_indices_flat = torch.gather(atom_to_token_index_flat, 1, key_block_idxs_flat.long())
    k_indices = k_indices_flat.reshape(flat_batch_size, num_blocks, n_key).long()
    invalid_mask_f = invalid_mask.reshape(flat_batch_size, num_blocks, n_key)
    q_real = (torch.arange(num_blocks * n_query, device=device) < n_atom).view(1, num_blocks, n_query, 1)
    k_valid = (~invalid_mask_f).unsqueeze(-2)  # [F, nb, 1, nk]
    shape4 = (flat_batch_size, num_blocks, n_query, n_key)
    return AtomWindows(
        batch_dims=batch_dims,
        flat=flat_batch_size,
        n_atom=int(n_atom),
        num_blocks=int(num_blocks),
        pad=int(pad_len_right_q),
        q_idx=q_indices,
        k_idx=k_indices,
        key_block_idxs=key_block_idxs,
        invalid_mask=invalid_mask,
        invalid_mask_f=invalid_mask_f,
        atom_mask_e=atom_mask_e,
        pair_valid=(q_real & k_valid).expand(shape4),
        k_valid=k_valid.expand(shape4),
        n_query=int(n_query),
        n_key=int(n_key),
    )


def band_plan_of(win: AtomWindows, N: int):
    D = C.seam("diffusion")
    env_int = C.fn("dist", "env_int")
    max_w = env_int(ENV_BAND_W, win.n_key - 1)
    emax = env_int(ENV_BAND_EXTRA_MAX, 256)
    need = D.band_plan(
        win.q_idx, win.k_idx, win.pair_valid, N, max_w=max_w, max_extra_rows=BAND_EXTRA_UNCAPPED, record=False
    )
    # Plan again with the same width to also cover padded queries, which read row 0.
    plan = D.band_plan(win.q_idx, win.k_idx, win.k_valid, N, max_w=need.W, max_extra_rows=BAND_EXTRA_UNCAPPED)
    note = band_extra_note(len(plan.extra_rows), emax, plan.W)
    if note:
        _note_once(note)
    return plan


BAND_EXTRA_UNCAPPED = 1 << 40
_NOTED = set()


def band_extra_note(n_extra: int, emax: int, W: int) -> Optional[str]:
    if int(n_extra) <= int(emax):
        return None
    return (
        f"NOTE diffusion band plan carries {int(n_extra)} whole pair rows outside the |k-q|<={int(W)} band (> "
        f"{ENV_BAND_EXTRA_MAX}={int(emax)}, advisory): continuing, but memory use grows with each of these rows. Set "
        f"{ENV_BAND_W}=<w> to widen the band."
    )


def _note_once(note: str) -> None:
    key = note.split(":")[0]
    if key in _NOTED:
        return
    _NOTED.add(key)
    print(f"[openfold3_ob0-opt rowpair] {note}", file=sys.stderr, flush=True)


def plm_from_band(band, extras, plan, win: AtomWindows):
    """Return atom-pair blocks gathered from `band`.

    Follows `convert_pair_rep_to_blocks(batch, zp, n_query, n_key)`.
    """
    from openfold3.core.utils.atom_attention_block_utils import get_pair_atom_block_mask

    plm = C.fn("diffusion", "band_lookup")(band, extras, plan)  # [F, nb, nq, nk, C]
    F_, nb, nq, nk = win.flat, win.num_blocks, win.n_query, win.n_key
    plm.masked_fill_(win.invalid_mask_f[..., None, :, None].expand((F_, nb, nq, nk, plm.shape[-1])), 0)
    atom_pair_mask = get_pair_atom_block_mask(
        atom_mask=win.atom_mask_e,
        num_blocks=nb,
        n_query=nq,
        n_key=nk,
        pad_len_right_q=win.pad,
        key_block_idxs=win.key_block_idxs,
        invalid_mask=win.invalid_mask,
    )
    plm = plm.reshape((*win.batch_dims, nb, nq, nk, plm.shape[-1]))
    plm = plm * atom_pair_mask.unsqueeze(-1)
    return plm


def atom_pair_term(dm, batch, z_cond_loc, lay, rows: Optional[int] = None):
    """Return `(win, plan, plm_z)`, where `plm_z` is the atom encoder's token-pair term.

    Follows `NoisyPositionEmbedder.forward` (`sequence_local_atom_attention.py:253-258`).
    """
    D = C.seam("diffusion")
    enc = dm.atom_attn_enc
    npe = enc.noisy_position_embedder
    win = atom_window_plan(
        batch, tuple(int(v) for v in z_cond_loc.shape[:-3]), int(enc.n_query), int(enc.n_key), z_cond_loc.device
    )
    plan = band_plan_of(win, int(lay.N))
    band, extras = D.pair_band_rows(
        lambda z_rows: npe.linear_z(npe.layer_norm_z(z_rows)), z_cond_loc, lay, plan, rows=rows
    )
    plm_z = plm_from_band(band, extras, plan, win)
    del band, extras
    return win, plan, plm_z


def noisy_position_embedder_forward_band(
    npe, cache: RolloutCache, batch, cl, plm, si_trunk, zij_trunk, rl, n_query, n_key
):
    """Run the noisy position embedder using the rollout's precomputed `plm_z`.

    Follows `NoisyPositionEmbedder.forward` (`sequence_local_atom_attention.py:199-264`), repeating
    upstream's code.
    """
    from openfold3.core.utils.atomize_utils import broadcast_token_feat_to_atoms
    from ..z_dtype import for_atoms

    si_trunk = npe.linear_s(npe.layer_norm_s(for_atoms(si_trunk)))
    si_trunk = broadcast_token_feat_to_atoms(
        token_mask=batch["token_mask"],
        num_atoms_per_token=batch["num_atoms_per_token"],
        token_feat=si_trunk,
        token_dim=-2,
    )
    cl = cl + si_trunk
    plm = plm + cache.plm_z
    # On GPU, apply `linear_r` elementwise because its matmul rounds a single sample's coordinates to TF32.
    ql = cl + ((rl[..., None] * npe.linear_r.weight.T).sum(-2) if rl.is_cuda else npe.linear_r(rl))
    return cl, plm, ql


def build_rollout_cache(dm, batch, z_loc, lay, no_rollout_samples: int, log=None) -> RolloutCache:
    """Build the step-invariant state for one rollout.

    Every rank must reach this call, since it runs collectives such as all_gather.
    """
    D = C.seam("diffusion")
    C.fn("dist", "require_sharded")(lay, "sample_diffusion_rows")
    t0 = time.time()
    sched = decide_schedule(dm, lay, no_rollout_samples, z_loc)
    z_cond_loc = conditioning_pair_rows(dm.diffusion_conditioning, batch, z_loc, lay, rows=sched.cond_rows)
    win, plan, plm_z = atom_pair_term(dm, batch, z_cond_loc, lay, rows=sched.band_rows)
    cache = RolloutCache(
        lay, sched, z_cond_loc, D.PairBiasCache(enabled=sched.bias_cache), win, plan, plm_z, rows_core=_DECIDED_ROWS[0]
    )
    (log or C.comm().log)(
        f"[diffusion] rollout N={lay.N} P={lay.P} rows {lay.r0}:{lay.r1} z_cond_loc={tuple(z_cond_loc.shape)} "
        f"{sched!r} band W={plan.W} (need {plan.w_need}) "
        f"extra_rows={list(plan.extra_rows)[:8]}{'...' if len(plan.extra_rows) > 8 else ''} "
        f"plm_z={tuple(plm_z.shape)} setup {time.time() - t0:.2f}s"
    )
    return cache


@contextmanager
def swapped_forward(module, fn):
    had = "forward" in module.__dict__
    prev = module.__dict__.get("forward")
    module.forward = fn
    try:
        yield module
    finally:
        if had:
            module.forward = prev
        else:
            del module.forward


@contextmanager
def sharded_denoiser(dm, cache: RolloutCache):
    D = C.seam("diffusion")
    dc, dt, npe = dm.diffusion_conditioning, dm.diffusion_transformer, dm.atom_attn_enc.noisy_position_embedder
    stock_forward = type(dm).forward

    def dm_forward(
        batch, xl_noisy, token_mask, atom_mask, t, si_input, si_trunk, zij_trunk, use_conditioning,
        chunk_size=None,
        **flags,
    ):
        use_high_precision_attention = bool(flags.pop("use_high_precision_attention", False))
        _mask_trans = bool(flags.pop("_mask_trans", True))
        PS.refuse_kernel_flags("DiffusionModule", **flags)
        if not use_conditioning:
            raise DiffusionRefused("DiffusionModule(use_conditioning=False) is not supported with sharded pair rows")
        synced = D.sync_replicated(xl_noisy, "diffusion.xl_noisy")
        if synced is not xl_noisy:  # Copy in place so the sampler loop continues from rank 0's state.
            xl_noisy.copy_(synced)
        cache.steps += 1
        return stock_forward(
            dm,
            batch=batch,
            xl_noisy=xl_noisy,
            token_mask=token_mask,
            atom_mask=atom_mask,
            t=t,
            si_input=si_input,
            si_trunk=si_trunk,
            zij_trunk=zij_trunk,
            use_conditioning=True,
            chunk_size=chunk_size,
            use_high_precision_attention=use_high_precision_attention,
            _mask_trans=_mask_trans,
            **{k: False for k in PS.KERNEL_FLAGS},
        )

    def dc_forward(batch, t, si_input, si_trunk, zij_trunk, use_conditioning, chunk_size=None):
        if getattr(dc, "chunk_size_tuner", None) is not None and chunk_size is not None:
            raise DiffusionRefused(
                "DiffusionConditioning.tune_chunk_size=true is not supported in multi-GPU "
                "runs, expected tune_chunk_size=false"
            )
        return conditioning_single(dc, batch, t, si_input, si_trunk, chunk_size=chunk_size), cache.z_cond_loc

    def dt_forward(a, s, z, mask=None, use_high_precision_attention=False, _mask_trans=True, **flags):
        if z is not cache.z_cond_loc:
            raise DiffusionRefused(
                f"DiffusionTransformer received z {tuple(z.shape)}, expected the rollout's z_cond shard"
            )
        return diffusion_transformer_rows(
            dt,
            a,
            s,
            z,
            mask,
            cache,
            use_high_precision_attention=use_high_precision_attention,
            _mask_trans=_mask_trans,
            **flags,
        )

    def npe_forward(batch, cl, plm, si_trunk, zij_trunk, rl, n_query, n_key):
        return noisy_position_embedder_forward_band(npe, cache, batch, cl, plm, si_trunk, zij_trunk, rl, n_query, n_key)

    with swapped_forward(dm, dm_forward), swapped_forward(dc, dc_forward), swapped_forward(
        dt, dt_forward
    ), swapped_forward(npe, npe_forward):
        yield dm


def sample_diffusion_rows(
    sd, batch, si_input, si_trunk, z_loc, lay, noise_schedule, no_rollout_samples,
    use_conditioning=True,
    chunk_size=None,
    _mask_trans=True,
    use_high_precision_attention=False,
    draws=None,
    chunk=None,
    **flags,
):
    PS.refuse_kernel_flags("SampleDiffusion", **flags)
    if not use_conditioning:
        raise DiffusionRefused("SampleDiffusion(use_conditioning=False) is not supported with sharded pair rows")
    dm = sd.diffusion_module
    k = int(no_rollout_samples) if chunk is None else int(chunk.stop - chunk.start)
    cache = build_rollout_cache(dm, batch, z_loc, lay, k)
    try:
        with sharded_denoiser(dm, cache):
            if draws is not None:
                out = rollout_drawn(
                    sd,
                    batch,
                    si_input,
                    si_trunk,
                    z_loc,
                    noise_schedule,
                    no_rollout_samples,
                    chunk_size=chunk_size,
                    use_high_precision_attention=use_high_precision_attention,
                    _mask_trans=_mask_trans,
                    draws=draws,
                    chunk=chunk,
                )
            else:
                out = sd(
                    batch=batch,
                    si_input=si_input,
                    si_trunk=si_trunk,
                    zij_trunk=z_loc,
                    noise_schedule=noise_schedule,
                    no_rollout_samples=no_rollout_samples,
                    use_conditioning=True,
                    chunk_size=chunk_size,
                    use_high_precision_attention=use_high_precision_attention,
                    _mask_trans=_mask_trans,
                    **{k: False for k in PS.KERNEL_FLAGS},
                )
        n_steps = int(len(noise_schedule) - 1)
        expected = n_steps + pocket_restart_steps(batch, n_steps)
        if cache.steps != expected:
            raise DiffusionRefused(
                f"the sharded denoiser ran {cache.steps} calls, expected {n_steps} steps plus "
                f"{expected - n_steps} pocket-restart steps"
            )
        bc = cache.bias_cache
        C.comm().log(
            f"[diffusion] rollout done: {cache.steps} steps x {int(no_rollout_samples)} samples; bias cache "
            f"{'on' if bc.enabled else 'off'} hits={bc.hits} misses={bc.misses} held={bc.nbytes / 1e9:.2f} GB"
        )
        D = C.seam("diffusion")
        if hasattr(D, "dit_rows_census"):
            words = dict(
                dit_rows=D.dit_rows_census(),
                dit_bias=D.dit_bias_census(),
                dit_rows_core=cache.rows_core or "engine",
                diff_bias_producer=os.environ.get("ROWPAIR_DIFF_BIAS", "") or "engine",
            )
            try:
                C.fn("evidence", "record_schedule")(**words)
            except Exception:  # noqa: BLE001  # Skip recording if opt_core lacks `record_schedule`.
                pass
            C.comm().log("[diffusion] statistics " + " ".join(f"{k}={v}" for k, v in words.items()))
        return out
    finally:
        cache.bias_cache.clear()
        del cache


def pocket_restart_steps(batch, n_steps: int) -> int:
    """Count denoiser calls in a pocket restart.

    Follows `SampleDiffusion.forward`'s pocket-conditioned restart (`diffusion_module.py:443-472`).
    """
    from openfold3.core.model.structure.pocket_constraints import _batch_scalar, _pocket_sampling_enabled

    if not _pocket_sampling_enabled(batch):
        return 0
    T = int(n_steps)
    start_frac = _batch_scalar(batch, "pocket_sampling_start_frac", float)
    start_step = max(0, min(T - 1, int(round(float(start_frac) * T))))
    return T - start_step


def _drawn(draw, fn, chunk):
    return fn() if draw is None else draw.draw(fn, chunk)


def centre_random_augmentation_drawn(xl, atom_mask, scale_trans=1.0, draws=None, chunk=None, n_samples=None):
    """Center, rotate and translate `xl` with the same random draws as an unchunked rollout.

    Follows `augmentation.centre_random_augmentation` (AF3 Alg. 19,
    `structure/augmentation.py:44-76`; re-exported by `diffusion_module`), statements and RNG order
    verbatim, except that on GPU the rotation is applied without a matmul.
    """
    from openfold3.core.model.structure import augmentation as _aug

    lead = tuple(xl.shape[:-2]) if draws is None else (int(xl.shape[0]), int(n_samples))
    rots = _drawn(draws, lambda: _aug.sample_rotations(shape=lead, dtype=xl.dtype, device=xl.device), chunk)
    trans = scale_trans * _drawn(draws, lambda: torch.randn((*lead, 3), dtype=xl.dtype, device=xl.device), chunk)
    mean_xl = torch.sum(xl * atom_mask[..., None], dim=-2, keepdim=True) / torch.sum(
        atom_mask[..., None], dim=-2, keepdim=True
    ).clamp(min=1)
    pos_centered = xl - mean_xl
    # Avoid `@` on GPU because it rounds a single sample's coordinates to TF32.
    turned = (
        (pos_centered[..., None, :] * rots[..., None, :, :]).sum(-1)
        if xl.is_cuda
        else pos_centered @ rots.transpose(-1, -2)
    )
    pos_out = turned + trans[..., None, :]
    pos_out = pos_out * atom_mask[..., None]
    return pos_out


def rollout_drawn(
    sd,
    batch,
    si_input,
    si_trunk,
    zij_trunk,
    noise_schedule,
    no_rollout_samples,
    chunk_size=None,
    use_high_precision_attention=False,
    _mask_trans=True,
    draws=None,
    chunk=None,
):
    """Run the rollout for the samples in `chunk`.

    Noise is drawn for all samples and then sliced, so chunking does not change a sample's noise.

    Follows `SampleDiffusion.forward` / `_sample_rollout`'s loop (AF3 Alg. 18,
    `diffusion_module.py:349-485`) statements verbatim.
    """
    from openfold3.core.model.structure.pocket_constraints import _pocket_sampling_enabled

    if _pocket_sampling_enabled(batch):
        raise DiffusionRefused(
            "pocket-conditioned queries (pocket_sampling_enabled) are not supported in the chunked sample loop"
        )
    atom_mask = batch["atom_mask"]
    batch_dim, num_atoms = atom_mask.shape[0], atom_mask.shape[-1]
    S_all = int(no_rollout_samples)
    if draws is None:
        chunk = slice(0, S_all)
    xl = noise_schedule[0] * _drawn(
        draws,
        lambda: torch.randn((batch_dim, S_all, num_atoms, 3), device=atom_mask.device, dtype=atom_mask.dtype),
        chunk,
    )
    for tau, c_tau in enumerate(noise_schedule[1:]):
        xl = centre_random_augmentation_drawn(xl=xl, atom_mask=atom_mask, draws=draws, chunk=chunk, n_samples=S_all)
        gamma = sd.gamma_0 if c_tau > sd.gamma_min else 0
        t = noise_schedule[tau] * (gamma + 1)
        noise = (
            sd.noise_scale
            * torch.sqrt(t**2 - noise_schedule[tau] ** 2)
            * _drawn(
                draws, lambda: torch.randn((batch_dim, S_all, *xl.shape[-2:]), device=xl.device, dtype=xl.dtype), chunk
            )
        )
        xl_noisy = xl + noise
        xl_denoised = sd.diffusion_module(
            batch=batch,
            xl_noisy=xl_noisy,
            token_mask=batch["token_mask"],
            atom_mask=atom_mask,
            t=t.to(xl_noisy.device),
            si_input=si_input,
            si_trunk=si_trunk,
            zij_trunk=zij_trunk,
            use_conditioning=True,
            chunk_size=chunk_size,
            use_high_precision_attention=use_high_precision_attention,
            _mask_trans=_mask_trans,
        )
        delta = (xl_noisy - xl_denoised) / t
        dt = c_tau - t
        xl = xl_noisy + sd.step_scale * dt * delta
    return xl
