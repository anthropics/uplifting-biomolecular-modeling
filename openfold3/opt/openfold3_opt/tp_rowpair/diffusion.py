"""Run OpenFold3's diffusion sampler with the pair representation sharded by rows.

Adapts OpenFold3 code from `SampleDiffusion` / `DiffusionModule` (`structure/diffusion_module.py`),
`DiffusionConditioning` (`layers/diffusion_conditioning.py`), `DiffusionTransformer`
(`layers/diffusion_transformer.py`) and `NoisyPositionEmbedder.forward`'s
`convert_pair_rep_to_blocks(linear_z(layer_norm_z(zij)))`,
`core/utils/atom_attention_block_utils.py`. The row loops, schedules and collectives are in
opt_core, and this module holds OpenFold3's attribute paths, its atom-window index code and the
forward overrides.

During sampling, these forwards are replaced on the module instances:
- `DiffusionModule.forward` runs upstream's code after `xl_noisy` passes through `sync_replicated`.
- `DiffusionConditioning.forward` repeats upstream's code for the single half. The pair half is
  computed once per rollout on local rows.
- `DiffusionTransformer.forward` computes attention for this rank's query rows.
- `NoisyPositionEmbedder.forward` repeats upstream's code, but reads the token-pair term from the
  rollout's band. `atom_window_plan` repeats the index code of `convert_pair_rep_to_blocks`, and
  masking is upstream's `masked_fill_` / `atom_pair_mask` code.

No [N, N, c] tensor exists on any rank. Every rank draws random numbers in OpenFold3's order.
Chunked sampling (`rollout_drawn`, OpenFold3's code for Alg. 18) draws them for all
`no_rollout_samples` and slices them to the chunk.
"""

from __future__ import annotations

import math
import os
import time
import sys
from contextlib import contextmanager
from typing import Callable, Optional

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

# Maximum half-width, in tokens, of the pair tensor's diagonal band. Rows needed outside the band are broadcast whole.
ENV_BAND_W = "ROWPAIR_DIFF_BAND_W"
ENV_BAND_EXTRA_MAX = "ROWPAIR_DIFF_BAND_EXTRA_MAX"  # Warn if more than this many rows are broadcast whole.


class DiffusionRefused(RuntimeError):
    pass


class RolloutCache(object):
    """Step-invariant tensors and plans computed once per rollout on this rank."""

    __slots__ = ("lay", "schedule", "z_cond_loc", "bias_cache", "win", "plan", "plm_z", "steps", "rows_core")

    def __init__(self, lay, schedule, z_cond_loc, bias_cache, win, plan, plm_z, rows_core=None):
        self.lay, self.schedule, self.z_cond_loc, self.bias_cache = lay, schedule, z_cond_loc, bias_cache
        self.win, self.plan, self.plm_z = win, plan, plm_z
        self.steps = 0
        self.rows_core = rows_core


ENV_DIT_ROWS = "OF3TP_DIT_ROWS"
DIT_ROWS_DEFAULT = "big"


def dit_rows_word() -> str:
    """Return the requested DiT row-attention kernel, or an empty string for upstream's."""
    w = os.environ.get(ENV_DIT_ROWS, DIT_ROWS_DEFAULT).strip().lower()
    return "" if w in ("off", "engine", "0", "none", "stock") else w


def _c_in(ln) -> int:
    c = getattr(ln, "c_in", None)
    if c is None:
        return int(ln.weight.shape[-1])
    return int(c[0] if isinstance(c, (tuple, list)) else c)


_DECIDED_ROWS = [None]


def decide_schedule(dm, lay, no_rollout_samples: int, z_loc):
    """Choose the rollout's `DiffusionSchedule` and DiT row-attention kernel."""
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
    # `z_loc` may be a tensor or an offloaded shard, and both have a dtype.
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
    """Compute this rank's rows of z_cond, shape `[1, 1, n_loc, N, c_z]`.

    Follows the pair half of `DiffusionConditioning.forward` (`_embed_trunk_inputs` :151-156 +
    `_forward` :168-170).
    """
    D, T = C.seam("diffusion"), C.seam("trunk")
    token_mask = batch["token_mask"]

    def embed_fn(z_rows, g0, g1):
        relpos_zij = TR.relpos_rows(batch, g0, g1, dc.max_relative_idx, dc.max_relative_chain, dtype=z_rows.dtype)
        zij = torch.cat([z_rows, relpos_zij], dim=-1)
        return dc.linear_z(dc.layer_norm_z(zij))

    def transition_fn(l):  # Apply a Transition layer to a row block, as in `Transition.forward`.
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
    """Compute the replicated single conditioning for noise level `t`.

    Follows the single half of `DiffusionConditioning.forward` (`_embed_trunk_inputs` :158-165 +
    `_forward` :172-174).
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
    blk, mask, use_high_precision_attention: bool = False, _mask_trans: bool = True, rows_core=None, stock_q_rows=None
):
    """Build the `DiTBlockFns` callables for one `DiffusionTransformerBlock`.

    They adapt upstream's code, split into opt_core's stages, from
    `diffusion_transformer.py:150-187`, `attention_pair_bias.py:120-238`, `primitives/attention.py`
    `_prep_qkv` / `_attention` / `_wrap_up`.
    """
    F = C.fn("diffusion", "DiTBlockFns")
    apb = blk.attention_pair_bias
    mha = apb.mha
    H = int(mha.no_heads)
    attention = PS._attention_core()

    def norm(a, s):
        return apb.layer_norm_a(a, s) if apb.use_ada_layer_norm else apb.layer_norm_a(a)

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
        r0, r1 = rows
        s_rows = s[..., r0:r1, :]
        if apb.use_ada_layer_norm:
            o_rows = apb.sigmoid(apb.linear_ada_out(s_rows)) * o_rows
        a_rows = a[..., r0:r1, :] + o_rows
        trans_mask = (mask[..., r0:r1] if mask is not None else None) if _mask_trans else None
        return a_rows + blk.conditioned_transition(a=a_rows, s=s_rows, mask=trans_mask)

    def bias(z_rows):
        return apb.linear_z(apb.layer_norm_z(z_rows))

    D = C.seam("diffusion")
    bias_into = None
    if hasattr(D, "DitBias"):
        _ln = apb.layer_norm_z
        bias_into = D.DitBias(
            engine=bias,
            ln_weight=getattr(_ln, "weight", None),
            ln_bias=getattr(_ln, "bias", None),
            weight=apb.linear_z.weight,
            linear_bias=getattr(apb.linear_z, "bias", None),
            eps=float(getattr(_ln, "eps", 1e-5)),
        )
    if rows_core and hasattr(D, "dit_attention_rows"):
        stock_attn, stock_kv = attn, kv  # Capture upstream's versions before the names are rebound below.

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
    PS.refuse_kernel_flags("DiffusionTransformer", **flags)
    if dt.use_cross_attention:
        raise DiffusionRefused("DiffusionTransformer(use_cross_attention=True) is not supported with sharded pair rows")
    D = C.seam("diffusion")
    fns = [
        dit_block_fns(
            b,
            mask,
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
    """Token indices and masks of the atom windows.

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
    k_valid = (~invalid_mask_f).unsqueeze(-2)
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
    # Reuse the band width `need.W`, but add extra rows for padded query slots, which read row 0.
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
    print(f"[openfold3-opt rowpair] {note}", file=sys.stderr, flush=True)


def plm_from_band(band, extras, plan, win: AtomWindows):
    """Compute `convert_pair_rep_to_blocks(batch, zp, n_query, n_key)` from the band.

    Reads `zp[b, q_idx, k_idx]` from the band, then applies upstream's `masked_fill_` /
    `get_pair_atom_block_mask` / reshape / `* atom_pair_mask` statements.
    """
    from openfold3.core.utils.atom_attention_block_utils import get_pair_atom_block_mask

    plm = C.fn("diffusion", "band_lookup")(band, extras, plan)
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
    """Compute the atom encoder's token-pair term from the band of the z_cond shard.

    Returns `(win, plan, plm_z)`. Follows `NoisyPositionEmbedder.forward`
    (`sequence_local_atom_attention.py:254-257`).
    """
    D = C.seam("diffusion")
    enc = dm.atom_attn_enc
    npe = enc.noisy_position_embedder
    win = atom_window_plan(
        batch, tuple(int(v) for v in z_cond_loc.shape[:-3]), int(enc.n_query), int(enc.n_key), z_cond_loc.device
    )
    plan = band_plan_of(win, int(lay.N))
    # Compute upstream's `zij_trunk = self.linear_z(self.layer_norm_z(zij_trunk))` and extract the band.
    band, extras = D.pair_band_rows(
        lambda z_rows: npe.linear_z(npe.layer_norm_z(z_rows)), z_cond_loc, lay, plan, rows=rows
    )
    plm_z = plm_from_band(band, extras, plan, win)
    del band, extras
    return win, plan, plm_z


def noisy_position_embedder_forward_band(
    npe, cache: RolloutCache, batch, cl, plm, si_trunk, zij_trunk, rl, n_query, n_key
):
    """Embed noisy positions for the row-sharded diffusion rollout.

    Follows `NoisyPositionEmbedder.forward` (`sequence_local_atom_attention.py:242-264`), with
    upstream's code kept, except that the token-pair term is the rollout's `plm_z` and the
    `linear_r` projection avoids TF32 on GPU.
    """
    from openfold3.core.utils.atomize_utils import broadcast_token_feat_to_atoms

    si_trunk = npe.linear_s(npe.layer_norm_s(si_trunk))
    si_trunk = broadcast_token_feat_to_atoms(
        token_mask=batch["token_mask"],
        num_atoms_per_token=batch["num_atoms_per_token"],
        token_feat=si_trunk,
        token_dim=-2,
    )
    cl = cl + si_trunk
    # Add the precomputed token-pair term in place of upstream's `zij_trunk =
    # convert_pair_rep_to_blocks(linear_z(layer_norm_z(zij_trunk))); plm = plm + zij_trunk`.
    plm = plm + cache.plm_z
    # On GPU, apply `linear_r` elementwise because its matmul rounds a single sample's coordinates to TF32.
    ql = cl + ((rl[..., None] * npe.linear_r.weight.T).sum(-2) if rl.is_cuda else npe.linear_r(rl))
    return cl, plm, ql


def build_rollout_cache(dm, batch, z_loc, lay, no_rollout_samples: int, log=None) -> RolloutCache:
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
    """Swap in sharded forwards for the denoiser and three of its submodules within the context.

    Inside, `dm(...)` is upstream's `DiffusionModule.forward` on the shard, with those submodules
    reading from `cache`.
    """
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
        if synced is not xl_noisy:  # Copy rank 0's values in place so the sampler loop stays in sync.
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
        if cache.steps != n_steps:
            raise DiffusionRefused(f"the sharded denoiser ran {cache.steps} calls, expected {n_steps} (one per step)")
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
            except Exception:  # noqa: BLE001
                pass
            C.comm().log("[diffusion] statistics " + " ".join(f"{k}={v}" for k, v in words.items()))
        return out
    finally:
        cache.bias_cache.clear()
        del cache


def _drawn(draw, fn, chunk):
    return fn() if draw is None else draw.draw(fn, chunk)


def centre_random_augmentation_drawn(xl, atom_mask, scale_trans=1.0, draws=None, chunk=None, n_samples=None):
    """Center `xl`, then apply a random rotation and translation.

    Follows `diffusion_module.centre_random_augmentation` (suppl. Alg. 19), statements and RNG
    order verbatim.
    """
    from openfold3.core.model.structure import diffusion_module as _dm

    lead = tuple(xl.shape[:-2]) if draws is None else (int(xl.shape[0]), int(n_samples))
    rots = _drawn(draws, lambda: _dm.sample_rotations(shape=lead, dtype=xl.dtype, device=xl.device), chunk)
    trans = scale_trans * _drawn(draws, lambda: torch.randn((*lead, 3), dtype=xl.dtype, device=xl.device), chunk)
    mean_xl = torch.sum(xl * atom_mask[..., None], dim=-2, keepdim=True) / torch.sum(
        atom_mask[..., None], dim=-2, keepdim=True
    )
    pos_centered = xl - mean_xl
    # Unlike upstream, avoid `@` on GPU because it rounds a single sample's coordinates to TF32.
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
    """Run the denoising loop, drawing noise at the full sample shape.

    Follows `SampleDiffusion.forward`'s loop (suppl. Alg. 18, `diffusion_module.py:368-417`)
    statements verbatim.
    """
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
        # Upstream: xl = centre_random_augmentation(xl=xl, atom_mask=atom_mask).
        xl = centre_random_augmentation_drawn(xl=xl, atom_mask=atom_mask, draws=draws, chunk=chunk, n_samples=S_all)
        gamma = sd.gamma_0 if c_tau > sd.gamma_min else 0
        t = noise_schedule[tau] * (gamma + 1)
        # Draw noise as torch.randn_like(xl) at the S shape, sliced to the chunk, where S is `no_rollout_samples`.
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
