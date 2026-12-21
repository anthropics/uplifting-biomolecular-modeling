"""Protenix-v2 diffusion module with the pair representation row-sharded across ranks.

Follows `protenix/model/modules/diffusion.py` `DiffusionConditioning` / `DiffusionModule` and
`modules/transformer.py` `DiffusionTransformer`.

The conditioned pair rows are built once per sampling run. Token attention is sharded by query rows,
and atom attention is replicated. All ranks adopt rank 0's final coordinates.
"""

import os
import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from opt_core.mem.rowpair import RowpairRefused
from opt_core.mem.rowpair import ckpt as CK
from opt_core.mem.rowpair import diffusion as D
from opt_core.mem.rowpair import dist as DI
from opt_core.mem.rowpair import sampler_hook as SH
from opt_core.mem.rowpair.evidence import record_schedule

from .relpos import relp_rows

__all__ = [
    "tp_prepare_cache", "tp_sample_diffusion", "report", "adopt_rank0_coordinates", "bias_cache_decision",
    "RANK_SPREAD_MAX_A", "ENV_BAND_W", "SAMPLER_HOOK_ENVS", "ENV_BIAS_CACHE_POLICY", "BIAS_CACHE_POLICIES",
    "ENV_BIAS_CACHE_DTYPE", "BIAS_CACHE_DTYPES", "bias_cache_dtype", "FIT_FRAC", "FIT_MARGIN_GB", "HEADROOM_FRAC",
    "ENV_DIT_ROWS", "DIT_ROWS_DEFAULT", "dit_rows_word",
]

WHAT = "protenix_opt.tp_bind.diffusion"
ENV_OP_TIMERS = "PTX_TP_OP_TIMERS"  # Set to 1 to log per-section denoiser timings.
ENV_BAND_W = D.ENV_BAND_W
SAMPLER_HOOK_ENVS = (SH.ENV,)
ATOM_KEYS = (
    "ref_pos", "ref_charge", "ref_mask", "ref_element", "ref_atom_name_chars", "atom_to_token_idx",
    "d_lm", "v_lm", "pad_info",
)
_REPORT: Dict[str, Dict[str, Any]] = {"modes": {}, "buffers": {}}


def report() -> Dict[str, Dict[str, Any]]:
    """Return the last sampling run's settings and buffer sizes on this rank."""
    return {k: dict(v) for k, v in _REPORT.items()}


def _buffer(name: str, t) -> None:
    if t is None:
        _REPORT["buffers"].pop(name, None)
    else:
        _REPORT["buffers"][name] = int(t.numel()) * int(t.element_size())


def _amp_off(fp32: bool):
    """Disable autocast when `fp32` is set, as upstream's `skip_amp` does."""
    return torch.autocast(device_type="cuda", enabled=False) if fp32 else _Null()


class _Null(object):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _up(t, fp32: bool):
    """Cast floating tensors to fp32 when `fp32` is set."""
    return t.to(torch.float32) if (fp32 and torch.is_floating_point(t) and t.dtype != torch.float32) else t


def tp_prepare_cache(
    cond_mod,
    input_feature_dict: Dict[str, Any],
    z_trunk_shard,
    layout,
    *,
    skip_amp: Optional[bool] = None,
    inplace_safe: bool = False,
    chunk_rows: Optional[int] = None,
):
    """Run `DiffusionConditioning.prepare_cache` on this rank's rows.

    Returns the conditioned pair shard `pair_z` [R, N, c_z].
    """
    DI.require_sharded(layout, f"{WHAT}.tp_prepare_cache")
    if skip_amp is None:
        raise RowpairRefused(f"{WHAT}.tp_prepare_cache: skip_amp must be passed (configs.skip_amp.sample_diffusion)")
    fp32 = bool(skip_amp)
    rows = int(chunk_rows) if chunk_rows else int(layout.B)
    r_max, s_max = int(cond_mod.relpe.r_max), int(cond_mod.relpe.s_max)

    def embed(z_rows, g0: int, g1: int):  # Embed pair rows g0:g1, as in upstream's diffusion.py 93-100.
        zc = _up(z_rows, fp32)
        rel = relp_rows(input_feature_dict, g0, g1, r_max, s_max)
        if rel.device != zc.device:
            rel = rel.to(zc.device)
        return cond_mod.linear_no_bias_z(cond_mod.layernorm_z(torch.cat([zc, cond_mod.relpe(rel)], dim=-1)))

    # Row-local pair transitions, as in upstream's diffusion.py 101-105.
    transitions = [lambda x, g0, g1: cond_mod.transition_z1(x), lambda x, g0, g1: cond_mod.transition_z2(x)]
    with _amp_off(fp32):
        probe = embed(z_trunk_shard[..., :1, :, :], layout.r0, layout.r0 + 1)  # Embed one row to get the output dtype.
        out = torch.empty(
            tuple(z_trunk_shard.shape[:-3]) + (layout.n_loc, layout.N, int(cond_mod.c_z)),
            dtype=probe.dtype,
            device=probe.device,
        )
        del probe
        pair_z = D.pair_cond_rows(
            embed, z_trunk_shard, layout, c_out=int(cond_mod.c_z), rows=rows, transitions=transitions, out=out
        )
    _REPORT["modes"]["prepare_cache"] = dict(
        mode="tp", rows=rows, skip_amp=fp32, dtype=str(pair_z.dtype), N=layout.N, P=layout.P, R=layout.n_loc
    )
    _buffer("pair_z(shard)", pair_z)
    return pair_z


def _atom_pair_cache(
    enc, feats: Dict[str, Any], pair_z_shard, layout, fp32: bool, band_rows: int, band_w: Optional[int]
):
    """Build the atom encoder's pair cache from the row-sharded pair tensor.

    Follows `transformer.py` 806-817; `primitives.broadcast_token_to_local_atom_pair`. Returns
    `(p_lm, c_l, plan)`.
    """
    from protenix.model.modules.primitives import rearrange_qk_to_dense_trunk
    from protenix.utils.torch_utils import autocasting_disable_decorator

    kw = {k: feats[k] for k in ATOM_KEYS}
    p_base, c_l = autocasting_disable_decorator(fp32)(enc.prepare_cache)(**kw, r_l=None, z=None, inplace_safe=False)
    a2t = feats["atom_to_token_idx"]
    idx_q, idx_k, _ = rearrange_qk_to_dense_trunk(
        a2t, a2t, dim_q=-1, dim_k=-1, n_queries=enc.n_queries, n_keys=enc.n_keys, compute_mask=False
    )
    valid = feats["pad_info"]["mask_trunked"].to(torch.bool)
    lead = (1,) * max(0, 4 - valid.dim())  # `band_plan` expects a batch dim, which Protenix omits at inference.
    plan = D.band_plan(
        idx_q.long().reshape(lead + tuple(idx_q.shape)),
        idx_k.long().reshape(lead + tuple(idx_k.shape)),
        valid.reshape(lead + tuple(valid.shape)),
        layout.N,
        max_w=band_w,
    )
    with _amp_off(fp32):
        proj = lambda zr: enc.linear_no_bias_z(enc.layernorm_z(_up(zr, fp32)))  # noqa: E731
        band, extras = D.pair_band_rows(proj, pair_z_shard, layout, plan, rows=band_rows)
        y = D.band_lookup(band, extras, plan)  # [1, n_blocks, n_q, n_k, c_atompair]
        del band, extras
        p_lm = p_base.unsqueeze(dim=-5) + (y[0] if lead else y)
        del y
    return p_lm, c_l, plan


def _sdpa(att, q, k, v, bias, q_len: int, inplace_safe: bool):
    """Run `primitives._attention` with queries zero-padded to `q_len`.

    Padding gives every rank the same query length.
    """
    from protenix.model.modules.primitives import _attention

    n = int(q.shape[-2])
    if 0 < n < q_len:
        pad = q_len - n
        q = torch.cat([q, q.new_zeros(tuple(q.shape[:-2]) + (pad, int(q.shape[-1])))], dim=-2)
        bias = torch.cat([bias, bias.new_zeros(tuple(bias.shape[:-2]) + (pad, int(bias.shape[-1])))], dim=-2)
    o = _attention(
        q=q,
        k=k,
        v=v,
        attn_bias=bias,
        use_efficient_implementation=att.use_efficient_implementation,
        inplace_safe=inplace_safe,
    )
    return o[..., :n, :] if n < q_len else o


def _block_fns(
    blk,
    dm,
    *,
    fusion: bool,
    q_len: int,
    inplace_safe: bool,
    bias_dtype: Optional[torch.dtype] = None,
    rows_core: Optional[str] = None,
    stock_q_rows: Optional[int] = None,
) -> "D.DiTBlockFns":
    """Build the callables that run one `DiffusionTransformerBlock` on row shards.

    Follows `transformer.py` 201-256, 303-353; `primitives.Attention` 718-880. If set, `rows_core`
    selects the attention kernel, with `_sdpa` as the fallback.
    """
    from protenix.model.utils import permute_final_dims

    apb = blk.attention_pair_bias
    att = apb.attention
    H = int(att.num_heads)

    def norm(a, s):
        return apb.layernorm_a(a=a, s=s)

    def kv(x):
        return att._prep_qkv(q_x=x, kv_x=x, apply_scale=True)

    def attn(x_q, qkv, bias_q, rows):
        g0, g1 = rows
        q, k, v = qkv
        b = bias_q.reshape((1,) * (q.dim() - bias_q.dim()) + tuple(bias_q.shape))
        o = _sdpa(att, q[..., g0:g1, :], k, v, b, q_len, inplace_safe)  # [*, H, rows, d]
        return att._wrap_up(o.transpose(-2, -3), x_q)

    def update(a, o, s, rows):
        r0, r1 = rows
        a_r, s_r = a[..., r0:r1, :], s[..., r0:r1, :]
        if inplace_safe:
            o *= torch.sigmoid(apb.linear_a_last(s_r))
            attn_out = o
            attn_out += a_r
        else:
            o = torch.sigmoid(apb.linear_a_last(s_r)) * o
            attn_out = o + a_r
        ff_out = blk.conditioned_transition_block(a=attn_out, s=s_r)
        return ff_out + attn_out

    if fusion:  # Fold the layernorm weight into a 1x1 conv, as in diffusion.py 465-467 + transformer.py 185-189.

        def bias(z_rows):
            w = (apb.linear_nobias_z.weight * apb.layernorm_z.weight[None, :])[:, :, None, None]
            zn = permute_final_dims(dm.normalize(z_rows.to(dtype=torch.float32)), [2, 0, 1]).contiguous()
            squeeze = zn.dim() == 3
            y = F.conv2d(zn.unsqueeze(0) if squeeze else zn, w)
            y = (y[0] if squeeze else y).movedim(-3, -1)
            return y if bias_dtype is None else y.to(dtype=bias_dtype)
    else:  # Unfused pair bias in fp32, as in transformer.py 191-194.

        def bias(z_rows):
            y = apb.linear_nobias_z(apb.layernorm_z(z_rows.to(dtype=torch.float32)))
            return y if bias_dtype is None else y.to(dtype=bias_dtype)

    ln = apb.layernorm_z
    # The fused path has no LayerNorm bias.
    bias_into = D.DitBias(
        engine=bias,
        ln_weight=getattr(ln, "weight", None),
        ln_bias=None if fusion else getattr(ln, "bias", None),
        weight=apb.linear_nobias_z.weight,
        linear_bias=None,
        eps=float(getattr(ln, "eps", 1e-5)),
    )
    if rows_core:
        stock_attn, stock_kv = attn, kv

        def kv(x):
            qkv = stock_kv(x)
            return D.DitKV(D.cast16(qkv[1]), D.cast16(qkv[2]), None, qkv)

        def q_fn(x_q):  # Leave q unscaled, since `dit_attention_rows` applies the D ** -0.5 scale.
            q = att.linear_q(x_q)
            return q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3)

        def out_fn(o, x_q):
            return att._wrap_up(o.view(o.shape[:-1] + (H, -1)), x_q)

        attn = D.dit_attention_rows(
            q_fn=q_fn,
            out_fn=out_fn,
            stock_fn=stock_attn,
            num_heads=H,
            core_word=rows_core,
            scale=None,
            stock_q_rows=stock_q_rows,
        )
    return D.DiTBlockFns(norm=norm, kv=kv, attn=attn, update=update, bias=bias, bias_into=bias_into)


class _Denoiser(object):
    """Denoiser as in `DiffusionModule.forward` (`diffusion.py` 331-600), with the pair representation row-sharded."""

    def __init__(
        self, dm, feats, pair_z_shard, p_lm, c_l, layout, sched,
        *,
        fp32: bool,
        fusion: bool,
        inplace_safe: bool,
        cache_dtype: Optional[torch.dtype] = None,
        rows_core: Optional[str] = None,
    ):
        self.dm, self.feats, self.pair_z, self.p_lm, self.c_l, self.layout, self.sched = (
            dm,
            feats,
            pair_z_shard,
            p_lm,
            c_l,
            layout,
            sched,
        )
        self.fp32, self.fusion, self.inplace_safe = fp32, fusion, inplace_safe
        q_rows = int(sched.q_rows)
        self.q_len = q_rows if 0 < q_rows < layout.Rmax else int(layout.Rmax)
        q_stock = int(getattr(sched, "q_rows_stock", 0) or 0)
        self.q_len_stock = q_stock if 0 < q_stock < layout.Rmax else int(layout.Rmax)
        self.cache_dtype = cache_dtype if bool(sched.bias_cache) else None
        self.rows_core = rows_core
        self.blocks = [
            _block_fns(
                b,
                dm,
                fusion=fusion,
                q_len=self.q_len_stock,
                inplace_safe=inplace_safe,
                bias_dtype=self.cache_dtype,
                rows_core=rows_core,
                stock_q_rows=self.q_len_stock if rows_core else None,
            )
            for b in dm.diffusion_transformer.blocks
        ]
        self.cache = D.PairBiasCache(enabled=bool(sched.bias_cache))
        self.calls = 0
        self.timers = {} if os.environ.get(ENV_OP_TIMERS, "") == "1" else None

    def _tick(self, name: str, t0: float) -> float:
        if self.timers is None:
            return 0.0
        torch.cuda.synchronize()
        t1 = time.time()
        self.timers[name] = self.timers.get(name, 0.0) + (t1 - t0)
        return t1

    def __call__(
        self,
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk=None,
        pair_z=None,
        p_lm=None,
        c_l=None,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        use_conditioning: bool = True,
        enable_efficient_fusion: bool = False,
    ):
        from protenix.model.utils import expand_at_dim

        dm, feats = self.dm, self.feats
        if bool(enable_efficient_fusion) != self.fusion:
            raise RowpairRefused(
                f"{WHAT}: enable_efficient_fusion={enable_efficient_fusion} at this step, but was {self.fusion} "
                "at the start of sampling"
            )
        if p_lm is None or c_l is None:
            raise RowpairRefused(
                f"{WHAT}: the atom-pair cache (p_lm, c_l) must be built once before sampling. Calling prepare_cache "
                "on a shard at each step is not supported."
            )
        synced = D.sync_replicated(x_noisy, "diffusion.x_noisy")  # Sync or check the noisy coordinates across ranks.
        if synced is not x_noisy:
            x_noisy.copy_(synced)  # Copy in place, since the sampling loop's update step reads this tensor.
        with _amp_off(self.fp32):
            t0 = self._tick("sync", time.time()) if self.timers is not None else 0.0
            x_noisy, t_hat_noise_level, s_inputs, s_trunk = (
                _up(t, self.fp32) for t in (x_noisy, t_hat_noise_level, s_inputs, s_trunk)
            )
            r_noisy = x_noisy / torch.sqrt(dm.sigma_data**2 + t_hat_noise_level**2)[..., None, None]
            # With inplace_safe=False, the cached pair shard isn't cloned, so nothing below may modify it.
            s_single, _ = dm.diffusion_conditioning(
                t_hat_noise_level=t_hat_noise_level,
                relp_feature=None,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=None,
                pair_z=self.pair_z,
                inplace_safe=False,
                use_conditioning=use_conditioning,
            )
            s_trunk_e = expand_at_dim(s_trunk, dim=-3, n=1)
            t0 = self._tick("cond", t0)
            a_token, q_skip, c_skip, p_skip = dm.atom_attention_encoder(
                feats["atom_to_token_idx"], feats["ref_pos"], feats["ref_charge"], feats["ref_mask"],
                feats["ref_atom_name_chars"], feats["ref_element"], feats["d_lm"], feats["v_lm"], feats["pad_info"],
                r_l=r_noisy,
                s=s_trunk_e,
                z=self.pair_z,
                p_lm=p_lm,
                c_l=c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
            a_token = a_token.to(dtype=torch.float32)
            t0 = self._tick("atom_enc", t0)
            if inplace_safe:
                a_token += dm.linear_no_bias_s(dm.layernorm_s(s_single))
            else:
                a_token = a_token + dm.linear_no_bias_s(dm.layernorm_s(s_single))
            a_token = D.diffusion_transformer_sharded(
                self.blocks,
                a_token.to(dtype=torch.float32),
                s_single.to(dtype=torch.float32),
                self.pair_z,
                self.layout,
                schedule=self.sched,
                bias_cache=self.cache,
            )
            a_token = dm.layernorm_a(a_token)
            t0 = self._tick("dit", t0)
            r_update = dm.atom_attention_decoder(
                atom_to_token_idx=feats["atom_to_token_idx"],
                a=a_token,
                q_skip=q_skip,
                c_skip=c_skip,
                p_skip=p_skip,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
            t0 = self._tick("atom_dec", t0)
            s_ratio = (t_hat_noise_level / dm.sigma_data)[..., None, None].to(r_update.dtype)
            x_denoised = (
                1 / (1 + s_ratio**2) * x_noisy
                + t_hat_noise_level[..., None, None] / torch.sqrt(1 + s_ratio**2) * r_update
            )
        self.calls += 1
        return x_denoised


def _sync_rng_from_rank0() -> str:
    """Broadcast rank 0's Python, NumPy and torch RNG state to every rank."""
    if not DI.is_dist():
        return "none"
    st = DI.broadcast_obj(CK.rng_state() if DI.world()[1] == 0 else None, src=0)
    if DI.world()[1] != 0:
        CK.set_rng_state(st)
    return "rank0"


def _refuse_hooks() -> None:
    for env in SAMPLER_HOOK_ENVS:
        if (os.environ.get(env) or "").strip():
            raise RowpairRefused(
                f"{WHAT}: {env}={os.environ[env]!r} is not supported because the Protenix sampling loop "
                "(generator.sample_diffusion) does not call sampler hooks"
            )


ENV_DIT_ROWS = "ROWPAIR_DIT_ROWS"
DIT_ROWS_DEFAULT = "big"
ENV_BIAS_CACHE_POLICY = "ROWPAIR_DIFF_BIAS_CACHE_POLICY"
BIAS_CACHE_POLICIES = ("fit", "headroom", "core")
ENV_BIAS_CACHE_DTYPE = "ROWPAIR_DIFF_BIAS_CACHE_DTYPE"
BIAS_CACHE_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
FIT_FRAC = 0.9  # Fraction of available GPU memory that the bias cache plus FIT_MARGIN_GB may use.
FIT_MARGIN_GB = 4.0
HEADROOM_FRAC = 0.8


def dit_rows_word() -> str:
    """Return the DiT row attention setting, or '' to use upstream attention."""
    w = (os.environ.get(ENV_DIT_ROWS) or DIT_ROWS_DEFAULT).strip().lower()
    return "" if w in ("engine", "off", "none", "stock", "0") else w


def bias_cache_dtype() -> torch.dtype:
    """Return the dtype for cached DiT pair biases (default fp16)."""
    word = (os.environ.get(ENV_BIAS_CACHE_DTYPE) or "fp16").strip().lower()
    if word not in BIAS_CACHE_DTYPES:
        raise RowpairRefused(
            f"{WHAT}: invalid {ENV_BIAS_CACHE_DTYPE} value {word!r}, expected one of {' | '.join(BIAS_CACHE_DTYPES)}"
        )
    return BIAS_CACHE_DTYPES[word]


def _agreed_min(v: int) -> int:
    if not DI.is_dist():
        return int(v)
    c = DI.comm()
    t = torch.tensor([int(v)], dtype=torch.int64, device=c.device)
    c.allreduce_(t, "min")
    return int(t.item())


def bias_cache_decision(layout, *, cache_bytes: int):
    """Decide whether to cache the per-block pair biases of the local query rows.

    Returns `(decision, label)`, where a decision of None defers to `DiffusionSchedule.decide`. All
    ranks agree on one decision.
    """
    pin = (os.environ.get(D.ENV_BIAS_CACHE) or "").strip().lower()
    if pin in ("0", "1", "on", "off"):
        return None, "env"
    policy = (os.environ.get(ENV_BIAS_CACHE_POLICY) or "fit").strip().lower()
    if policy not in BIAS_CACHE_POLICIES:
        raise RowpairRefused(
            f"{WHAT}: invalid {ENV_BIAS_CACHE_POLICY} value {policy!r}, expected one of "
            f"{' | '.join(BIAS_CACHE_POLICIES)}"
        )
    if policy == "core" or not torch.cuda.is_available():
        return None, policy
    if policy == "headroom":
        room = _agreed_min(int(torch.cuda.max_memory_allocated()) - int(torch.cuda.memory_allocated()))
        on = int(cache_bytes) <= int(room * HEADROOM_FRAC)
    else:
        free, _total = torch.cuda.mem_get_info()
        room = int(free) + int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
        room = _agreed_min(D.within_cap(room, cache_bytes))
        on = int(cache_bytes) + int(FIT_MARGIN_GB * 2**30) <= int(room * FIT_FRAC)
    return on, "%s:%s:%.1f/%.1fGiB" % (policy, "on" if on else "off", cache_bytes / 2**30, room / 2**30)


def tp_sample_diffusion(
    model,
    input_feature_dict: Dict[str, Any],
    s_inputs,
    s_trunk,
    z_trunk_shard,
    pair_z_shard,
    layout,
    N_sample: int,
    N_step: int,
    **kw,
):
    """Run Protenix's sampling loop with the row-sharded denoiser.

    Returns replicated coordinates `[N_sample, N_atom, 3]`.
    """
    DI.require_sharded(layout, f"{WHAT}.tp_sample_diffusion")
    _refuse_hooks()
    skip_amp = kw.pop("skip_amp", None)
    if skip_amp is None:
        raise RowpairRefused(f"{WHAT}.tp_sample_diffusion: skip_amp must be passed (configs.skip_amp.sample_diffusion)")
    fp32 = bool(skip_amp)
    inplace_safe = bool(kw.pop("inplace_safe", True))
    noise_schedule = kw.pop("noise_schedule", None)
    if kw:
        raise RowpairRefused(f"{WHAT}.tp_sample_diffusion: unknown arguments {sorted(kw)}")
    if pair_z_shard is None:
        raise RowpairRefused(
            f"{WHAT}.tp_sample_diffusion: pair_z shard is None (enable_diffusion_shared_vars_cache is off). It must "
            "be built by tp_prepare_cache before sampling."
        )
    guidance = model.configs.sample_diffusion.to_dict().get("guidance") or {}
    if guidance.get("enable"):
        raise RowpairRefused(
            f"{WHAT}.tp_sample_diffusion: guided sampling (sample_diffusion.guidance.enable) is "
            "not supported in multi-GPU runs"
        )
    dm = model.diffusion_module
    enc, dt = dm.atom_attention_encoder, dm.diffusion_transformer
    fusion = bool(getattr(model, "enable_efficient_fusion", False))
    B = int(layout.B)
    band_w = int(os.environ[ENV_BAND_W]) if (os.environ.get(ENV_BAND_W) or "").strip() else None
    H = int(dt.blocks[0].attention_pair_bias.n_heads)
    elt = 4 if fp32 else 2
    cache_dtype = bias_cache_dtype()
    cache_elt = torch.empty((), dtype=cache_dtype).element_size()
    cache_on, cache_word = bias_cache_decision(
        layout, cache_bytes=len(dt.blocks) * H * int(layout.Rmax) * int(layout.N) * cache_elt
    )
    rows_word = dit_rows_word()
    att0 = dt.blocks[0].attention_pair_bias.attention
    attn_core, _sel, rows_why = D.dit_rows_core(
        rows_word,
        dtype=torch.float32 if fp32 else torch.bfloat16,
        heads=H,
        head_dim=int(att0.c_hidden),
        samples=int(N_sample),
    )
    rows_core = rows_word if (attn_core == "kernel" or rows_word == "naive") else None
    sched = D.DiffusionSchedule.decide(
        layout,
        c_z=int(dm.c_z),
        c_in=2 * int(dm.c_z),
        c_cond=int(dm.c_z),
        H=H,
        S=int(N_sample),
        n_blocks=len(dt.blocks),
        c_pair=int(enc.c_atompair),
        elt=elt,
        cond_rows=B,
        bias_rows=B,
        q_rows=0,
        band_rows=B,
        bias_cache=cache_on,
        attn_core=attn_core,
    )
    dtype_word = str(cache_dtype).replace("torch.", "") if sched.bias_cache else "fp32:recompute"
    record_schedule(
        diff_bias_cache_policy=cache_word, diff_bias_cache_dtype=dtype_word, dit_rows_word=rows_word or "engine"
    )
    os.write(
        2,
        (
            f"[protenix-opt] TP-DIFF sampler_entry rank={layout.rank}/{layout.P} "
            f"diff_bias_cache={int(bool(sched.bias_cache))} diff_bias_cache_policy={cache_word} "
            f"diff_bias_cache_dtype={dtype_word} bias_rows={sched.bias_rows} q_rows={sched.q_rows} "
            f"dit_rows_word={rows_word or 'engine'} dit_rows_core={rows_core or 'engine'}({rows_why}) "
            f"dit_bias_word={D.dit_bias_word() if hasattr(D, 'dit_bias_word') else 'engine'} "
            f"N={layout.N} R={layout.n_loc}\n"
        ).encode(),
    )
    rng = _sync_rng_from_rank0()
    if noise_schedule is None:
        noise_schedule = model.inference_noise_scheduler(N_step=N_step, device=s_inputs.device, dtype=s_inputs.dtype)
    p_lm, c_l, plan = _atom_pair_cache(enc, input_feature_dict, pair_z_shard, layout, fp32, sched.band_rows, band_w)
    _buffer("p_lm", p_lm)
    denoise = _Denoiser(
        dm,
        input_feature_dict,
        pair_z_shard,
        p_lm,
        c_l,
        layout,
        sched,
        fp32=fp32,
        fusion=fusion,
        inplace_safe=inplace_safe,
        cache_dtype=cache_dtype,
        rows_core=rows_core,
    )
    _REPORT["modes"]["sample_diffusion"] = dict(
        mode="tp",
        skip_amp=fp32,
        N=layout.N,
        P=layout.P,
        R=layout.n_loc,
        N_sample=int(N_sample),
        N_step=int(N_step),
        fusion=fusion,
        bias_cache=bool(sched.bias_cache),
        rows=B,
        q_len=denoise.q_len,
        band_w=int(plan.W),
        band_w_need=int(plan.w_need),
        band_extra_rows=len(plan.extra_rows),
        rng_sync=rng,
    )
    record_schedule(diff_engine="protenix_v2", diff_fusion=int(fusion), diff_q_len=denoise.q_len, diff_rng_sync=rng)
    stock = getattr(type(model).sample_diffusion, "__wrapped__", type(model).sample_diffusion)
    # Pass pair_z=None so the loop's fp32 cast never copies the pair shard.
    try:
        coords = stock(
            model,
            denoise_net=denoise,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=None,
            pair_z=None,
            p_lm=p_lm,
            c_l=c_l,
            N_sample=N_sample,
            noise_schedule=noise_schedule,
            inplace_safe=inplace_safe,
            enable_efficient_fusion=fusion,
        )
    finally:
        rows_census = D.dit_rows_census() if hasattr(D, "dit_rows_census") else "none"
        bias_census = D.dit_bias_census() if hasattr(D, "dit_bias_census") else "none"
        record_schedule(
            diff_denoise_calls=denoise.calls,
            diff_bias_cache_bytes=denoise.cache.nbytes,
            dit_rows=rows_census,
            dit_bias=bias_census,
        )
        _REPORT["modes"]["sample_diffusion"]["denoise_calls"] = denoise.calls
        _REPORT["modes"]["sample_diffusion"]["dit_rows"] = rows_census
        os.write(
            2,
            (
                f"[protenix-opt] TP-DIFF sampler_done rank={layout.rank}/{layout.P} calls={denoise.calls} "
                f"N_sample={int(N_sample)} dit_rows={rows_census} dit_bias={bias_census} "
                f"cache_gib={denoise.cache.nbytes / 2**30:.2f} max_alloc_gib="
                f"{(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0:.2f}\n"
            ).encode(),
        )
        if denoise.timers is not None:
            os.write(
                2,
                (
                    f"[protenix-opt] TP-OPTIMERS sampler rank={layout.rank}/{layout.P} calls={denoise.calls} "
                    f"N_sample={int(N_sample)} bias_cache={int(bool(sched.bias_cache))} "
                    f"cache_gib={denoise.cache.nbytes / 2**30:.2f} q_len={denoise.q_len} "
                    + " ".join("%s=%.2f" % kv for kv in denoise.timers.items())
                    + "\n"
                ).encode(),
            )
        denoise.cache.clear()
        del denoise, p_lm, c_l
        _buffer("p_lm", None)
    return adopt_rank0_coordinates(coords)


RANK_SPREAD_MAX_A = 1.0  # Maximum cross-rank coordinate spread, in angstroms.


def adopt_rank0_coordinates(coords):
    """Return rank 0's coordinates on every rank, raising if the ranks diverged."""
    if not DI.is_dist():
        return coords
    mine = coords.detach().clone()
    synced = D.sync_replicated(coords, "diffusion.x_out", mode="bcast")
    spread = (mine.float() - synced.float()).abs().amax().reshape(1)
    DI.allreduce_(spread, op="max")
    spread_a = float(spread.item())
    record_schedule(diff_noise="bcast_rank0_state", diff_rank_spread_A=f"{spread_a:.3e}")
    _REPORT["modes"]["sample_diffusion"]["rank_spread_A"] = spread_a
    P, rank = DI.world()
    os.write(
        2,
        (
            f"[protenix-opt] TP-DIFF sampler_exit rank={rank}/{P} diff_noise=bcast_rank0_state "
            f"diff_rank_spread_A={spread_a:.3e} noise_sync={os.environ.get('ROWPAIR_DIFF_NOISE_SYNC', 'guard')} "
            f"(spread limit {RANK_SPREAD_MAX_A} A)\n"
        ).encode(),
    )
    if spread_a > RANK_SPREAD_MAX_A:
        raise RowpairRefused(
            f"{WHAT}: sampling diverged across ranks. The final coordinates differ by {spread_a:.3f} A "
            f"(diff_rank_spread_A), above the limit of {RANK_SPREAD_MAX_A} A."
        )
    return synced
