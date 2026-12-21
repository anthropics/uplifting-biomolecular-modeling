# Parts are from several files in Boltz's boltz/model/.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): runs that code on one GPU's rows of
# the pair representation.
"""Row-sharded Boltz-2 modules that read the trunk pair tensor, for multi-GPU runs.

The diffusion conditioning, the diffusion token transformer and the confidence module run on this
rank's rows of the pair tensor, `z_loc [1, R, N, 128]`, so no rank builds an `[N, N, c]` tensor.
Rank 0 returns the full `pae` and `pde` matrices as host tensors, and other ranks return their
own rows.

Block schedules and collectives come from `opt_core`, and what lives here is boltz 2.2.1's STATEMENT
of each module over a row block. Upstream's submodules run in upstream's order, with the `i` operand
of each pair operation sliced to the rows.

The code follows DiffusionConditioning.forward (diffusion_conditioning.py:83-116), the atom encoder
(encodersv2.py:299-414), AtomDiffusion.sample (diffusionv2.py:295-420), the token transformer
(transformersv2.py:97-139), AttentionPairBias (attentionv2.py:62-110), ConfidenceModule.forward
(confidencev2.py:109-240), ConfidenceHeads (confidencev2.py:275-495) and boltz's `compute_ptms`
(confidence_utils.py).
"""

from __future__ import annotations

import types
from typing import Any, Callable, Dict, Optional

TAG = "[boltz2-opt]"


def _rp():
    from boltz2_opt import rowpair as RP  # noqa: PLC0415

    return RP


def _core():
    RP = _rp()
    return types.SimpleNamespace(
        D=RP._core_mod("dist"),
        SH=RP._core_mod("shard"),
        DF=RP._core_mod("diffusion"),
        HD=RP._core_mod("heads"),
        EV=RP._core_mod("evidence"),
    )


def _count(key: str, n: int = 1) -> None:
    calls = _rp()._STATE["calls"]
    calls[key] = int(calls.get(key, 0)) + int(n)


def _refuse(msg: str):
    RP = _rp()
    return RP.Refused(f"{msg} (boltz2_opt.rowpair_heads, n_gpu={RP._STATE.get('P')})")


class _Ambient:
    """Saved autocast state that can be re-entered later."""

    __slots__ = ("device_type", "enabled", "dtype")

    def __init__(self, device):
        import torch

        self.device_type = "cuda" if getattr(device, "type", str(device)) == "cuda" else "cpu"
        try:
            self.enabled = bool(torch.is_autocast_enabled(self.device_type))
            self.dtype = torch.get_autocast_dtype(self.device_type)
        except TypeError:  # Fallback for torch before 2.4, whose autocast queries take no device type.
            self.enabled = bool(
                torch.is_autocast_enabled() if self.device_type == "cuda" else torch.is_autocast_cpu_enabled()
            )
            self.dtype = (
                torch.get_autocast_gpu_dtype() if self.device_type == "cuda" else torch.get_autocast_cpu_dtype()
            )

    def enter(self):
        import torch

        return torch.autocast(self.device_type, dtype=self.dtype, enabled=self.enabled)

    def out_dtype(self, like):
        return self.dtype if self.enabled else like.dtype


def _unwrapped(mod, what: str):
    if hasattr(mod, "_orig_mod"):
        raise _refuse(
            f"{what} is a compiled module (torch.compile), which is not supported with row sharding. Use --n_gpu "
            "1 to run compiled modules"
        )
    return mod


class ZCondRows:
    """Row-sharded replacement for upstream's `token_trans_bias` tensor.

    Holds the conditioned pair rows `z_loc [1, R, N, token_z]` and the per-layer bias projections.
    """

    __slots__ = ("z_loc", "lay", "bias_layers", "amb", "c_z", "c_in")

    def __init__(self, z_loc, lay, bias_layers, amb, c_z: int, c_in: int):
        self.z_loc, self.lay, self.bias_layers, self.amb, self.c_z, self.c_in = (
            z_loc,
            lay,
            bias_layers,
            amb,
            int(c_z),
            int(c_in),
        )

    def float(self):  # Upstream calls `.float()` on `token_trans_bias`.
        return self

    @property
    def shape(self):
        raise _refuse(
            "ZCondRows.shape: the original DiffusionTransformer cannot use the row-sharded conditioned pair because "
            "HEADS['sample_sharded'] is not enabled"
        )


def _atom_encoder_banded(enc, feats, s_trunk, z_loc, lay, C, band_rows: Optional[int]):
    """Run the atom encoder with z_to_p read from a diagonal band of the pair rows.

    Repeats the code of upstream's AtomEncoder.forward (encodersv2.py:299-414,
    `structure_prediction=True`).
    """
    import torch
    from functools import partial
    from torch.nn.functional import one_hot
    from boltz.model.modules.encodersv2 import get_indexing_matrix, single_to_keys

    with torch.autocast("cuda", enabled=False):
        B, N, _ = feats["ref_pos"].shape
        atom_mask = feats["atom_pad_mask"].bool()
        atom_ref_pos = feats["ref_pos"]
        atom_uid = feats["ref_space_uid"]
        atom_feats = [atom_ref_pos, feats["ref_charge"].unsqueeze(-1), feats["ref_element"]]
        if not enc.use_no_atom_char:
            atom_feats.append(feats["ref_atom_name_chars"].reshape(B, N, 4 * 64))
        if enc.use_atom_backbone_feat:
            atom_feats.append(feats["atom_backbone_feat"])
        if enc.use_residue_feats_atoms:
            res_feats = torch.cat(
                [feats["res_type"], feats["modified"].unsqueeze(-1), one_hot(feats["mol_type"], num_classes=4).float()],
                dim=-1,
            )
            atom_to_token = feats["atom_to_token"].float()
            atom_res_feats = torch.bmm(atom_to_token, res_feats)
            atom_feats.append(atom_res_feats)
        atom_feats = torch.cat(atom_feats, dim=-1)
        c = enc.embed_atom_features(atom_feats)
        W, H = enc.atoms_per_window_queries, enc.atoms_per_window_keys
        B, N = c.shape[:2]
        K = N // W
        keys_indexing_matrix = get_indexing_matrix(K, W, H, c.device)
        to_keys = partial(single_to_keys, indexing_matrix=keys_indexing_matrix, W=W, H=H)
        atom_ref_pos_queries = atom_ref_pos.view(B, K, W, 1, 3)
        atom_ref_pos_keys = to_keys(atom_ref_pos).view(B, K, 1, H, 3)
        d = atom_ref_pos_keys - atom_ref_pos_queries
        d_norm = torch.sum(d * d, dim=-1, keepdim=True)
        d_norm = 1 / (1 + d_norm)
        atom_mask_queries = atom_mask.view(B, K, W, 1)
        atom_mask_keys = to_keys(atom_mask.unsqueeze(-1).float()).view(B, K, 1, H).bool()
        atom_uid_queries = atom_uid.view(B, K, W, 1)
        atom_uid_keys = to_keys(atom_uid.unsqueeze(-1).float()).view(B, K, 1, H).long()
        v = (atom_mask_queries & atom_mask_keys & (atom_uid_queries == atom_uid_keys)).float().unsqueeze(-1)
        p = enc.embed_atompair_ref_pos(d) * v
        p = p + enc.embed_atompair_ref_dist(d_norm) * v
        p = p + enc.embed_atompair_mask(v) * v
        q = c
        atom_to_token = feats["atom_to_token"].float()
        s_to_c = enc.s_to_c_trans(s_trunk.float())
        s_to_c = torch.bmm(atom_to_token, s_to_c)
        c = c + s_to_c.to(c)
        tok = atom_to_token.argmax(dim=-1)
        has_tok = atom_to_token.sum(dim=-1) > 0
        q_idx = tok.view(B, K, W)
        q_ok = has_tok.view(B, K, W)
        k_idx = to_keys(tok.unsqueeze(-1).float()).view(B, K, H).long()
        k_ok = to_keys(has_tok.unsqueeze(-1).float()).view(B, K, H) > 0.5
        pair_valid = q_ok.unsqueeze(-1) & k_ok.unsqueeze(-2)  # [B, K, W, H]
        plan = C.DF.band_plan(q_idx, k_idx, pair_valid, int(lay.N), max_w=None)
        band, extras = C.DF.pair_band_rows(lambda zr: enc.z_to_p_trans(zr.float()), z_loc, lay, plan, rows=band_rows)
        z_to_p = C.DF.band_lookup(band, extras, plan)  # [B, K, W, H, atom_z]
        del band, extras
        z_to_p = torch.where(pair_valid.unsqueeze(-1), z_to_p, z_to_p.new_zeros(()))
        calls = _rp()._STATE["calls"]
        calls["band_W"] = int(plan.W)
        calls["band_extra_rows"] = len(plan.extra_rows)
        p = p + z_to_p.to(p)
        del z_to_p
        p = p + enc.c_to_p_trans_q(c.view(B, K, W, 1, c.shape[-1]))
        p = p + enc.c_to_p_trans_k(to_keys(c).view(B, K, 1, H, c.shape[-1]))
        p = p + enc.p_mlp(p)
    return q, c, p, to_keys


def diffusion_conditioning_rows(model, T) -> Dict[str, Any]:
    """Run `DiffusionConditioning.forward` (diffusion_conditioning.py:83-116) on the trunk rows.

    The returned `token_trans_bias` is a ZCondRows, not a tensor.
    """
    import torch

    RP = _rp()
    C = _core()
    lay = C.D.require_sharded(T.lay, "diffusion_conditioning_rows")
    dc = model.diffusion_conditioning
    pc, enc = dc.pairwise_conditioner, dc.atom_encoder
    feats, z_loc = T.feats, T.z_loc
    amb = _Ambient(z_loc.device)
    R, N, c_z = int(z_loc.shape[-3]), int(z_loc.shape[-2]), int(z_loc.shape[-1])
    c_in = int(pc.dim_pairwise_init_proj[0].normalized_shape[0])
    c_cond = int(pc.dim_pairwise_init_proj[1].out_features)
    L = len(dc.token_trans_proj_z)
    H = int(dc.token_trans_proj_z[0][1].out_features)
    c_pair = int(enc.z_to_p_trans[1].out_features)
    sched = C.DF.DiffusionSchedule.decide(
        lay, c_z=c_z, c_in=c_in, c_cond=c_cond, H=H, S=1, n_blocks=L, c_pair=c_pair, elt=int(z_loc.element_size())
    )

    def embed(z_rows, g0: int, g1: int):
        # Input projection of PairwiseConditioning.forward (encodersv2.py:210-218) for rows [g0, g1).
        # Relative position encoding for these rows, as in boltz2.py:424.
        rel = RP._relpos_rows(model.rel_pos, feats, g0, g1)
        z = torch.cat((z_rows, rel), dim=-1)
        _count("zcond_blocks")
        return pc.dim_pairwise_init_proj(z)

    transitions = [(lambda x, g0, g1, t=t: t(x)) for t in pc.transitions]
    plan = T.zplan
    plan.park_now()  # Offload the trunk rows to host before allocating `zc`, to save GPU memory.
    src = plan.source()
    zc = torch.empty((1, R, N, c_cond), dtype=amb.out_dtype(z_loc), device=z_loc.device)
    C.DF.pair_cond_rows(embed, src, lay, c_out=c_cond, rows=sched.cond_rows, transitions=transitions, out=zc)

    q, c, p, to_keys = _atom_encoder_banded(enc, feats, T.s, zc, lay, C, sched.band_rows)
    atom_enc_bias = torch.cat([layer(p) for layer in dc.atom_enc_proj_z], dim=-1)
    atom_dec_bias = torch.cat([layer(p) for layer in dc.atom_dec_proj_z], dim=-1)
    C.EV.record_schedule(diff_cond="rows", diff_z_to_p="band")
    return {
        "q": q,
        "c": c,
        "to_keys": to_keys,
        "atom_enc_bias": atom_enc_bias,
        "atom_dec_bias": atom_dec_bias,
        "token_trans_bias": ZCondRows(zc, lay, list(dc.token_trans_proj_z), amb, c_z, c_in),
    }


def _check_dit_contract(layers) -> None:
    """Reject token-transformer layers that don't have upstream's module layout."""
    from torch import nn

    for i, ly in enumerate(layers):
        apb = getattr(ly, "pair_bias_attn", None)
        if apb is None or type(apb).__name__ != "AttentionPairBias":
            raise _refuse(
                f"dit_contract: token_transformer.layers[{i}].pair_bias_attn is "
                f"{type(apb).__name__}, not AttentionPairBias"
            )
        for a in ("proj_q", "proj_k", "proj_v", "proj_g", "proj_o"):
            if not isinstance(getattr(apb, a, None), nn.Linear):
                raise _refuse(
                    f"dit_contract: token_transformer.layers[{i}].pair_bias_attn.{a} is "
                    f"{type(getattr(apb, a, None)).__name__}, not nn.Linear (another optimization replaced the "
                    "projections used by the row-sharded code)"
                )
        if getattr(apb, "compute_pair_bias", True) or any(
            isinstance(m, (nn.Linear, nn.LayerNorm)) for m in apb.proj_z.modules()
        ):
            raise _refuse(
                f"dit_contract: token_transformer.layers[{i}].pair_bias_attn.proj_z computes a pair "
                "bias (compute_pair_bias=True), but the token transformer expects precomputed biases "
                "from DiffusionConditioning"
            )
        for a in ("adaln", "output_projection", "transition", "post_lnorm"):
            if not isinstance(getattr(ly, a, None), nn.Module):
                raise _refuse(f"dit_contract: token_transformer.layers[{i}].{a} is missing")


def _dit_fns(C, ly, proj, amb: _Ambient, mask, multiplicity: int):
    """Build callables for one row-sharded DiffusionTransformerLayer (transformersv2.py:168-197).

    Attention follows AttentionPairBias (attentionv2.py:86-110) for local query rows.
    """
    import torch

    apb = ly.pair_bias_attn
    H, hd = int(apb.num_heads), int(apb.head_dim)

    def norm(a, s):
        return ly.adaln(a, s)

    def kv(x):
        B = x.shape[0]
        return apb.proj_k(x).view(B, -1, H, hd), apb.proj_v(x).view(B, -1, H, hd)

    core = _dit_rows_core()

    def attn_fp32(q, k, v, bias, g_logits, B):
        # Follows AttentionPairBias's own statement (attentionv2.py:97-110) in fp32.
        with torch.autocast("cuda", enabled=False):
            a_ = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
            a_ = a_ / (apb.head_dim**0.5) + bias.float()
            a_ = a_ + (1 - mask[:, None, None].float()) * -apb.inf
            a_ = a_.softmax(dim=-1)
            o = torch.einsum("bhij,bjhd->bihd", a_, v.float()).to(v.dtype)
        return g_logits.sigmoid() * o.reshape(B, -1, apb.c_s)

    def attn(x_q, kvp, bias_q, rows):
        k, v = kvp
        B = x_q.shape[0]
        q = apb.proj_q(x_q).view(B, -1, H, hd)
        bias = bias_q.repeat_interleave(multiplicity, 0)
        g = apb.proj_g(x_q)
        if core is not None and x_q.is_cuda:
            o = _dit_rows_served(core, apb, q, k, v, bias, mask, g, attn_fp32)
            if o is not None:
                return apb.proj_o(o)
        return apb.proj_o(attn_fp32(q, k, v, bias, g, B))

    def update(a, o_rows, s, rr):
        r0, r1 = rr
        s_r = s[..., r0:r1, :]
        b = ly.output_projection(s_r) * o_rows
        x = a[..., r0:r1, :] + b
        x = x + ly.transition(x, s_r)
        return ly.post_lnorm(x)

    def bias(z_rows):
        with amb.enter():  # Use the autocast state of DiffusionConditioning.forward:107-110.
            return proj(z_rows)

    return C.DF.DiTBlockFns(norm=norm, kv=kv, attn=attn, update=update, bias=bias)


DIT_CORE_ENV = "ROWPAIR_DIT_CORE"  # `apb_attn` (default) uses the bf16 Triton kernel, and `torch` the fp32 einsum.
_DIT_CORE: Dict[str, Any] = {
    "mod": None,
    "word": None,
    "why": None,
    "served": 0,
    "stock": 0,
    "refused": {},
    "checked": None,
}


def _dit_rows_core():
    """Resolve ROWPAIR_DIT_CORE once and return the kernel module or None."""
    if _DIT_CORE["word"] is not None:
        return _DIT_CORE["mod"]
    import os

    word = (os.environ.get(DIT_CORE_ENV, "") or "apb_attn").strip().lower()
    _DIT_CORE["word"] = word
    if word in ("torch", "0", "off"):
        return None
    if word != "apb_attn":
        raise _refuse(f"invalid {DIT_CORE_ENV} value {word!r}, expected apb_attn or torch (or unset)")
    try:
        import importlib

        mod = importlib.import_module("opt_core.attn.apb_core")
        mod.kernel()  # Load the kernel now so a load failure falls back to the fp32 path.
        _DIT_CORE["mod"] = mod
    except Exception as e:  # noqa: BLE001
        _DIT_CORE["why"] = f"{type(e).__name__}:{str(e)[:120]}"
    return _DIT_CORE["mod"]


def _dit_rows_served(core, apb, q, k, v, bias, mask, g, attn_fp32):
    """Run AttentionPairBias on the bf16 kernel, or return None if it rejects the call."""
    import torch

    B, H, hd = int(q.shape[0]), int(q.shape[2]), int(q.shape[3])
    dt = torch.bfloat16
    try:
        o = core.pair_bias_attention(
            q.to(dt).permute(0, 2, 1, 3),
            k.to(dt).permute(0, 2, 1, 3),
            v.to(dt).permute(0, 2, 1, 3),
            bias,
            mask,
            gate=g.to(dt),
            num_samples=B,
            num_heads=H,
            layout="shnd",
            inf=float(apb.inf),
        )
    except core.Unsupported as e:
        ev = str(getattr(e, "event", None) or type(e).__name__)
        _DIT_CORE["refused"][ev] = _DIT_CORE["refused"].get(ev, 0) + 1
        _DIT_CORE["stock"] += 1
        return None
    if _DIT_CORE["checked"] is None:
        ref = attn_fp32(q, k, v, bias, g, B)
        _DIT_CORE["checked"] = float((o.float() - ref.float()).abs().max())
    _DIT_CORE["served"] += 1
    return o.to(q.dtype)


def dit_core_report() -> Dict[str, Any]:
    word = _DIT_CORE["word"]
    state = (
        "off"
        if word is None
        else (
            "torch"
            if _DIT_CORE["mod"] is None and _DIT_CORE["why"] is None
            else ("on" if _DIT_CORE["mod"] is not None else "unavailable")
        )
    )
    return {
        "word": word,
        "state": state,
        "why": _DIT_CORE["why"],
        "served": int(_DIT_CORE["served"]),
        "stock": int(_DIT_CORE["stock"]),
        "refused": dict(_DIT_CORE["refused"]),
        "maxdiff_first_call": _DIT_CORE["checked"],
    }


# Fraction of free GPU memory the pair-bias cache may use if opt_core's default budget is too small.
BIAS_CACHE_FREE_FRAC = 0.80
BIAS_CACHE_MARGIN_B = 2 * 2**30  # Headroom subtracted from the pair-bias cache's memory budget.


def _bias_cache_from_free(C, lay, L: int, H: int, elt: int):
    """Return True if the bias cache exceeds opt_core's default budget but fits in free memory."""
    import os

    if (
        os.environ.get("ROWPAIR_DIFF_BIAS_CACHE", "").strip()
        or os.environ.get("ROWPAIR_DIFF_BIAS_CACHE_GB", "").strip()
    ):
        C.EV.record_schedule(diff_bias_cache_rule="core:pinned")
        return None
    P, N = int(lay.P), int(lay.N)
    r_max = max(int(lay.nrows(q)) for q in range(P)) if hasattr(lay, "nrows") else -(-N // P)
    need = int(L) * int(H) * r_max * N * int(elt)
    default_gb = float(getattr(C.DF, "BIAS_CACHE_GB_DEFAULT", 24.0))
    if need <= int(default_gb * 1e9):
        C.EV.record_schedule(diff_bias_cache_rule="core")
        return None
    try:
        # Collective: minimum free bytes over all ranks.
        free = (getattr(C.D, "agreed_free_bytes", None) or C.DF.agreed_free_bytes)()
    except Exception:  # noqa: BLE001
        free = None
    if free is None:
        C.EV.record_schedule(diff_bias_cache_rule="core:no_free_reading")
        return None
    ok = need <= int(BIAS_CACHE_FREE_FRAC * int(free)) - BIAS_CACHE_MARGIN_B
    C.EV.record_schedule(diff_bias_cache_rule=f"{'free' if ok else 'core'}:{need / 2**30:.1f}/{int(free) / 2**30:.1f}")
    return True if ok else None


def sample_sharded(model, T, **sample_kw) -> Dict[str, Any]:
    """Run AtomDiffusion.sample with the token transformer sharded by rows.

    All ranks return rank 0's coordinates.
    """
    RP = _rp()
    C = _core()
    lay = C.D.require_sharded(T.lay, "sample_sharded")
    cond = sample_kw.get("diffusion_conditioning")
    zc = cond.get("token_trans_bias") if isinstance(cond, dict) else None
    if not isinstance(zc, ZCondRows):
        raise _refuse(
            f"sample_sharded: diffusion_conditioning['token_trans_bias'] is {type(zc).__name__}, not the "
            "row-sharded conditioned pair (HEADS['diffusion_conditioning_rows'] and HEADS['sample_sharded'] "
            "must be enabled together)"
        )
    sm = model.structure_module
    score = _unwrapped(sm.score_model, "structure_module.score_model")
    tt = _unwrapped(score.token_transformer, "score_model.token_transformer")
    if "forward" in vars(tt):
        raise _refuse("sample_sharded: score_model.token_transformer.forward is already overridden on the instance")
    layers = list(tt.layers)
    L = len(layers)
    if L != len(zc.bias_layers):
        raise _refuse(
            f"sample_sharded: token_transformer has {L} layers, DiffusionConditioning projects "
            f"{len(zc.bias_layers)} pair biases"
        )
    if not getattr(tt, "pair_bias_attn", True):
        raise _refuse("sample_sharded: token_transformer.pair_bias_attn is False")
    _check_dit_contract(layers)
    H = int(layers[0].pair_bias_attn.num_heads)
    mult = int(sample_kw.get("multiplicity", 1) or 1)
    mps = sample_kw.get("max_parallel_samples")
    S = min(mult, int(mps)) if mps else mult  # Estimated samples per score-model call (see diffusionv2.py:383-385).
    cache_given = _bias_cache_from_free(C, lay, L, H, int(zc.z_loc.element_size()))
    sched = C.DF.DiffusionSchedule.decide(
        lay,
        c_z=zc.c_z,
        c_in=zc.c_in,
        c_cond=int(zc.z_loc.shape[-1]),
        H=H,
        S=S,
        n_blocks=L,
        c_pair=0,
        elt=int(zc.z_loc.element_size()),
        bias_cache=cache_given,
    )
    cache = C.DF.PairBiasCache(enabled=bool(sched.bias_cache))

    def token_transformer_rows(a, s, bias=None, mask=None, to_keys=None, multiplicity=1):
        # Replaces DiffusionTransformer.forward (transformersv2.py:97-139) with a row-sharded version.
        if bias is not zc:
            raise _refuse("token_transformer: bias is not the row-sharded conditioned pair of this sampling run")
        if to_keys is not None:
            raise _refuse(
                "token_transformer: to_keys was given (atom transformer), but only the token transformer is row-sharded"
            )
        blocks = [_dit_fns(C, ly, zc.bias_layers[i], zc.amb, mask, int(multiplicity)) for i, ly in enumerate(layers)]
        out = C.DF.diffusion_transformer_sharded(blocks, a, s, zc.z_loc, lay, schedule=sched, bias_cache=cache)
        _count("dit_layers_sharded", L)
        _count("dit_transformer_calls")
        _dc = dit_core_report()
        C.EV.record_schedule(
            dit_rows_core=(_dc["state"] if _dc["state"] != "on" else "apb_attn")
            + (f":{_dc['why']}" if _dc["why"] else ""),
            dit_rows_core_served=_dc["served"],
            dit_rows_core_stock=_dc["stock"],
            **(
                {"dit_rows_core_refused": ",".join(f"{k}:{n}" for k, n in sorted(_dc["refused"].items()))}
                if _dc["refused"]
                else {}
            ),
            **(
                {"dit_rows_core_maxdiff": round(_dc["maxdiff_first_call"], 5)}
                if _dc["maxdiff_first_call"] is not None
                else {}
            ),
        )
        return out

    if "preconditioned_network_forward" in vars(sm):
        raise _refuse(
            "sample_sharded: structure_module.preconditioned_network_forward is already overridden on the instance"
        )
    pnf = sm.preconditioned_network_forward

    policy = RP.sync_policy()

    def pnf_rank0_state(noised_atom_coords, sigma, network_condition_kwargs):
        # Sync the denoiser's input and output to rank 0's so ranks stay consistent.
        x0 = C.DF.sync_replicated(noised_atom_coords.contiguous(), "denoiser_state", mode=policy)
        if x0.data_ptr() != noised_atom_coords.data_ptr():
            noised_atom_coords.copy_(x0)
        _count("denoiser_state_" + policy)
        out = pnf(noised_atom_coords, sigma, network_condition_kwargs=network_condition_kwargs)
        out0 = C.DF.sync_replicated(out.contiguous(), "denoiser_out", mode=policy)
        _count("denoiser_out_" + policy)
        return out0

    tt.forward = token_transformer_rows
    sm.preconditioned_network_forward = pnf_rank0_state
    try:
        out = sm.sample(**sample_kw)
    finally:
        for obj, name in ((tt, "forward"), (sm, "preconditioned_network_forward")):
            try:
                delattr(obj, name)
            except AttributeError:
                pass
    x = out.get("sample_atom_coords")
    if x is not None:  # Broadcast rank 0's coordinates so all ranks score the same structure.
        mine = x.contiguous().clone()
        x0 = C.DF.sync_replicated(x.contiguous(), "sample_atom_coords", mode="bcast")
        spread = max(float(v) for v in C.D.comm().allgather_obj(float((mine - x0).abs().max())))
        del mine
        C.EV.record_schedule(diff_rank_spread_A=round(spread, 6))
        _count("sample_coords_rank0")
        if spread > SPREAD_MAX_A:
            raise _refuse(
                f"sample_sharded: coordinate spread across ranks is {spread:.3f} A, above the {SPREAD_MAX_A} A limit "
                "(diffusion states diverged because a replicated input differs across ranks)"
            )
        out["sample_atom_coords"] = x0
    C.EV.record_schedule(
        diff_dit="local_q_rows",
        diff_noise=("bcast_rank0_state+rng_state_bcast" if policy == "bcast" else "guard"),
        sync_policy=policy,
    )
    _release_zcond(zc, cache, C)
    return out


ZCOND_RELEASE_ENV = "ROWPAIR_ZCOND_RELEASE"


def _release_zcond(zc, cache, C) -> None:
    import os
    import torch

    word = (os.environ.get(ZCOND_RELEASE_ENV, "") or "1").strip().lower()
    if word in ("0", "off", "keep"):
        C.EV.record_schedule(zcond_released_gib="kept")
        return
    freed = 0
    z = getattr(zc, "z_loc", None)
    if isinstance(z, torch.Tensor):
        freed += int(z.numel()) * int(z.element_size())
        # Replace with an empty tensor so later reads fail instead of using stale data.
        zc.z_loc = torch.empty((0,), dtype=z.dtype, device=z.device)
        del z
    for attr in ("store", "rows", "blocks", "_rows"):
        store = getattr(cache, attr, None)
        if isinstance(store, dict) and store:
            for v in store.values():
                if isinstance(v, torch.Tensor):
                    freed += int(v.numel()) * int(v.element_size())
            store.clear()
        elif isinstance(store, list) and store:
            for v in store:
                if isinstance(v, torch.Tensor):
                    freed += int(v.numel()) * int(v.element_size())
            store.clear()
    rel = getattr(cache, "release", None) or getattr(cache, "clear", None)
    if callable(rel):
        try:
            rel()
        except Exception:  # noqa: BLE001
            pass
    C.EV.record_schedule(zcond_released_gib=round(freed / 2**30, 3))
    _count("zcond_released")


SPREAD_MAX_A = 1.0  # Maximum allowed difference between the ranks' final coordinates, in angstroms.


def _confidence_one(model, T, x_pred, C, i: int = 0):
    """Run ConfidenceModule.forward for one sample on this rank's pair rows."""
    import torch
    from boltz.data import const
    from boltz.model.layers.confidence_utils import compute_aggregated_metric, compute_frame_pred, tm_function

    RP = _rp()
    cm = model.confidence_module
    ch = cm.confidence_heads
    if not ch.token_level_confidence:
        raise _refuse(
            "confidence_rows: atom-level confidence heads (token_level_confidence=False) are not "
            "supported with n_gpu > 1"
        )
    lay = T.lay
    feats = T.feats
    z_loc = T.z_loc
    dev = z_loc.device
    N = int(lay.N)
    R = int(z_loc.shape[-3])
    r0 = int(lay.r0)
    multiplicity = 1
    # Single representations as in confidencev2.py:158-175, replicated on every rank.
    s_inputs = cm.s_inputs_norm(T.s_inputs)
    s = T.s
    if not cm.no_update_s:
        s = cm.s_norm(s)
    if cm.add_s_input_to_s:
        s = s + cm.s_input_to_s(s_inputs)
    s = s.repeat_interleave(multiplicity, 0)
    s_to_z_i = cm.s_to_z(s_inputs)
    s_to_z_j = cm.s_to_z_transpose(s_inputs)
    prod_i = cm.s_to_z_prod_in1(s_inputs) if cm.add_s_to_z_prod else None
    prod_j = cm.s_to_z_prod_in2(s_inputs) if cm.add_s_to_z_prod else None
    # Representative-atom coordinates [1, N, 3] (confidencev2.py:184-195).
    token_to_rep_atom = feats["token_to_rep_atom"].repeat_interleave(multiplicity, 0)
    if len(x_pred.shape) == 4:
        B, mult, NA, _ = x_pred.shape
        x_pred = x_pred.reshape(B * mult, NA, -1)
    x_pred_repr = torch.bmm(token_to_rep_atom.float(), x_pred)

    # Pair input for rows [g0, g1) (confidencev2.py:163-198).
    def embed(z_rows, g0: int, g1: int):
        z = cm.z_norm(z_rows)
        if cm.add_z_input_to_z:
            fr = RP._feats_rows(feats, g0, g1, dev)
            relative_position_encoding = RP._relpos_rows(cm.rel_pos, feats, g0, g1)
            z = z + relative_position_encoding
            z = z + cm.token_bonds(fr["token_bonds"].float())
            if cm.bond_type_feature:
                z = z + cm.token_bonds_type(fr["type_bonds"].long())
            z = z + cm.contact_conditioning(fr)
        z = z + s_to_z_i[:, g0:g1, None, :] + s_to_z_j[:, None, :, :]
        if cm.add_s_to_z_prod:
            z = z + cm.s_to_z_prod_out(prod_i[:, g0:g1, None, :] * prod_j[:, None, :, :])
        d = torch.cdist(x_pred_repr[:, g0:g1], x_pred_repr)
        distogram = (d.unsqueeze(-1) > cm.boundaries).sum(dim=-1).long()
        distogram = cm.dist_bin_pairwise_embed(distogram)
        z = z + distogram
        _count("conf_embed_rows")
        return z

    src, inplace = T.zplan.begin(i, lead_out=(1,), out_dtype=torch.float32)
    z = C.HD.embed_rows(embed, src, lay, lead_out=(1,), inplace=inplace, out_dtype=torch.float32)
    if callable(getattr(T.zplan, "retire", None)):
        # On the last sample, free any host copy of the trunk rows.
        C.EV.record_schedule(ztrunk_retire=str(T.zplan.retire(i)))
    mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    pair_mask = T.pair_mask
    stack = _unwrapped(cm.pairformer_stack, "confidence_module.pairformer_stack")
    s, zs = RP._presharded_stack(
        stack.layers, z[0], pair_mask[0], lay, bool(getattr(model, "use_kernels", False)), s=s, mask=mask
    )
    C.EV.record_schedule(conf_pairstack="inplace" if zs.data_ptr() == z.data_ptr() else "copy")
    z = zs.unsqueeze(0)  # Use the stack output without a residual (confidencev2.py:203-204).

    # Run ConfidenceHeads.forward (confidencev2.py:275-495) on this rank's rows.
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
    if ch.use_separate_heads:

        def _sep(intra, inter):
            def fn_rows(x_rows, g0, g1):
                is_same_chain = asym_id[:, g0:g1].unsqueeze(-1) == asym_id.unsqueeze(-2)
                is_different_chain = ~is_same_chain
                a = intra(x_rows) * is_same_chain.float().unsqueeze(-1)
                b = inter(x_rows) * is_different_chain.float().unsqueeze(-1)
                return b + a

            return fn_rows

        pae_fn = _sep(ch.to_pae_intra_logits, ch.to_pae_inter_logits)
        pde_fn = _sep(ch.to_pde_intra_logits, ch.to_pde_inter_logits)
    else:
        pae_fn = lambda x_rows, g0, g1: ch.to_pae_logits(x_rows)  # noqa: E731
        pde_fn = lambda x_rows, g0, g1: ch.to_pde_logits(x_rows)  # noqa: E731
    resolved_logits = ch.to_resolved_logits(s)
    plddt_logits = ch.to_plddt_logits(s)
    ligand_weight = 20
    non_interface_weight = 1
    interface_weight = 10
    token_type = feats["mol_type"]
    token_type = token_type.repeat_interleave(multiplicity, 0)
    is_ligand_token = (token_type == const.chain_type_ids["NONPOLYMER"]).float()
    plddt = compute_aggregated_metric(plddt_logits)
    token_pad_mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    complex_plddt = (plddt * token_pad_mask).sum(dim=-1) / token_pad_mask.sum(dim=-1)
    rb, _src = C.HD.conf_rows(N, 64)
    token_interface_mask = torch.empty_like(token_pad_mask)
    for g0 in range(0, N, rb):
        g1 = min(N, g0 + rb)
        d = torch.cdist(x_pred_repr[:, g0:g1], x_pred_repr)
        is_contact = (d < 8).float()
        is_different_chain = (asym_id[:, g0:g1].unsqueeze(-1) != asym_id.unsqueeze(-2)).float()
        token_interface_mask[:, g0:g1] = torch.max(
            is_contact * is_different_chain * (1 - is_ligand_token)[:, g0:g1].unsqueeze(-1), dim=-1
        ).values
        del d, is_contact, is_different_chain
    token_non_interface_mask = (1 - token_interface_mask) * (1 - is_ligand_token)
    iplddt_weight = (
        is_ligand_token * ligand_weight
        + token_interface_mask * interface_weight
        + token_non_interface_mask * non_interface_weight
    )
    complex_iplddt = (plddt * token_pad_mask * iplddt_weight).sum(dim=-1) / torch.sum(
        token_pad_mask * iplddt_weight, dim=-1
    )

    # Compute PAE rows and the compute_ptms (confidence_utils.py) statistics from per-row sums.
    _, mask_collinear_pred = compute_frame_pred(x_pred, feats["frames_idx"], feats, multiplicity, inference=True)
    mask_pad = token_pad_mask
    maski = mask_collinear_pred.reshape(-1, mask_collinear_pred.shape[-1])
    is_protein_token = (token_type == const.chain_type_ids["PROTEIN"]).float()
    asym_ids_list = torch.unique(asym_id).tolist()
    n_chain = len(asym_ids_list)
    n_stat = 4 + n_chain * n_chain
    num_bins = int((ch.to_pae_intra_logits if ch.use_separate_heads else ch.to_pae_logits).out_features)
    bin_width = 32.0 / num_bins
    end = 32.0
    pae_value = torch.arange(start=0.5 * bin_width, end=end, step=bin_width, device=dev).unsqueeze(0)
    N_res = mask_pad.sum(dim=-1, keepdim=True)
    tm_value = tm_function(pae_value, N_res).unsqueeze(1).unsqueeze(2)
    numden = torch.zeros((R, 2, n_stat), dtype=torch.float32, device=dev)
    pae_rows = torch.empty((1, R, N), dtype=torch.float32, device=dev)
    for i0, i1, zr in C.HD.logit_rows(lambda x: x, z, lay, rb, bins=num_bins):
        g0, g1 = r0 + i0, r0 + i1
        pae_logits = pae_fn(zr, g0, g1)
        pae_rows[:, i0:i1] = compute_aggregated_metric(pae_logits, end=32)
        probs = torch.nn.functional.softmax(pae_logits, dim=-1)
        tm_expected_value = torch.sum(probs * tm_value, dim=-1)
        del pae_logits, probs
        mi, pr, pc_ = maski[:, g0:g1, None], mask_pad[:, g0:g1, None], mask_pad[:, None, :]
        different = asym_id[:, None, :] != asym_id[:, g0:g1, None]
        masks = [
            mi * pc_ * pr,
            mi * different * pc_ * pr,
            mi
            * different
            * pc_
            * pr
            * (
                (is_ligand_token[:, g0:g1, None] * is_protein_token[:, None, :])
                + (is_protein_token[:, g0:g1, None] * is_ligand_token[:, None, :])
            ),
            mi * different * pc_ * pr * (is_protein_token[:, g0:g1, None] * is_protein_token[:, None, :]),
        ]
        masks += [
            mi * (asym_id[:, None, :] == idx1) * (asym_id[:, g0:g1, None] == idx2) * pc_ * pr
            for idx1 in asym_ids_list
            for idx2 in asym_ids_list
        ]
        for k, M in enumerate(masks):
            numden[i0:i1, 0, k] = torch.sum(tm_expected_value * M, dim=-1)[0]
            numden[i0:i1, 1, k] = torch.sum(M, dim=-1)[0]
        del tm_expected_value, masks
        _count("conf_pae_blocks")
    full = C.SH.unshard_rows(numden, lay)
    stats = torch.max(full[:, 0, :] / (full[:, 1, :] + 1e-5), dim=0).values
    del full, numden
    ptm, iptm, ligand_iptm, protein_iptm = (
        stats[0].reshape(1),
        stats[1].reshape(1),
        stats[2].reshape(1),
        stats[3].reshape(1),
    )
    pair_chains_iptm = {
        idx1: {idx2: stats[4 + a * n_chain + b].reshape(1) for b, idx2 in enumerate(asym_ids_list)}
        for a, idx1 in enumerate(asym_ids_list)
    }
    _count("conf_ptm_stats", n_stat)
    zt = None
    if not _pde_blocks_streamed():
        zt = RP._zT_rows(z, lay)
        _count("conf_transposes")
        zt += z
    pde_rows = torch.empty((1, R, N), dtype=torch.float32, device=dev)
    # Take the first distogram head, as in boltz2.py:598.
    pd_rows = T.pd_loc[:, :, :, 0] if T.pd_loc.dim() == 5 else T.pd_loc
    contacts = torch.zeros((1, 1, 1, int(pd_rows.shape[-1])), dtype=pd_rows.dtype).to(dev)
    contacts[:, :, :, :20] = 1.0
    cols = torch.arange(N, device=dev)
    sums = torch.zeros((4, 1), dtype=torch.float32, device=dev)
    sym_rows = (
        C.HD.logit_rows(lambda x: x, zt, lay, rb, bins=num_bins) if zt is not None else _zzT_row_blocks(z, lay, rb, C)
    )
    for i0, i1, xr in sym_rows:
        g0, g1 = r0 + i0, r0 + i1
        if i1 <= i0:
            continue
        pde_logits = pde_fn(xr, g0, g1)
        pde = compute_aggregated_metric(pde_logits, end=32)
        pde_rows[:, i0:i1] = pde
        pred_distogram_prob = torch.nn.functional.softmax(pd_rows[:, i0:i1], dim=-1).repeat_interleave(multiplicity, 0)
        prob_contact = (pred_distogram_prob * contacts).sum(-1)
        eye_rows = (
            (cols.unsqueeze(0) == torch.arange(g0, g1, device=dev).unsqueeze(1)).to(token_pad_mask.dtype).unsqueeze(0)
        )
        token_pad_pair_mask = token_pad_mask[:, g0:g1].unsqueeze(-1) * token_pad_mask.unsqueeze(-2) * (1 - eye_rows)
        token_pair_mask = token_pad_pair_mask * prob_contact
        sums[0] += (pde * token_pair_mask).sum(dim=(1, 2))
        sums[1] += token_pair_mask.sum(dim=(1, 2))
        token_interface_pair_mask = token_pair_mask * (asym_id[:, g0:g1].unsqueeze(-1) != asym_id.unsqueeze(-2))
        sums[2] += (pde * token_interface_pair_mask).sum(dim=(1, 2))
        sums[3] += token_interface_pair_mask.sum(dim=(1, 2))
        del pde_logits, pde, pred_distogram_prob, prob_contact, token_pair_mask, token_interface_pair_mask
        _count("conf_pde_blocks")
    del zt, sym_rows
    C.D.allreduce_(sums, "sum")
    complex_pde = sums[0] / sums[1]
    complex_ipde = sums[2] / (sums[3] + 1e-5)

    pae_full = C.D.gather_rows_to_rank0_host(pae_rows[0], lay)
    pde_full = C.D.gather_rows_to_rank0_host(pde_rows[0], lay)
    if pae_full is not None:
        _count("conf_host_matrices", 2)
        pae_out, pde_out = pae_full.unsqueeze(0), pde_full.unsqueeze(0)
    else:
        pae_out, pde_out = pae_rows, pde_rows
    C.EV.record_schedule(
        conf_z="rows",
        conf_heads="rows",
        conf_finish="rowsum",
        conf_gpde="rowsum",
        conf_pae_host="rank0",
        conf_pae_ranks="own_rows",
        conf_rows_block=int(rb),
    )
    out = dict(
        plddt_logits=plddt_logits,
        resolved_logits=resolved_logits,
        pde=pde_out,
        plddt=plddt,
        complex_plddt=complex_plddt,
        complex_iplddt=complex_iplddt,
        complex_pde=complex_pde,
        complex_ipde=complex_ipde,
        pae=pae_out,
        ptm=ptm,
        iptm=iptm,
        ligand_iptm=ligand_iptm,
        protein_iptm=protein_iptm,
        pair_chains_iptm=pair_chains_iptm,
    )
    if cm.return_latent_feats:
        out["s_conf"] = s
        out["z_conf"] = z
    return out


def _pde_blocks_streamed() -> bool:
    return bool(_rp()._sym_blocks_streamed())


def _zzT_row_blocks(z, lay, rb: int, C):
    """Yield `(i0, i1, block)` for each local row block of `z + z^T`.

    Every rank must exhaust the generator, since it runs collectives.
    """
    import torch

    P = int(getattr(lay, "P", 0) or 0) or int(C.D.comm().world)
    # Use the largest shard's row count, since all ranks need the same step.
    r_max = max(int(lay.nrows(q)) for q in range(P))
    step = max(1, min(int(rb), r_max))
    n = 0
    for i0, i1, zT_blk in C.D.transpose_blocks(z[0], lay, step=step):
        n += 1
        if i1 > i0:
            # Use a contiguous buffer, since transposed strides can change rounding in the PDE head.
            x = torch.empty_like(z[:, i0:i1])
            torch.add(z[:, i0:i1], zT_blk.unsqueeze(0), out=x)
            yield i0, i1, x
        else:
            yield i0, i1, None
    C.EV.record_schedule(pde_zT="blocks", conf_zT_blocks=int(n))
    _count("conf_transposes")


def _confidence_pass(model, T, x_pred, C, i: int):
    out = _confidence_one(model, T, x_pred, C, i)
    T.zplan.end(i, device_needed_next=False)
    return out


def confidence_rows(model, T, x_pred, multiplicity: int = 1, run_sequentially: bool = False) -> Dict[str, Any]:
    """Run ConfidenceModule.forward on the row-sharded trunk, one sample at a time.

    Outputs are concatenated as upstream does (confidencev2.py:120-152).
    """
    import torch

    C = _core()
    C.D.require_sharded(T.lay, "confidence_rows")
    multiplicity = int(multiplicity)
    _count("conf_samples", multiplicity)
    if multiplicity <= 1:
        return _confidence_pass(model, T, x_pred, C, 0)
    if x_pred.dim() == 4:
        x_pred = x_pred.reshape(-1, x_pred.shape[-2], x_pred.shape[-1])
    out_dicts = [
        _confidence_pass(model, T, x_pred[sample_idx : sample_idx + 1], C, sample_idx)
        for sample_idx in range(multiplicity)
    ]
    out_dict: Dict[str, Any] = {}
    for key in out_dicts[0]:
        if key != "pair_chains_iptm":
            out_dict[key] = torch.cat([out[key] for out in out_dicts], dim=0)
        else:
            pair_chains_iptm = {}
            for chain_idx1 in out_dicts[0][key]:
                chains_iptm = {}
                for chain_idx2 in out_dicts[0][key][chain_idx1]:
                    chains_iptm[chain_idx2] = torch.cat([out[key][chain_idx1][chain_idx2] for out in out_dicts], dim=0)
                pair_chains_iptm[chain_idx1] = chains_iptm
            out_dict[key] = pair_chains_iptm
    return out_dict


HEADS: Dict[str, Optional[Callable]] = {
    "diffusion_conditioning_rows": diffusion_conditioning_rows,
    "sample_sharded": sample_sharded,
    "confidence_rows": confidence_rows,
}
