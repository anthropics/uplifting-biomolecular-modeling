# Parts are from several files in Boltz's boltz/model/.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): splits the pair representation by
# rows across several GPUs.
"""Row-sharded tensor parallelism for Boltz-2 inference on several GPUs of one node.

Runs boltz 2.2.1's trunk with each rank holding rows [r0, r1) of the fp32 pair tensor z
[1, N, N, 128], from the pair init (boltz2.py:420-429) through recycling (boltz2.py:455), templates,
the MSA module, the Pairformer and the distogram head. Communication is in opt_core, and this file
restates each Boltz module over a row shard.

Line references are to boltz sites `stock/src/boltz/model/...`, such as TemplateV2Module.forward
(trunkv2.py:411-509), outer_product_mean.py:57-98 and pair_averaging.py:73-135.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

LEVERS = ("rowpair_tp",)
ENV_P = "BOLTZ_TP"
TAG = "[boltz2-opt]"
MODEL_MODULE = "boltz.model.models.boltz2"
_CENSUS: Dict[str, Any] = {}


def _mark(stage: str) -> None:
    if "mod" not in _CENSUS:
        try:
            from opt_core.mem.rowpair import census as mod
        except ImportError:
            mod = None
        _CENSUS["mod"] = mod
    if _CENSUS["mod"] is not None:
        _CENSUS["mod"].mark(stage)


REPLICATED = (
    "s",
    "s_inputs",
    (
        "MSA representation m, only with ROWPAIR_MSA_M_LAYOUT=replicated (token-sharded by default; S is every MSA "
        "row unless the module subsamples)"
    ),
    "msa_mask [1, S, N]",
    "per-token feats",
    "triangle bias [H, N, N] per attention call (all-gathered)",
    "atom-level tensors of the sampler",
    "model weights",
)
# Number of sequences that pair-weighted averaging gathers at a time from a token-sharded MSA.
PWA_S_CHUNK_ENV = "ROWPAIR_PWA_S_CHUNK"
PWA_S_CHUNK = 128
HOST_ROWS = (
    (
        "feats pair planes (token_bonds, type_bonds, contact_conditioning, contact_threshold): kept on the host, "
        "copied to the device one row block at a time"
    ),
    (
        "raw MSA features (msa, has_deletion, deletion_value, msa_paired) with ROWPAIR_MSA_HOST=all|rank0: kept on "
        "the host (rank0: on rank 0 only), the rows each cycle uses are copied to the device per cycle (rowpair_msa)"
    ),
)
GATHERED = ()
PENDING_SEAMS = ()
REPLACED_LEVERS = {
    "xl_trans": "pair transitions run per row block of the shard (core pairstack transition_update_)",
    "xl_cond": "the diffusion conditioning is built per row block (rowpair_heads diffusion_conditioning_rows)",
    "xl_free": "z_init / z live as row shards parked and freed by the trunk driver (core trunk.run_trunk_sharded)",
    "relpos_lazy": "the relative position encoding is built per row block, never whole (_relpos_rows)",
    "fpf_trimul": (
        "every triangle multiplication uses the streamed contraction in opt_core with the original projections (the "
        "fused whole-tensor kernel is not used)"
    ),
    "cuequivariance_trimul": (
        "the cuEquivariance TriMul kernel requires the whole pair tensor, so the streamed contraction in "
        "opt_core is used instead"
    ),
    "fpf_opm": (
        "the outer-product-mean is the row statement _opm_add_ (OuterProductMean.forward is never called, so the "
        "fused kernel is not installed per rank; replaced_by_rowpair)"
    ),
    "fpf_pwa": (
        "the pair-weighted averaging is the row statement _pwa_update (PairWeightedAveraging.forward is never "
        "called, so the fused kernel is not installed per rank; replaced_by_rowpair)"
    ),
}

REQUIRED_CALLS = (
    "trunk_rows", "relpos_rows", "recycles", "template_rows", "msa_blocks_rows", "pwa_rows", "opm_rows",
    "presharded_calls", "layers", "distogram_rows", "transposes", "parameters_guarded", "zcond_rows",
    "dit_blocks_sharded", "sample_coords_rank0", "conf_rows",
)
SIZE_GATES = ()
BYPASSED_LEVERS = ("resid", "mask2 (the sharded layer calls the trunk sub-modules directly)")

_CALLS0 = {
    "trunk_rows": 0,
    "init_blocks": 0,
    "recycles": 0,
    "template_rows": 0,
    "msa_blocks_rows": 0,
    "presharded_calls": 0,
    "distogram_rows": 0,
    "gathers_in_trunk": 0,
    "gathers_named": 0,
    "whole_named": 0,
    "conf_rows": 0,
    "conf_heads_rows": 0,
    "zcond_rows": 0,
    "dit_blocks_sharded": 0,
    "pae_rows_to_rank0": 0,
    "relpos_rows": 0,
    "transposes": 0,
    "parameters_guarded": 0,
    "rng_bcast": 0,
    "rng_bcast_corrected": 0,
    "rng_guarded": 0,
    "pair_planes_to_host": 0,
    "host_pageable": 0,
    "contract_modules_checked": 0,
    "pairformer_module": 0,
    "pairformer_noseq_module": 0,
    "layers": 0,
    "trimul_out": 0,
    "trimul_in": 0,
    "triatt_start": 0,
    "triatt_end": 0,
    "transition": 0,
    "apb": 0,
    "opm_rows": 0,
    "pwa_rows": 0,
}
from . import modes, rowpair_msa

_STATE: Dict[str, Any] = {
    "installed": False,
    "P": 1,
    "rank": 0,
    "device": None,
    "orig": {},
    "layouts": {},
    "rows_census": None,
    "calls": dict(_CALLS0),
    "guards": {"inputs_checked": 0, "inputs_equal": 0, "rng_checked": 0, "replicated_checked": 0},
    "errors": [],
    "wall_s": {"sharded_modules": 0.0, "trunk": 0.0},
    "t0": None,
    "trunk_installed": False,
    "contract_checked": False,
    "contract_stats": {},
    "pair_shaped_on_device": set(),
    "parked_unread": set(),
    "tpx": None,
}


class Refused(RuntimeError):
    """Raised for an input or setting that the sharded forward does not support."""


# Optional opt_core kernels for triangle attention and multiplication on row blocks.
TPX_TRIATT_ENV = "ROWPAIR_TRIATT_CORE"
TPX_TRIMUL_ENV = "ROWPAIR_TRIMUL_KERNELS"
TPX_WORDS = {"triatt": ("flash_triattn", "cueq", "torch"), "trimul": ("fpf_v4", "torch")}
TPX_TIER_PREFIX = "tier:"
TPX_TIER_WORDS = ("big", "fast", "exact")
TPX_ENVS = {"triatt": TPX_TRIATT_ENV, "trimul": TPX_TRIMUL_ENV}
TPX_PROVIDERS = {
    "triatt": ("opt_core.mem.rowpair.triatt", "attention_core"),
    "trimul": ("opt_core.mem.rowpair.trimul_fused", "fused_trimul_fns"),
}


def tpx_words(environ=None) -> Dict[str, Optional[str]]:
    env = os.environ if environ is None else environ
    out: Dict[str, Optional[str]] = {}
    for kind, name in TPX_ENVS.items():
        w = (env.get(name) or "").strip().lower() or None
        tier_ok = (
            kind == "triatt"
            and w is not None
            and w.startswith(TPX_TIER_PREFIX)
            and w[len(TPX_TIER_PREFIX) :] in TPX_TIER_WORDS
        )
        if w is not None and w not in TPX_WORDS[kind] and not tier_ok:
            extra = f" | {TPX_TIER_PREFIX}<{'|'.join(TPX_TIER_WORDS)}>" if kind == "triatt" else ""
            raise Refused(
                f"invalid {name}={env.get(name)!r}, expected one of {' | '.join(TPX_WORDS[kind])}{extra} (or unset)"
            )
        out[kind] = w
    return out


def _core_version() -> Tuple[Tuple[int, ...], str]:
    try:
        import opt_core

        v = str(getattr(opt_core, "__version__", "0"))
    except ImportError:
        return (0,), "absent"
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4]) or (0,), v


def tpx_provider(kind: str):
    import importlib

    modname, attr = TPX_PROVIDERS[kind]
    try:
        mod = importlib.import_module(modname)
    except ImportError as e:
        return None, f"core_missing:{modname}({type(e).__name__})"
    if not hasattr(mod, attr):
        return None, f"core_api_missing:{modname}.{attr}"
    return mod, None


def tpx_bind(environ=None) -> Dict[str, dict]:
    """Resolve the ROWPAIR_TRIATT_CORE and ROWPAIR_TRIMUL_KERNELS settings once per process."""
    if _STATE.get("tpx") is not None:
        return _STATE["tpx"]
    words = tpx_words(environ)
    bound: Dict[str, dict] = {}
    for kind, word in words.items():
        ent = {"word": word, "state": "off", "reason": None, "provider": None, "env": TPX_ENVS[kind]}
        if word == "torch":
            ent["state"] = "torch"
        elif word is not None:
            mod, why = tpx_provider(kind)
            ent.update(state="on" if mod is not None else "unavailable", reason=why, provider=mod)
        bound[kind] = ent
    _STATE["tpx"] = bound
    return bound


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in x]
    return x if isinstance(x, (str, int, float, bool)) or x is None else str(x)


def tpx_report() -> Dict[str, Any]:
    bound = _STATE.get("tpx") or {}
    _, vs = _core_version()
    out: Dict[str, Any] = {"core": vs, "lines": []}
    for kind in TPX_ENVS:
        ent = bound.get(kind) or {"word": None, "state": "off", "reason": None, "env": TPX_ENVS[kind]}
        out[kind] = {k: ent.get(k) for k in ("word", "state", "reason", "env")}
        prov = ent.get("provider")
        if prov is not None and ent.get("state") == "on":
            emit = getattr(prov, "emit_core_line", None) or getattr(prov, "emit_line", None)
            desc = getattr(prov, "describe_core", None) or getattr(prov, "describe", None)
            try:
                line = emit(TAG.strip("[]")) if emit is not None else None
                if isinstance(line, str) and line:
                    out["lines"].append(line)
                out[kind]["census"] = _plain(desc()) if desc is not None else None
            except Exception as e:  # noqa: BLE001
                # Record the error instead of raising, so the report is still produced.
                _STATE["errors"].append(f"failed to collect tpx {kind} statistics: {type(e).__name__}: {e}")
    return out


def _say(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def n_gpu() -> int:
    try:
        return max(1, int(os.environ.get(ENV_P, "1") or "1"))
    except ValueError:
        raise Refused(f"{ENV_P}={os.environ.get(ENV_P)!r} is not an integer") from None


def _core():
    from opt_core.mem.rowpair import dist as D, shard as SH, transition as TRN, triatt as TA, trimul as TM

    return D, SH, TRN, TA, TM


def _core_mod(name: str):
    import importlib

    try:
        return importlib.import_module(f"opt_core.mem.rowpair.{name}")
    except ImportError as e:
        raise Refused(
            f"reason=core_missing:opt_core.mem.rowpair.{name} ({type(e).__name__}: {e}). The installed opt_core "
            "version does not include this module."
        ) from None


def _layout(N: int):
    D = _core()[0]
    lay = _STATE["layouts"].get(N)
    if lay is None:
        lay = D.default_ctx(int(N))
        _STATE["layouts"][N] = lay
        if _STATE["rows_census"] is None:
            from opt_core.mem.rowpair import evidence as EV

            _STATE["rows_census"] = dict(EV.rows_census(lay))
    return lay


def _R(lay) -> int:
    return int(getattr(lay, "R", None) if getattr(lay, "R", None) is not None else lay.n_loc)


def _gather_rows(x_loc, lay, dim: int):
    SH = _core()[1]
    g = getattr(SH, "gather_rows", None) or getattr(SH, "unshard_rows")
    _STATE["calls"]["gathers_named"] += 1
    return (
        g(x_loc.contiguous(), lay, dim=dim)
        if "dim" in g.__code__.co_varnames
        else g(x_loc.movedim(dim, 0).contiguous(), lay).movedim(0, dim)
    )


def _transpose_shard(z4, lay):
    """Return rows [r0, r1) of z^T for this rank's shard z4 [1, R, N, C]."""
    try:
        RG = _core_mod("ring")
        return RG.transpose_shard(z4.contiguous(), lay)
    except Refused:
        D = _core()[0]
        return D.transpose_shards(z4[0].contiguous(), lay).unsqueeze(0)


def _trimul_fns(mod):
    """Restate TriangleMultiplication{Outgoing,Incoming}.forward (triangular_mult.py:105-125 /
    :194-214) as opt_core TriMulFns.
    """
    import torch

    C = int(mod.p_out.weight.shape[1])

    def proj(z_block, mask_block, is_a: bool):
        x = mod.norm_in(z_block)
        x = mod.p_in(x) * mod.g_in(x).sigmoid()
        x = x * mask_block
        a, b = torch.chunk(x.float(), 2, dim=-1)
        return a if is_a else b

    def out(x):
        return mod.p_out(mod.norm_out(x))

    def gate(z_block):
        return mod.g_out(mod.norm_in(z_block)).sigmoid()

    TM = _core()[4]
    fns = TM.TriMulFns(proj=proj, out=out, gate=gate, C_h=C)
    tpx = tpx_bind()["trimul"]
    if tpx["word"] == "fpf_v4" and tpx["provider"] is not None:
        from .trimul import weights_of

        return tpx["provider"].fused_trimul_fns(weights_of(mod), fns, eps=float(mod.norm_in.eps))
    return fns


def _bias5(tb_full):
    """Reshape a gathered bias [N, N, H] to [1, 1, H, N, N], as in attention.py:150-153."""
    return tb_full.permute(2, 0, 1).unsqueeze(0).unsqueeze(-4)


def _q_rows(N: int, use_kernels: bool) -> int:
    """Return the triangle attention chunk size, as in pairformer.py:182-186 / trunkv2.py:595-604."""
    pinned = os.environ.get("ROWPAIR_TRIATT_QBLOCK", "").strip()
    if pinned:
        return max(1, int(pinned))
    from boltz.data import const

    return 128 if N > const.chunk_size_threshold else 512


def _triatt_fns(mod, use_kernels: bool):
    """Restate TriangleAttention{Starting,Ending}Node.forward (attention.py:137-178) as opt_core TriAttFns."""

    def attend(x_rows, mask_rows, tb_full, _blk):
        m5 = mask_rows.unsqueeze(0)[..., :, None, None, :]  # Mask [1, rows, 1, 1, N], as in attention.py:146-147.
        return mod.mha(
            x_rows.unsqueeze(0), x_rows.unsqueeze(0), _bias5(tb_full), mod.inf * (m5 - 1), m5, use_kernels=use_kernels
        )[0]

    tpx = tpx_bind()["triatt"]
    if tpx["state"] == "on":  # Compute attention as boltz Attention.forward does, but with the opt_core kernel.
        attend = _triatt_attend_tpx(mod, tpx["provider"], tpx["word"])  # Follows primitives.py:338-363.
    TA = _core()[3]
    return TA.TriAttFns(ln=mod.layer_norm, bias=lambda x_rows: mod.linear(x_rows), attend=attend)


def _triatt_attend_tpx(mod, RA, kernel: str):
    """Build TriAttFns.attend using the attention kernel from `RA`.

    The module is restated at the q/k/v level — boltz Attention.forward (primitives.py:338-363),
    with the kernel applying the scale. The fallback runs primitives._attention on q /
    sqrt(c_hidden).
    """
    from boltz.model.layers.triangular_attention import primitives as P

    mha = mod.mha
    root = math.sqrt(mha.c_hidden)

    def stock(q, k, v, biases):
        return P._attention(q / root, k, v, biases)

    core = RA.attention_core(
        stock, kernel=kernel, min_tokens=0, scale=1.0 / root, layout="bnhsd", mask_from="bias0", tri_bias="bias1"
    )

    def attend(x_rows, mask_rows, tb_full, _blk):
        x = x_rows.unsqueeze(0)
        m5 = mask_rows.unsqueeze(0)[..., :, None, None, :]
        # Leave q unscaled, as primitives.py:342-346 does when `use_kernels=True`.
        q, k, v = mha._prep_qkv(x, x, apply_scale=False)
        o = RA.attend_query_blocks(core, q, k, v, [mod.inf * (m5 - 1), _bias5(tb_full)], None)
        o = o.transpose(-2, -3)
        return mha._wrap_up(o, x)[0]

    return attend


def _apb_fn(layer, mask):
    """Build the pair-biased sequence attention (pairformer.py:106-110; AttentionPairBias.forward,
    attentionv2.py:84-110) on local query rows.
    """
    import torch

    TRN = _core()[2]
    att = layer.attention
    maskf = mask.float()

    def attn_fn(q_rows, s_full, z_rows):
        B = s_full.shape[0]
        q = att.proj_q(q_rows).view(B, -1, att.num_heads, att.head_dim)
        k = att.proj_k(s_full).view(B, -1, att.num_heads, att.head_dim)
        v = att.proj_v(s_full).view(B, -1, att.num_heads, att.head_dim)
        bias = att.proj_z(z_rows.unsqueeze(0).float())
        g = att.proj_g(q_rows).sigmoid()
        with torch.autocast("cuda", enabled=False):
            attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
            attn = attn / (att.head_dim**0.5) + bias.float()
            attn = attn + (1 - maskf[:, None, None].float()) * -att.inf
            attn = attn.softmax(dim=-1)
            o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
        o = o.reshape(B, -1, att.c_s)
        return att.proj_o(g * o)

    def apb(s, z_shard, lay):
        with torch.autocast("cuda", enabled=False):
            s_normed = layer.pre_norm_s(s.float())
            s = s.float() + TRN.apb_local_queries(attn_fn, s_normed, z_shard, lay)
        _STATE["calls"]["apb"] += 1
        return s

    def single_transition(s):
        with torch.autocast("cuda", enabled=False):
            s = s + layer.transition_s(s)
            s = layer.s_post_norm(s)
        return s

    return apb, single_transition


def _draw_dropout(dropout: float, zs, lay, training: bool, lead: int = 1, columnwise: bool = False) -> None:
    """Draw a full-size dropout mask (as in dropout.get_dropout_mask, pairformer.py:77-101).

    Upstream draws it even in eval mode, which advances the CUDA generator.
    """
    from boltz.model.layers.dropout import get_dropout_mask

    zfull = zs.new_empty((1, 1, 1, 1)).expand(int(lead), lay.N, lay.N, 1)
    get_dropout_mask(dropout, zfull, training, columnwise=columnwise)


def _block_fns(layer, lay, use_kernels: bool, mask=None):
    PS = _core_mod("pairstack")
    apb, single_transition = (
        _apb_fn(layer, mask) if (mask is not None and hasattr(layer, "attention")) else (None, None)
    )
    return PS.bind(
        trimul_out=_trimul_fns(layer.tri_mul_out),
        trimul_in=_trimul_fns(layer.tri_mul_in),
        triatt_start=_triatt_fns(layer.tri_att_start, use_kernels),
        triatt_end=_triatt_fns(layer.tri_att_end, use_kernels),
        transition=lambda x_rows, _mask_u: layer.transition_z(x_rows),
        chunk=_q_rows(lay.N, use_kernels),
        apb=apb,
        single_transition=single_transition,
        trimul_kw={"inplace_chunk": int(lay.N)},
        stats=_STATE["contract_stats"],
    )


def _pair_layer(layer, zs, pm, lay, use_kernels: bool, lead: int = 1, s=None, mask=None, maskT=None):
    """Run a Pairformer layer, updating the pair shard zs [R, N, C] in place.

    Follows PairformerLayer.forward / PairformerNoSeqLayer.forward (pairformer.py:76-104 / :242-268).
    """
    PS = _core_mod("pairstack")
    for cw in (False, False, False, True):
        _draw_dropout(layer.dropout, zs, lay, layer.training, lead, columnwise=cw)
    fns = _block_fns(layer, lay, use_kernels, mask if s is not None else None)
    zs2, s = PS.pair_block_(fns, zs, pm[lay.r0 : lay.r1], lay, s=s, maskT_shard=maskT, transition_mask=False)
    assert zs2.data_ptr() == zs.data_ptr(), "pair_block_ must update the shard in place"
    for k in ("trimul_out", "trimul_in", "triatt_start", "triatt_end", "transition"):
        _STATE["calls"][k] += 1
    _STATE["calls"]["layers"] += 1
    return zs, s


def _presharded_stack(layers, zs, pm, lay, use_kernels: bool, s=None, mask=None, lead: int = 1):
    PS = _core_mod("pairstack")
    t0 = time.time()
    mrows = pm[lay.r0 : lay.r1]
    maskT = PS.mask_transposed(mrows, lay)
    for layer in layers:
        zs, s = _pair_layer(layer, zs, pm, lay, use_kernels, lead, s=s, mask=mask, maskT=maskT)
    _STATE["calls"]["presharded_calls"] += 1
    _STATE["wall_s"]["sharded_modules"] += time.time() - t0
    return (s, zs) if s is not None else zs


# Token-pair features and their row dimension.
PAIR_PLANES = {"token_bonds": -3, "type_bonds": -2, "contact_conditioning": -3, "contact_threshold": -2}
PARK_UNREAD = ("disto_target",)  # Distogram loss target, unused at inference, so moved to host memory.


def _pair_planes_to_host(feats: dict) -> dict:
    """Move the pair features of `feats` to pinned host memory.

    Features are chosen by key, since a per-token feature with N channels is shaped like a pair feature.
    """
    host = {}
    N = int(feats["token_pad_mask"].shape[-1])
    for k in PARK_UNREAD:
        t = feats.get(k)
        if t is not None and getattr(t, "is_cuda", False):
            feats[k] = t.detach().to("cpu")
            _STATE["calls"]["pair_planes_to_host"] += 1
            _STATE["parked_unread"].add(k)
    for k, t in list(feats.items()):
        if (
            k not in PAIR_PLANES
            and k not in PARK_UNREAD
            and hasattr(t, "dim")
            and t.dim() >= 3
            and sum(1 for d in t.shape[1:] if int(d) == N) >= 2
            and getattr(t, "is_cuda", False)
        ):
            _STATE["pair_shaped_on_device"].add(k)
    for k in PAIR_PLANES:
        t = feats.get(k)
        if t is None or not hasattr(t, "dim"):
            continue
        if t.is_cuda:
            h = t.detach().to("cpu", non_blocking=False)
            try:
                h = h.pin_memory()
            except RuntimeError:  # No pinned memory available, so keep a pageable copy.
                _STATE["calls"]["host_pageable"] += 1
            feats[k] = h
            _STATE["calls"]["pair_planes_to_host"] += 1
        host[k] = feats[k]
    return host


def _feats_rows(feats: dict, g0: int, g1: int, device) -> dict:
    TRK = _core_mod("trunk")
    out = dict(feats)
    for k, rd in PAIR_PLANES.items():
        if k in out and hasattr(out[k], "dim"):
            out[k] = TRK.feature_rows(out[k], g0, g1, device, row_dim=rd)
    return out


def _relpos_rows(rel_pos, feats: dict, g0: int, g1: int):
    """Compute RelativePositionEncoder.forward (encodersv2.py:49-121, Algorithm 3) for pair rows [g0, g1) only."""
    import torch
    from torch.nn.functional import one_hot

    TRK = _core_mod("trunk")
    b_same_chain = TRK.same_rows(feats["asym_id"], g0, g1)
    b_same_residue = TRK.same_rows(feats["residue_index"], g0, g1)
    b_same_entity = TRK.same_rows(feats["entity_id"], g0, g1)
    d_residue = feats["residue_index"][:, g0:g1, None] - feats["residue_index"][:, None, :]
    if rel_pos.cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
        period = torch.where(
            feats["cyclic_period"] > 0, feats["cyclic_period"], torch.zeros_like(feats["cyclic_period"]) + 10000
        )
        d_residue = (d_residue - period * torch.round(d_residue / period)).long()
    d_residue = torch.clip(d_residue + rel_pos.r_max, 0, 2 * rel_pos.r_max)
    d_residue = torch.where(b_same_chain, d_residue, torch.zeros_like(d_residue) + 2 * rel_pos.r_max + 1)
    a_rel_pos = one_hot(d_residue, 2 * rel_pos.r_max + 2)
    d_token = torch.clip(
        feats["token_index"][:, g0:g1, None] - feats["token_index"][:, None, :] + rel_pos.r_max, 0, 2 * rel_pos.r_max
    )
    d_token = torch.where(b_same_chain & b_same_residue, d_token, torch.zeros_like(d_token) + 2 * rel_pos.r_max + 1)
    a_rel_token = one_hot(d_token, 2 * rel_pos.r_max + 2)
    d_chain = torch.clip(
        feats["sym_id"][:, g0:g1, None] - feats["sym_id"][:, None, :] + rel_pos.s_max, 0, 2 * rel_pos.s_max
    )
    d_chain = torch.where(
        (~b_same_entity) if rel_pos.fix_sym_check else b_same_chain,
        torch.zeros_like(d_chain) + 2 * rel_pos.s_max + 1,
        d_chain,
    )
    a_rel_chain = one_hot(d_chain, 2 * rel_pos.s_max + 2)
    p = rel_pos.linear_layer(
        torch.cat(
            [a_rel_pos.float(), a_rel_token.float(), b_same_entity.unsqueeze(-1).float(), a_rel_chain.float()], dim=-1
        )
    )
    _STATE["calls"]["relpos_rows"] += 1
    return p


def _zT_rows(z_loc, lay):
    _STATE["calls"]["transposes"] += 1
    return _transpose_shard(z_loc, lay)


def _guard_parameters_replicated(model) -> None:
    """Check that all ranks hold identical model parameters."""
    import torch

    TRK = _core_mod("trunk")
    with torch.no_grad():
        chk = torch.stack(
            [p.detach().double().sum() for p in model.parameters()] or [torch.zeros((), dtype=torch.float64)]
        )
    TRK.guard_replicated(chk, "model_parameters")
    _STATE["calls"]["parameters_guarded"] += 1


def _check_attention_contract(model) -> None:
    """Check that attention and TriMul modules expose the sub-modules used here."""
    from torch import nn

    need = {
        "TriangleAttention": ("layer_norm", "linear", "mha"),
        "Attention": ("linear_q", "linear_k", "linear_v", "linear_o"),
        "AttentionPairBias": ("proj_q", "proj_k", "proj_v", "proj_g", "proj_z", "proj_o"),
        "TriangleMultiplicationOutgoing": ("norm_in", "p_in", "g_in", "norm_out", "p_out", "g_out"),
        "TriangleMultiplicationIncoming": ("norm_in", "p_in", "g_in", "norm_out", "p_out", "g_out"),
    }
    n = 0
    for mod in model.modules():
        req = need.get(type(mod).__name__)
        if req is None:
            continue
        n += 1
        for a in req:
            sub = getattr(mod, a, None)
            if not isinstance(sub, nn.Module):
                raise Refused(
                    f"attention_contract: {type(mod).__name__}.{a} is {type(sub).__name__}, not a module. Another "
                    f"optimization replaced a sub-module that is required with n_gpu={_STATE['P']}."
                )
    _STATE["calls"]["contract_modules_checked"] += n


def _z_init_rows(model, s_inputs, feats, g0: int, g1: int):
    """Compute rows [g0, g1) of the initial pair tensor, as in boltz2.py:420-429.

    The result must be fp32, or later in-place adds would round differently from upstream.
    """
    import torch

    fr = _feats_rows(feats, g0, g1, s_inputs.device)
    z_init = model.z_init_1(s_inputs)[:, g0:g1, None] + model.z_init_2(s_inputs)[:, None, :]
    z_init = z_init + _relpos_rows(model.rel_pos, feats, g0, g1)
    z_init = z_init + model.token_bonds(fr["token_bonds"].float())
    if model.bond_type_feature:
        z_init = z_init + model.token_bonds_type(fr["type_bonds"].long())
    z_init = z_init + model.contact_conditioning(fr)
    if z_init.dtype != torch.float32:
        raise Refused(
            f"pair tensor storage dtype at trunk entry must be fp32 with n_gpu={_STATE['P']}, got {z_init.dtype}"
        )
    return z_init


def _template_rows(tm, z_loc, feats, pair_mask, lay, use_kernels: bool):
    """Compute rows [r0, r1) of the template embedding.

    Follows TemplateV2Module.forward (trunkv2.py:411-509).
    """
    import torch
    from torch.nn.functional import one_hot

    r0, r1 = lay.r0, lay.r1
    res_type = feats["template_restype"]
    frame_rot = feats["template_frame_rot"]
    frame_t = feats["template_frame_t"]
    frame_mask = feats["template_mask_frame"]
    cb_coords = feats["template_cb"]
    ca_coords = feats["template_ca"]
    cb_mask = feats["template_mask_cb"]
    visibility_ids = feats["visibility_ids"]
    template_mask = feats["template_mask"].any(dim=2).float()
    num_templates = template_mask.sum(dim=1)
    num_templates = num_templates.clamp(min=1)
    b_cb_mask = (cb_mask[:, :, r0:r1, None] * cb_mask[:, :, None, :])[..., None]
    b_frame_mask = (frame_mask[:, :, r0:r1, None] * frame_mask[:, :, None, :])[..., None]
    B, T = res_type.shape[:2]  # noqa: N806
    if int(B) != 1:
        raise Refused(f"TemplateV2Module with n_gpu={_STATE['P']} requires batch size 1, got {B}")
    tmlp_pair_mask = (visibility_ids[:, :, r0:r1, None] == visibility_ids[:, :, None, :]).float()
    with torch.autocast(device_type="cuda", enabled=False):
        cb_dists = torch.cdist(cb_coords[:, :, r0:r1], cb_coords)
        boundaries = torch.linspace(tm.min_dist, tm.max_dist, tm.num_bins - 1)
        boundaries = boundaries.to(cb_dists.device)
        distogram = (cb_dists[..., None] > boundaries).sum(dim=-1).long()
        distogram = one_hot(distogram, num_classes=tm.num_bins)
        frame_rot_ = frame_rot.unsqueeze(2).transpose(-1, -2)
        frame_t_ = frame_t.unsqueeze(2).unsqueeze(-1)
        ca_rows = ca_coords[:, :, r0:r1].unsqueeze(3).unsqueeze(-1)
        vector = torch.matmul(frame_rot_, (ca_rows - frame_t_))
        norm = torch.norm(vector, dim=-1, keepdim=True)
        unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector))
        unit_vector = unit_vector.squeeze(-1)
        a_tij = torch.cat([distogram, b_cb_mask, unit_vector, b_frame_mask], dim=-1)
        a_tij = a_tij * tmlp_pair_mask.unsqueeze(-1)
        res_type_i = res_type[:, :, r0:r1, None].expand(-1, -1, -1, res_type.size(2), -1)
        res_type_j = res_type[:, :, None, :].expand(-1, -1, r1 - r0, -1, -1)
        a_tij = torch.cat([a_tij, res_type_i, res_type_j], dim=-1)
        a_tij = tm.a_proj(a_tij)
    v = tm.z_proj(tm.z_norm(z_loc[:, None])) + a_tij
    del a_tij
    v = v.view(B * T, *v.shape[2:])
    pm = pair_mask[0]
    outs = []
    for t in range(int(T)):
        # Copy v, since the stack updates in place and v feeds the residual.
        vin = v[t].clone(memory_format=torch.contiguous_format)
        with torch.random.fork_rng([v.device] * v.is_cuda):
            outs.append(_presharded_stack(tm.pairformer.layers, vin, pm, lay, use_kernels))
    # Upstream draws dropout masks for all templates in one batch, so replay those draws here.
    from . import templskip as TS

    TS._replay_dropout_draws(tm, B * T, lay.N, v.device)
    v = v + (outs[0].unsqueeze(0) if int(T) == 1 else torch.stack(outs, 0))  # Add the residual, as in trunkv2.py:498.
    del outs
    v = tm.v_norm(v)
    v = v.view(B, T, *v.shape[1:])
    template_mask = template_mask[:, :, None, None, None]
    num_templates = num_templates[:, None, None, None]
    u = (v * template_mask).sum(dim=1) / num_templates.to(v)
    u = tm.u_proj(tm.relu(u))
    _STATE["calls"]["template_rows"] += 1
    return u  # [1, R, N, 128]


def _msa_chunks(N: int, training: bool) -> dict:
    """Return MSAModule.forward's eval chunk plan (trunkv2.py:593-611).

    `N` is the full token count, not the shard's row count.
    """
    from boltz.data import const

    if training:
        return dict(
            chunk_heads_pwa=False,
            chunk_size_transition_z=None,
            chunk_size_transition_msa=None,
            chunk_size_outer_product=None,
            chunk_size_tri_attn=None,
        )
    if N > const.chunk_size_threshold:
        return dict(
            chunk_heads_pwa=True,
            chunk_size_transition_z=64,
            chunk_size_transition_msa=32,
            chunk_size_outer_product=4,
            chunk_size_tri_attn=128,
        )
    return dict(
        chunk_heads_pwa=False,
        chunk_size_transition_z=None,
        chunk_size_transition_msa=None,
        chunk_size_outer_product=None,
        chunk_size_tri_attn=512,
    )


TEMPL_SKIP_ENV = "ROWPAIR_TEMPL_SKIP"  # Set to 0 to run the template stack even when no templates are given.


def _template_rows_elided_(tm, z_loc, feats, lay) -> bool:
    """Skip the template stack when there are no templates, updating `z_loc` in place.

    Replays the skipped stack's dropout draws. Returns False if the stack must run.
    """
    import torch
    from opt_core.mem.rowpair import evidence as EV
    from . import templskip as TS

    word = (os.environ.get(TEMPL_SKIP_ENV, "") or "1").strip().lower()
    if word in ("0", "off"):
        EV.record_schedule(templ_rows="stack:env_off")
        return False
    d = TS.dummy_pass(feats)
    if d is None:
        EV.record_schedule(templ_rows="stack:no_mask")
        return False
    if not d:
        EV.record_schedule(templ_rows="stack:live_templates")
        return False
    tmask = feats["template_mask"]
    B = int(z_loc.shape[0]) if z_loc.dim() >= 4 else 1
    T = int(tmask.shape[1]) if (torch.is_tensor(tmask) and tmask.dim() >= 2) else 1
    N, R = int(lay.N), int(lay.r1) - int(lay.r0)
    draws = TS._replay_dropout_draws(tm, B * T, N, z_loc.device)
    dt_v = torch.float32 if (z_loc.is_cuda and torch.is_autocast_enabled()) else tm.u_proj.weight.dtype
    dt_u = torch.promote_types(dt_v, tmask.dtype) if torch.is_tensor(tmask) else dt_v
    lead = tuple(z_loc.shape[:-3])
    u = torch.zeros(lead + (R, N, int(tm.u_proj.in_features)), dtype=dt_u, device=z_loc.device)
    z_loc.add_(tm.u_proj(tm.relu(u)))
    EV.record_schedule(templ_rows="elided:all_dummy", templ_slots=T, templ_draws_replayed=int(draws))
    _STATE["calls"]["template_rows"] += 1
    _STATE["calls"]["templ_elided"] = _STATE["calls"].get("templ_elided", 0) + 1
    return True


def _pwa_s_chunk() -> int:
    v = (os.environ.get(PWA_S_CHUNK_ENV) or "").strip()
    if not v:
        return PWA_S_CHUNK
    try:
        n = int(v)
    except ValueError:
        n = 0
    if n < 1:
        raise Refused(f"{PWA_S_CHUNK_ENV}={v!r} must be a positive integer")
    return n


def _pwa_all_heads_fns(mod, H: int, c_h: int, rows=None, norm: bool = False):
    """Return all-heads pair-weighted averaging callables, following pair_averaging.py:114-135.

    With `rows=(r0, r1)`, gates cover only this rank's tokens. With `norm=True`, `norm_m` (line 73)
    is applied to each gathered chunk.
    """
    import torch

    r0 = rows[0] if rows else 0

    def values_fn(m_chunk):
        mc = mod.norm_m(m_chunk) if norm else m_chunk
        n = int(mc.shape[0])
        v = mod.proj_m(mc).reshape(n, int(mc.shape[1]), H, c_h).permute(2, 0, 1, 3)
        return v, mod.proj_g(mc[:, rows[0] : rows[1]] if rows else mc).sigmoid()

    def attend_fn(w, state, g0, g1):
        v, g = state
        o = torch.einsum("hij,hsjd->hsid", w, v)
        o = o.permute(1, 2, 0, 3).reshape(int(v.shape[1]), g1 - g0, H * c_h)
        return g[:, g0 - r0 : g1 - r0] * o

    return values_fn, attend_fn


def _pwa_update(mod, m4, z_loc, pair_mask, chunk_heads: bool, lay, tok: bool = False):
    """Compute PairWeightedAveraging.forward (pair_averaging.py:73-135) from this rank's z rows.

    Returns the m update, [1, S, R, c_m] if `tok` else [1, S, N, c_m].
    """
    import torch

    MS = _core_mod("msa")
    mask = pair_mask[0]
    H, c_h = int(mod.num_heads), int(mod.c_h)
    softmax = lambda x: torch.softmax(x, dim=-1)  # noqa: E731

    def prep_fn(z_rows, g0, g1):
        # Per-head bias from this rank's z rows, following pair_averaging.py:74 + :95-97 / :115-117.
        b = mod.proj_z(mod.norm_z(z_rows))
        return b.permute(2, 0, 1) + (1 - mask[g0:g1][None]) * -mod.inf

    bias = MS.pwa_bias_rows(prep_fn, z_loc[0], lay)
    if tok:
        r0 = lay.r0
        kw = dict(s_chunk=_pwa_s_chunk(), m_layout="token_sharded", softmax_fn=softmax)
        if chunk_heads:  # Per-head path (lines 75-113), with `norm_m` (line 73) applied to each gathered MSA chunk.
            W = [
                (
                    mod.proj_m.weight[h * c_h : (h + 1) * c_h, :],
                    mod.proj_g.weight[h * c_h : (h + 1) * c_h, :],
                    mod.proj_o.weight[:, h * c_h : (h + 1) * c_h],
                )
                for h in range(H)
            ]

            def values_fn(m_chunk):
                # Values for all tokens, gates for this rank's tokens (pair_averaging.py:90-91, :101-102).
                mc = mod.norm_m(m_chunk)
                mq = mc[:, r0 : lay.r1]
                return [(mc @ w_m.T, (mq @ w_g.T).sigmoid()) for w_m, w_g, _ in W]

            def attend_fn(w, state, g0, g1):  # Each head's gated output for query rows [g0, g1) (lines 105-108).
                return torch.cat(
                    [g[:, g0 - r0 : g1 - r0] * torch.einsum("ij,sjd->sid", w[h], v) for h, (v, g) in enumerate(state)],
                    dim=-1,
                )

            def out_fn(o):  # Sum per-head output projections in head order (lines 109-112).
                upd = None
                for h, (_, _, w_o) in enumerate(W):
                    part = o[..., h * c_h : (h + 1) * c_h] @ w_o.T
                    upd = part if upd is None else upd.add_(part)
                return upd

            upd = MS.pwa_rows(m4[0], bias, lay, values_fn=values_fn, attend_fn=attend_fn, out_fn=out_fn, **kw)
        else:  # All heads at once (lines 114-135).
            values_fn, attend_fn = _pwa_all_heads_fns(mod, H, c_h, rows=(r0, lay.r1), norm=True)
            upd = MS.pwa_rows(m4[0], bias, lay, values_fn=values_fn, attend_fn=attend_fn, out_fn=mod.proj_o, **kw)
        _STATE["calls"]["pwa_rows"] += 1
        return upd.unsqueeze(0)
    m = mod.norm_m(m4[0])  # [S, N, c_m], normalized as in pair_averaging.py:73.
    if chunk_heads:  # Heads run sequentially on the replicated m (lines 75-113).
        upd = None
        for h in range(H):
            w_m = mod.proj_m.weight[h * c_h : (h + 1) * c_h, :]
            w_g = mod.proj_g.weight[h * c_h : (h + 1) * c_h, :]
            w_o = mod.proj_o.weight[:, h * c_h : (h + 1) * c_h]

            def values_fn(m_chunk, w_m=w_m, w_g=w_g):
                # This head's values and gates (pair_averaging.py:90-91, :101-102).
                return m_chunk @ w_m.T, (m_chunk @ w_g.T).sigmoid()

            def attend_fn(w, state, g0, g1):  # This head's gated output for query rows [g0, g1) (lines 105-108).
                v, g = state
                o = torch.einsum("ij,sjd->sid", w[0], v)
                return g[:, g0:g1] * o

            part = MS.pwa_rows(
                m,
                bias[h : h + 1],
                lay,
                values_fn=values_fn,
                attend_fn=attend_fn,
                out_fn=lambda o_full, w_o=w_o: o_full @ w_o.T,
                softmax_fn=softmax,
            )
            # Accumulate output projections in head order (lines 109-112).
            upd = part if upd is None else upd.add_(part)
            del part
    else:  # All heads at once (lines 114-135).
        values_fn, attend_fn = _pwa_all_heads_fns(mod, H, c_h)
        upd = MS.pwa_rows(m, bias, lay, values_fn=values_fn, attend_fn=attend_fn, out_fn=mod.proj_o, softmax_fn=softmax)
    _STATE["calls"]["pwa_rows"] += 1
    return upd.unsqueeze(0)


def opm_operands(mod, m4, msa_mask, chunk_size, count_mask=None):
    """Split OuterProductMean for evaluation by row block (follows outer_product_mean.py:49-98).

    Returns masked projections `a` and `b` (as in lines 53-57) and `outer_fn`. `outer_fn` computes
    the mean's denominator as in lines 59-68 / :90-91, then the output as in lines 71-88 if chunked,
    else as in lines 92-98. For token-sharded inputs, pass the full mask as `count_mask`.
    """
    import torch

    m = m4
    mask = msa_mask.unsqueeze(-1).to(m)
    mn = mod.norm(m)
    a = mod.proj_a(mn) * mask
    b = mod.proj_b(mn) * mask
    del mn
    chunked = chunk_size is not None and not mod.training
    cmask = mask if count_mask is None else count_mask.unsqueeze(-1).to(m)

    def num_mask_rows(g0, g1):  # Count unmasked MSA sequences per token pair (lines 59-68 / :90-91).
        if chunked:
            nm = None
            for i in range(0, cmask.shape[1], 64):
                blk = (cmask[:, i : i + 64, None, :] * cmask[:, i : i + 64, g0:g1, None]).sum(1)
                nm = blk if nm is None else nm + blk
            return nm.clamp(min=1)
        return (cmask[:, :, None, :] * cmask[:, :, g0:g1, None]).sum(1).clamp(min=1)

    def outer_fn(a_rows, b_all, g0, g1):
        a4, b4 = a_rows.unsqueeze(0), b_all.unsqueeze(0)
        num_mask = num_mask_rows(g0, g1)
        if chunked:  # Chunked path (lines 71-88).
            z_out = None
            for i in range(0, mod.c_hidden, chunk_size):
                a_chunk = a4[:, :, :, i : i + chunk_size]
                sliced_weight_proj_o = mod.proj_o.weight[:, i * mod.c_hidden : (i + chunk_size) * mod.c_hidden]
                zz = torch.einsum("bsic,bsjd->bijcd", a_chunk, b4)
                zz = zz.reshape(*zz.shape[:3], -1)
                zz = zz / num_mask
                z_out = (
                    zz.to(m) @ sliced_weight_proj_o.T if z_out is None else z_out + zz.to(m) @ sliced_weight_proj_o.T
                )
            z_out = z_out + mod.proj_o.bias
            return z_out[0]
        zz = torch.einsum("bsic,bsjd->bijcd", a4.float(), b4.float())  # Unchunked path (lines 92-98).
        zz = zz.reshape(*zz.shape[:3], -1)
        zz = zz / num_mask
        return mod.proj_o(zz.to(m))[0]

    return a, b, outer_fn


def _opm_b_for_gather(b):
    """Cast `b` to bf16 for the all-gather if autocast is on and the cast is lossless.

    Under bf16 autocast, `b` holds bf16 values promoted to fp32 (outer_product_mean.py:55-57).
    """
    import torch

    try:
        autocast = bool(torch.is_autocast_enabled(b.device.type))
    except TypeError:  # torch < 2.4 takes no device argument here.
        autocast = bool(torch.is_autocast_enabled()) and b.is_cuda
    if autocast and b.dtype == torch.float32:
        b16 = b.to(torch.bfloat16)
        if torch.equal(b16.to(torch.float32), b):
            return b16, "bf16"
        del b16
    return b, str(b.dtype).replace("torch.", "")


def _opm_add_(mod, z, m4, msa_mask, chunk_size, lay, tok: bool = False):
    """Add OuterProductMean rows to the shard z in place (outer_product_mean.py:49-98; trunkv2.py:751)."""
    MS = _core_mod("msa")
    if not tok:
        a, b, outer_fn = opm_operands(mod, m4, msa_mask, chunk_size)
        MS.opm_rows_budgeted(
            a[0], b[0], lay, outer_fn, C_z=int(mod.proj_o.bias.shape[0]), out=z[0], add=True, global_rows=True
        )
    else:
        SH = _core()[1]
        from opt_core.mem.rowpair import evidence as EV

        a, b_loc, outer_fn = opm_operands(mod, m4, msa_mask[:, :, lay.r0 : lay.r1], chunk_size, count_mask=msa_mask)
        src, gdt = _opm_b_for_gather(b_loc[0])
        del b_loc
        b = SH.unshard_rows(src, lay, dim=1)
        del src
        EV.record_schedule(
            opm_a="local",
            opm_b_gather_dtype=gdt,
            opm_b_gather_gib=round(int(b.numel()) * int(b.element_size()) / 2**30, 3),
        )
        MS.opm_rows_budgeted(
            a[0],
            b,
            lay,
            outer_fn,
            C_z=int(mod.proj_o.bias.shape[0]),
            out=z[0],
            add=True,
            global_rows=True,
            a_local=True,
        )
        del b
    _STATE["calls"]["opm_rows"] += 1
    return z


def _msa_rows(msa_module, z_loc, emb, feats, pair_mask, lay, use_kernels: bool, in_place: bool = False):
    """Run MSAModule.forward (trunkv2.py:567-670) on this rank's pair rows and return them.

    Blocks follow MSALayer.forward :714-760. Unless `in_place`, the module works on a copy, since
    the trunk adds the result to its own z.
    """
    import torch
    from boltz.model.layers.dropout import get_dropout_mask
    from opt_core.mem.rowpair import evidence as EV

    MS = _core_mod("msa")
    N = int(lay.N)
    ch = _msa_chunks(N, msa_module.training)
    word = rowpair_msa.m_layout()
    tok = word == "token_sharded"
    r0, r1 = int(lay.r0), int(lay.r1)
    # MSA input and mask, following trunkv2.py:614-634.
    m, msa_mask = rowpair_msa.msa_input(
        msa_module, feats, z_loc.device, _STATE["guards"], cols=((r0, r1) if tok else None)
    )
    m = msa_module.msa_proj(m)
    # Follows lines 636-637, using this rank's tokens when token-sharded.
    m = m + msa_module.s_proj(emb[:, r0:r1] if tok else emb).unsqueeze(1)
    m_census = lambda: EV.record_schedule(
        msa_m=word,
        msa_m_gib=round(int(m.numel()) * int(m.element_size()) / 2**30, 3),
        msa_m_dtype=str(m.dtype).replace("torch.", ""),
    )  # noqa: E731
    m_census()
    pm = pair_mask[0]
    z = z_loc if in_place else z_loc.clone(memory_format=torch.contiguous_format)
    for i in range(msa_module.msa_blocks):
        layer = msa_module.layers[i]
        msa_dropout = get_dropout_mask(layer.msa_dropout, m, layer.training)
        m = m + msa_dropout * _pwa_update(
            layer.pair_weighted_averaging, m, z, pair_mask, ch["chunk_heads_pwa"], lay, tok
        )
        if tok:  # The MSA transition (line 749) is per token, so it runs on the token shard.
            m = m + MS.msa_transition_rows(
                lambda mm, _r0, _r1, layer=layer: layer.msa_transition(mm, ch["chunk_size_transition_msa"]),
                m,
                lay,
                shard_tokens=True,
                token_dim=-2,
                m_layout="token_sharded",
            )
        else:
            m = m + layer.msa_transition(m, ch["chunk_size_transition_msa"])
        _opm_add_(layer.outer_product_mean, z, m, msa_mask, ch["chunk_size_outer_product"], lay, tok)
        if i == 0:
            m_census()
        zs = _presharded_stack([layer.pairformer_layer], z[0], pm, lay, use_kernels)
        assert zs.data_ptr() == z.data_ptr()
        _STATE["calls"]["msa_blocks_rows"] += 1
    return z


MSA_PARK_ENV = "ROWPAIR_MSA_PARK_Z"  # Set to 0 to clone the shard instead of offloading z to host memory.


def _msa_entry_park(z_loc):
    """Copy the trunk's z rows to pinned host memory for the residual at boltz2.py:473.

    Returns None when the MSA module should work on a clone instead.
    """
    from opt_core.mem.rowpair import evidence as EV

    word = (os.environ.get(MSA_PARK_ENV, "") or "1").strip().lower()
    if word in ("0", "off", "clone") or not z_loc.is_cuda or not z_loc.is_contiguous():
        EV.record_schedule(
            msa_z_entry="device_clone"
            + ("" if word in ("0", "off", "clone") else (":cpu" if not z_loc.is_cuda else ":noncontiguous"))
        )
        return None
    TRK = _core_mod("trunk")
    park = TRK.ShardPark(z_loc, park=True, name="z_msa_entry", release_device=False)
    if not park.park:
        EV.record_schedule(msa_z_entry="device_clone:park_declined")
        return None
    EV.record_schedule(
        msa_z_entry="parked:" + str(park.where), msa_z_entry_gib=round(park.nbytes / 2**30, 3), msa_z_park_s=park.park_s
    )
    _STATE["calls"]["msa_z_parked"] = _STATE["calls"].get("msa_z_parked", 0) + 1
    return park


def _add_parked_rows_(z_loc, park) -> None:
    """Add the offloaded rows to `z_loc` block by block, then release the host copy."""
    import time as _time
    import torch
    from opt_core.mem.rowpair import evidence as EV

    SHD = _core_mod("shard")
    R, N, C = int(z_loc.shape[-3]), int(z_loc.shape[-2]), int(z_loc.shape[-1])
    rows, _src = SHD.choose_block_rows(N=N, C=C, elem_bytes=int(z_loc.element_size()), n_max=R)
    t0 = _time.time()
    for i0 in range(0, R, rows):
        i1 = min(R, i0 + rows)
        z_loc[..., i0:i1, :, :].add_(park.block(i0, i1))
    if z_loc.is_cuda:
        torch.cuda.synchronize(z_loc.device)
    park.release()
    EV.record_schedule(msa_z_readd_s=round(_time.time() - t0, 3), msa_z_readd_rows=int(rows))


def _distogram_rows(dm, z_loc, lay):
    """Compute this rank's output rows of DistogramModule.forward (trunkv2.py:811-828).

    Returns [1, R, N, num_distograms, num_bins].
    """
    if _sym_blocks_streamed():
        import torch
        from opt_core.mem.rowpair import evidence as EV

        D = _core_mod("dist")
        R, N = int(z_loc.shape[1]), int(z_loc.shape[2])
        rows = _sym_zT_step(lay, N, int(z_loc.shape[-1]), int(z_loc.element_size()))
        out, n = None, 0
        # Every rank must finish this loop, since it runs collectives.
        for i0, i1, zT_blk in D.transpose_blocks(z_loc[0], lay, step=int(rows)):
            n += 1
            if i1 <= i0:
                continue
            # Keep x contiguous so the Linear runs the same GEMM as the whole-shard path below.
            x = torch.empty_like(z_loc[:, i0:i1])
            torch.add(z_loc[:, i0:i1], zT_blk.unsqueeze(0), out=x)
            y = dm.distogram(x).reshape(1, i1 - i0, N, dm.num_distograms, dm.num_bins)
            if out is None:
                out = torch.empty((1, R, N, dm.num_distograms, dm.num_bins), dtype=y.dtype, device=y.device)
            out[:, i0:i1] = y
            del x, y, zT_blk
        if out is None:
            out = dm.distogram(z_loc).reshape(1, R, N, dm.num_distograms, dm.num_bins)
        EV.record_schedule(disto_zT="blocks", disto_zT_blocks=int(n), disto_zT_rows=int(rows))
        _STATE["calls"]["transposes"] += 1
        _STATE["calls"]["distogram_rows"] += 1
        return out
    zt = _zT_rows(z_loc, lay)
    x = z_loc + zt
    del zt
    out = dm.distogram(x).reshape(x.shape[0], x.shape[1], x.shape[2], dm.num_distograms, dm.num_bins)
    _STATE["calls"]["distogram_rows"] += 1
    return out


def _sym_zT_step(lay, N: int, C: int, elem_bytes: int) -> int:
    """Return the number of rows per block when computing z + z^T.

    This must be the same on every rank, or mismatched all-to-all calls can hang.
    """
    n_max = int(getattr(lay, "n_max", None) or max(int(lay.nrows(q)) for q in range(int(lay.P))))
    rows, _src = _core_mod("shard").choose_block_rows(
        N=int(N), C=int(C), elem_bytes=int(elem_bytes), n_max=max(1, n_max)
    )
    return max(1, int(rows))


SYM_ZT_ENV = "ROWPAIR_SYM_ZT"


def _sym_blocks_streamed() -> bool:
    word = (os.environ.get(SYM_ZT_ENV, "") or "blocks").strip().lower()
    if word not in ("blocks", "whole", "1", "0"):
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"invalid {SYM_ZT_ENV}={word!r}, expected blocks or whole (or unset)", lever="n_gpu")
    if word not in ("blocks", "1"):
        return False
    cm = _core_mod("dist").comm()
    if not bool(getattr(cm, "has_all_to_all", True)):  # Without all_to_all, fall back to the whole-shard transpose.
        from opt_core.mem.rowpair import evidence as EV

        EV.record_schedule(sym_zT=f"whole:no_all_to_all:{getattr(cm, 'backend', None) or type(cm).__name__}")
        return False
    return True


def _trunk_sharded(model, feats, recycling_steps: int):
    """Run Boltz2.forward's trunk (boltz2.py:414-491) with the pair tensor z kept row-sharded.

    Returns (s_inputs, s, z_loc, pd_loc, mask, pair_mask, lay).
    """
    import torch

    TRK = _core_mod("trunk")
    t0 = time.time()
    s_inputs = model.input_embedder(feats)
    s_init = model.s_init(s_inputs)
    N = int(s_inputs.shape[1])
    if int(s_inputs.shape[0]) != 1:
        raise Refused(f"Boltz2.forward with n_gpu={_STATE['P']} requires batch size 1, got {int(s_inputs.shape[0])}")
    lay = _layout(N)
    if not _STATE["contract_checked"]:
        _check_attention_contract(model)
        _guard_parameters_replicated(model)
        _STATE["contract_checked"] = True
    _mark("trunk_entry")
    _pair_planes_to_host(feats)
    mask = feats["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]
    pm = pair_mask[0]
    C_z = int(model.z_init_2.weight.shape[0])
    template_module = msa_module = pairformer_module = None
    if model.run_trunk_and_structure:
        if model.use_templates:
            template_module = (
                model.template_module._orig_mod
                if (model.is_template_compiled and not model.training)
                else model.template_module
            )  # noqa: SLF001
            if type(template_module).__name__ != "TemplateV2Module":
                raise Refused(
                    f"{type(template_module).__name__} is not supported with n_gpu={_STATE['P']}. Only "
                    "TemplateV2Module is supported."
                )
        msa_module = model.msa_module._orig_mod if (model.is_msa_compiled and not model.training) else model.msa_module  # noqa: SLF001
        pairformer_module = (
            model.pairformer_module._orig_mod
            if (model.is_pairformer_compiled and not model.training)
            else model.pairformer_module
        )  # noqa: SLF001

    def init_rows_fn(g0, g1):
        _STATE["calls"]["init_blocks"] += 1
        return _z_init_rows(model, s_inputs, feats, g0, g1)

    def recycle_update_fn(z_rows):  # Follows boltz2.py:455.
        return model.z_recycle(model.z_norm(z_rows))

    def single_recycle_fn(s, cycle):  # Follows boltz2.py:454.
        _STATE["calls"]["recycles"] += 1
        return s_init + model.s_recycle(model.s_norm(s))

    def template_fn(z_loc, cycle):  # Follows boltz2.py:464.
        if not _template_rows_elided_(template_module, z_loc, feats, lay):
            z_loc.add_(_template_rows(template_module, z_loc, feats, pair_mask, lay, model.use_kernels))
        _mark("after_template")
        return z_loc

    def msa_fn(z_loc, cycle):  # Follows boltz2.py:473.
        park = _msa_entry_park(z_loc)  # Copy the trunk's z to host so the MSA module can update z_loc in place.
        if park is None:
            z_loc.add_(_msa_rows(msa_module, z_loc, s_inputs, feats, pair_mask, lay, model.use_kernels))
        else:
            _msa_rows(msa_module, z_loc, s_inputs, feats, pair_mask, lay, model.use_kernels, in_place=True)
            _add_parked_rows_(z_loc, park)
        _mark("after_msa")
        return z_loc

    def pairstack_fn(s, z_loc, cycle):  # Follows boltz2.py:483.
        s, zs = _presharded_stack(pairformer_module.layers, z_loc[0], pm, lay, model.use_kernels, s=s, mask=mask)
        assert zs.data_ptr() == z_loc.data_ptr()
        _mark("after_pairstack")
        return s, z_loc

    _STATE["calls"]["trunk_rows"] += 1
    if model.run_trunk_and_structure:
        out = TRK.run_trunk_sharded(
            lay,
            n_cycles=int(recycling_steps) + 1,
            init_rows_fn=init_rows_fn,
            init_like=s_inputs.new_empty((1, N, C_z), dtype=torch.float32),
            recycle_update_fn=recycle_update_fn,
            s_init=s_init,
            single_recycle_fn=single_recycle_fn,
            template_fn=template_fn if template_module is not None else None,
            msa_fn=msa_fn,
            pairstack_fn=pairstack_fn,
            s_input=s_inputs,
            init_rows=None,
            gather="none",
            census_fn=None,
            log=_say,
        )
        s, z_loc = out.s, out.z
    else:
        s = torch.zeros_like(s_init)
        z_loc = s_inputs.new_zeros((1, _R(lay), N, C_z), dtype=torch.float32)
    pd_loc = _distogram_rows(model.distogram_module, z_loc, lay)
    _mark("distogram")
    _STATE["wall_s"]["trunk"] += time.time() - t0
    return s_inputs, s, z_loc, pd_loc, mask, pair_mask, lay


class TrunkShard:
    """This rank's trunk pair rows and the state the heads need.

    Heads read trunk rows through `zplan.source()` or `zplan.begin(i)`, since `z_loc` storage may be
    released or overwritten.
    """

    __slots__ = ("s_inputs", "s", "z_loc", "pd_loc", "mask", "pair_mask", "lay", "feats", "zplan")

    def __init__(self, s_inputs, s, z_loc, pd_loc, mask, pair_mask, lay, feats, zplan=None):
        self.s_inputs, self.s, self.z_loc, self.pd_loc, self.mask, self.pair_mask, self.lay, self.feats = (
            s_inputs, s, z_loc, pd_loc, mask, pair_mask, lay, feats,
        )
        self.zplan = zplan


ZTRUNK_LEVERS = ("ROWPAIR_FREE_ZTRUNK", "ROWPAIR_CONF_PARK_ZTRUNK")


def _ztrunk_plan(T: "TrunkShard", passes: int):
    """Plan whether each confidence pass keeps, offloads or overwrites the trunk's z rows.

    There is one pass per diffusion sample.
    """
    return _core_mod("heads").ZTrunkPlan(T.z_loc, passes=max(1, int(passes)), name="z_trunk", log=_say)


def _ztrunk_close(T: "TrunkShard"):
    plan = T.zplan
    plan.close()
    rec = dict(plan.record())
    _STATE["ztrunk"] = rec
    if plan.consumed:
        words = [str(w) for w in (rec.get("words") or []) if w]
        return ConsumedRows("z", ",".join(words) or "consumed", T.z_loc.shape)
    return T.z_loc


class ConsumedRows:
    """Placeholder for z after the confidence stage has consumed the trunk rows."""

    __slots__ = ("name", "word", "shape")

    def __init__(self, name: str, word: str, shape):
        self.name, self.word, self.shape = str(name), str(word), tuple(int(x) for x in shape)

    def __repr__(self):
        return f"ConsumedRows({self.name} {self.shape}: {self.word})"

    def __getattr__(self, attr):
        if attr.startswith("__"):  # Dunder lookups by copy, pickle and NumPy expect AttributeError.
            raise AttributeError(attr)
        raise Refused(
            f"dict_out[{self.name!r}].{attr} is unavailable because the confidence stage consumed the trunk pair rows "
            f"{self.shape} ({self.word}). Run with {' '.join(k + '=0' for k in ZTRUNK_LEVERS)} to keep them (for "
            "example, for write_embeddings)"
        )


HEADS: Dict[str, Optional[Callable]] = {
    "diffusion_conditioning_rows": None,
    "sample_sharded": None,
    "confidence_rows": None,
}


def _bind_heads() -> None:
    import importlib

    try:
        RH = importlib.import_module("boltz2_opt.rowpair_heads")
    except ModuleNotFoundError as e:
        if e.name != "boltz2_opt.rowpair_heads":
            raise
        _STATE["heads_module"] = "absent"
        return
    bound = []
    for k, fn in getattr(RH, "HEADS", {}).items():
        if k in HEADS and callable(fn):
            HEADS[k] = fn
            bound.append(k)
    _STATE["heads_module"] = "bound:" + ",".join(sorted(bound))


def _head(name: str):
    """Return the head function bound to `name`, raising if it is unbound."""
    fn = HEADS.get(name)
    if fn is None:
        raise Refused(
            f"head {name} is not available with n_gpu={_STATE['P']} (boltz2_opt.rowpair_heads: "
            f"{_STATE.get('heads_module')})"
        )
    return fn


def sync_policy() -> str:
    from .registry import LEVERS

    w = os.environ.get(LEVERS["rowpair_tp"]["sync_switch"], LEVERS["rowpair_tp"]["sync_default"]).strip().lower()
    if w not in ("bcast", "guard"):
        raise Refused(f"invalid {LEVERS['rowpair_tp']['sync_switch']}={w!r}, expected bcast or guard")
    return w


def _generators_from_rank0() -> None:
    """Copy rank 0's CPU and CUDA RNG states to all ranks, or check they match."""
    import torch

    comm = _core_mod("dist").comm()
    mine = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}
    ref = comm.broadcast_obj({k: (v.cpu() if v is not None else None) for k, v in mine.items()}, src=0)
    differed = (not torch.equal(mine["cpu"], ref["cpu"])) or (
        mine["cuda"] is not None and ref["cuda"] is not None and not torch.equal(mine["cuda"].cpu(), ref["cuda"])
    )
    if sync_policy() == "guard":
        bad = [i for i, d in enumerate(comm.allgather_obj(bool(differed))) if d]
        _STATE["calls"]["rng_guarded"] += 1
        if bad:
            raise Refused(
                f"generator states on ranks {bad} differ from rank 0 at the start of the sharded "
                "forward (sync policy guard)"
            )
        return
    torch.set_rng_state(ref["cpu"])
    if mine["cuda"] is not None and ref["cuda"] is not None:
        torch.cuda.set_rng_state(ref["cuda"])
    _STATE["calls"]["rng_bcast"] += 1
    if differed:
        _STATE["calls"]["rng_bcast_corrected"] += 1


def _forward_sharded(
    self,
    feats,
    recycling_steps: int = 0,
    num_sampling_steps=None,
    multiplicity_diffusion_train: int = 1,
    diffusion_samples: int = 1,
    max_parallel_samples=None,
    run_confidence_sequentially: bool = False,
):
    """Run Boltz2.forward (boltz2.py:401-606, the predict path) with the trunk and heads row-sharded."""
    import torch

    if self.training:
        raise Refused(f"Boltz2.forward in training mode is not supported with n_gpu={_STATE['P']}.")
    TG = sys.modules.get("boltz2_opt.templates")
    if TG is not None and TG.report().get("installed"):
        TG.check_batch(feats)
    _generators_from_rank0()
    with torch.set_grad_enabled(False):
        T = TrunkShard(*_trunk_sharded(self, feats, recycling_steps), feats)
        T.zplan = _ztrunk_plan(T, passes=diffusion_samples if self.confidence_prediction else 1)
        s, s_inputs = T.s, T.s_inputs
        dict_out = {"s": s}
        if self.run_trunk_and_structure and not self.skip_run_structure:
            diffusion_conditioning = _head("diffusion_conditioning_rows")(self, T)
            _STATE["calls"]["zcond_rows"] += 1
            _mark("diffusion_start")
            sample_kw = dict(
                s_trunk=s.float(),
                s_inputs=s_inputs.float(),
                feats=feats,
                num_sampling_steps=num_sampling_steps,
                atom_mask=feats["atom_pad_mask"].float(),
                multiplicity=diffusion_samples,
                max_parallel_samples=max_parallel_samples,
                steering_args=self.steering_args,
                diffusion_conditioning=diffusion_conditioning,
            )
            with torch.autocast("cuda", enabled=False):
                struct_out = _head("sample_sharded")(self, T, **sample_kw)
                _STATE["calls"]["dit_blocks_sharded"] += 1
                dict_out.update(struct_out)
            if self.predict_bfactor:
                dict_out["pbfactor"] = self.bfactor_module(s)
            _mark("diffusion_peak")
        if self.confidence_prediction:
            _mark("confidence")
            x_pred = (
                dict_out["sample_atom_coords"].detach()
                if not self.skip_run_structure
                else feats["coords"].repeat_interleave(diffusion_samples, 0)
            )
            dict_out.update(_head("confidence_rows")(self, T, x_pred, diffusion_samples, run_confidence_sequentially))
            _STATE["calls"]["conf_rows"] += 1
        dict_out["pdistogram"] = T.pd_loc  # Contains only this rank's rows.
        dict_out["z"] = _ztrunk_close(T)
    _mark("done")
    return dict_out


def _install_trunk(module=None) -> None:
    """Replace Boltz2.forward with the sharded forward (idempotent)."""
    if _STATE["trunk_installed"]:
        return
    B2 = module if module is not None else sys.modules.get(MODEL_MODULE)
    if B2 is None:
        import importlib

        B2 = importlib.import_module(MODEL_MODULE)
    _STATE["orig"]["boltz2_forward"] = B2.Boltz2.forward
    B2.Boltz2.forward = _forward_sharded
    _bind_heads()
    _install_rng_guard(_core()[0])
    _STATE["trunk_installed"] = True
    _say(
        f"{TAG} ROWPAIR trunk installed rank={_STATE['rank']}/{_STATE['P']}: Boltz2.forward replaced by the "
        f"row-sharded trunk (heads {_STATE.get('heads_module')})"
    )


def apply(spec=None) -> List[str]:
    """Init the process group and install the sharded forward (idempotent)."""
    if _STATE["installed"]:
        return list(LEVERS)
    P = n_gpu()
    if P <= 1:
        raise Refused(f"boltz2_opt.rowpair requires n_gpu > 1 ({ENV_P} is unset or 1)")
    tpx_bind()
    D = _core()[0]
    world, rank, device = D.init_from_env()
    if int(world) != P:
        raise Refused(f"{ENV_P}={P} but the rank environment has world={world} (ROWPAIR_WORLD)")
    from boltz.model.layers.attentionv2 import AttentionPairBias as APBV2

    _STATE.update(installed=True, P=P, rank=int(rank), device=str(device), apb_class=APBV2.__name__, t0=time.time())
    hook = rowpair_msa.install_batch_transfer()
    mod = sys.modules.get(MODEL_MODULE)
    if mod is not None and hasattr(mod, "Boltz2"):
        _install_trunk(mod)
    elif mod is not None:
        raise Refused(
            f"boltz2_opt.rowpair must be attached after {MODEL_MODULE} has finished importing "
            "(worker_launch.ATTACH['tp'])"
        )
    else:
        from boltz2_opt.worker_launch import _AfterImport

        sys.meta_path.insert(0, _AfterImport(MODEL_MODULE, _install_trunk))
    _say(
        f"{TAG} ROWPAIR installed rank={rank}/{P} device={device} sharded=trunk(pair init, recycling, template, MSA, "
        f"Pairformer, distogram) replicated={';'.join(REPLICATED)} gathered={';'.join(GATHERED)} "
        f"msa_m={rowpair_msa.m_layout()} msa_host={rowpair_msa.host_mode() or 'off'} "
        f"batch_hook={'bound' if hook else 'armed'} {_core_mod('rankdata').data_form_word(rowpair_msa.FEATS_FORM)}"
    )
    return list(LEVERS)


def _install_rng_guard(D) -> None:
    """Wrap AtomDiffusion.sample to check that all ranks share a CUDA RNG state."""
    import torch
    from boltz.model.modules import diffusionv2 as DV

    orig = DV.AtomDiffusion.sample
    if getattr(orig, "_boltz2_opt_rng_guard", False):
        return

    def sample(self, *a, **kw):
        if torch.cuda.is_available() and str(_STATE.get("device") or "").startswith("cuda"):
            st = torch.cuda.get_rng_state().to(device="cuda", dtype=torch.float32)
            D.allreduce_checksum(st, "cuda_rng_state@AtomDiffusion.sample")
            _STATE["guards"]["rng_checked"] += 1
        return orig(self, *a, **kw)

    sample._boltz2_opt_rng_guard = True
    _STATE["orig"]["diffusion_sample"] = orig
    DV.AtomDiffusion.sample = sample


def peak_gib() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / 2**30, 3)
    except Exception:
        pass
    return None


def tp_exports() -> Dict[str, Optional[str]]:
    return {k: os.environ.get(k) for k in modes.TP_EXPORTS}


def report() -> Dict[str, Any]:
    lay_facts = {str(n): (l.facts() if hasattr(l, "facts") else repr(l)) for n, l in _STATE["layouts"].items()}
    sched = {}
    try:
        from opt_core.mem.rowpair import evidence as EV

        sched = dict(EV.schedule())
    except Exception as e:  # noqa: BLE001  # Record the error so that the report is still produced.
        _STATE["errors"].append(f"schedule: {type(e).__name__}: {e}")
    return {
        "installed": bool(_STATE["installed"]),
        "applied": list(LEVERS) if _STATE["installed"] else [],
        "n_gpu": int(_STATE["P"]),
        "tp_exports": tp_exports(),
        "msa_host": rowpair_msa.report(),
        "ztrunk": _STATE.get("ztrunk"),
        "rank": int(_STATE["rank"]),
        "device": _STATE["device"],
        "trunk_installed": bool(_STATE["trunk_installed"]),
        "sharded": [
            "pair_init",
            "recycling",
            "TemplateV2Module",
            "MSAModule",
            "PairformerModule (trunk)",
            "DistogramModule",
            "PairformerModule (confidence: sharded at entry, gathered at exit)",
        ],
        "replicated": list(REPLICATED),
        "host_rows": list(HOST_ROWS),
        "heads_bound": {k: (v is not None) for k, v in HEADS.items()},
        "gathered": ([] if all(v is not None for v in HEADS.values()) else list(GATHERED)),
        "pending_seams": ([] if all(v is not None for v in HEADS.values()) else list(PENDING_SEAMS)),
        "required_calls": list(REQUIRED_CALLS),
        "replaced_levers": sorted(REPLACED_LEVERS),
        "replaced_levers_why": dict(REPLACED_LEVERS),
        "bypassed_levers": list(BYPASSED_LEVERS),
        "heads_module": _STATE.get("heads_module"),
        "pair_shaped_on_device": sorted(_STATE.get("pair_shaped_on_device") or ()),
        "parked_unread": sorted(_STATE.get("parked_unread") or ()),
        "sync_policy": sync_policy() if _STATE["installed"] else None,
        "diff_noise": (
            "bcast_rank0_state+rng_state_bcast" if (_STATE["installed"] and sync_policy() == "bcast") else "guard"
        ),
        "layouts": lay_facts,
        "rows_census": _STATE["rows_census"],
        "calls": dict(_STATE["calls"]),
        "schedule": sched,
        "peak_alloc_gib": peak_gib(),
        "wall_s": dict(_STATE["wall_s"]),
        "guards": dict(_STATE["guards"]),
        "tpx": tpx_report(),
        "errors": list(_STATE["errors"]),
    }


def reset_for_tests() -> None:
    orig = _STATE["orig"]
    try:
        B2 = sys.modules.get(MODEL_MODULE)
        if B2 is not None and "boltz2_forward" in orig:
            B2.Boltz2.forward = orig["boltz2_forward"]
        if "diffusion_sample" in orig:
            from boltz.model.modules import diffusionv2 as DV

            DV.AtomDiffusion.sample = orig["diffusion_sample"]
    except ImportError:
        pass
    rowpair_msa.reset_for_tests()
    _STATE["ztrunk"] = None
    _STATE.update(
        {
            "installed": False,
            "P": 1,
            "rank": 0,
            "device": None,
            "orig": {},
            "layouts": {},
            "rows_census": None,
            "calls": dict(_CALLS0),
            "guards": {"inputs_checked": 0, "inputs_equal": 0, "rng_checked": 0, "replicated_checked": 0},
            "errors": [],
            "wall_s": {"sharded_modules": 0.0, "trunk": 0.0},
            "t0": None,
            "trunk_installed": False,
            "contract_checked": False,
            "contract_stats": {},
            "pair_shaped_on_device": set(),
            "parked_unread": set(),
            "tpx": None,
        }
    )
