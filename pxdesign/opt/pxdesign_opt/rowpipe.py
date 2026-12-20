# Parts are from Protenix's transformer.py, embedders.py and diffusion.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): precomputes the pair terms in blocks
# of rows, to save memory.
"""Compute the pair terms of the hoist module's `prepare_cache` in row slabs, for mode `big`.

The pair tensor `pair_z` is not kept. Relative-position features are built with the comparisons,
clips, one-hot widths and feature order of `protenix/model/modules/embedders.py`
`RelativePositionEncoding.forward`.
"""

import os
import sys
import time
from typing import Any, Dict

TAG = "rowpipe"
ROWS = 256
# Maximum token-pair rows per slab (slab rows × N_tok, the M of each slab GEMM). cuBLAS selects fp32
# GEMM kernels by problem shape; on the pinned H100 stack (compute capability 9.0) slab GEMMs of M ≤
# 37 950 return the rows of stock's plane GEMMs (M = N_sample·N_tok²) bit for bit and slab GEMMs of
# M ≥ 70 400 do not (a different fp32 summation order — measured at N_tok 275: slabs of 55 / 128 /
# 137 / 138 rows identical to stock, 256 / 275 rows not). The cap keeps every slab at or below that
# size. Results may still differ slightly from upstream's, since the library selects the kernel.
# Devices not in GEMM_ROWS_BY_CC use this value.
GEMM_ROWS = 32768
# The cap for each compute capability (see `gemm_rows_cap`). On the A100 (8.0, same stack) the
# library's selection runs the other way: slab GEMMs of M ≥ 20 800 return stock's plane rows bit for
# bit at every N_sample (1 / 5 / 10 / 16) and every N_tok measured (191–700; slabs up to the whole
# plane, M 490 000), slab GEMMs of M ≤ 20 437 do not (the 16 pair biases and the encoder term at
# every such M; the pair path in bands; the relative-position Linear below M ≈ 5 000).
#
# With the balanced slabs of `slab_rows`, a cap of 65536 keeps every slab at M ≥ 20 800 for 145–1452
# tokens. A cap of 32768 would leave a slab at M ≤ 20 437 for 182–202 tokens. Above 1452 tokens,
# slabs have at most 65536 // N_tok rows, and the last, shorter slab may have M below 20 800.
#
# Below 145 tokens, one slab holds the whole pair tensor, which is the shape `h1` already uses. For
# `h2` and the encoder term, M is then below the kernel selection threshold even when upstream's
# N_sample·N_tok² is above it.
GEMM_ROWS_BY_CC = {"9.0": GEMM_ROWS, "8.0": 65536}
CARRIER_ROWS = 1  # Row count of the empty `pair_z` placeholder.
HOIST_MODULE = "pxd_hoisting.hoist"
# Same order as RelativePositionEncoding.input_feature.
RELPE_FEATURES = ("asym_id", "residue_index", "entity_id", "sym_id", "token_index")
_STATE: Dict[str, Any] = {"prepares": 0, "last": {}}


def capability(device=None):
    """Return the CUDA compute capability as "major.minor", or None."""
    if device is None or getattr(device, "type", None) != "cuda":
        return None
    import torch

    cc = torch.cuda.get_device_capability(device)
    return "%d.%d" % (int(cc[0]), int(cc[1]))


def gemm_rows_cap(cc=None, device=None) -> int:
    """Return the maximum token pairs per slab for a compute capability or device."""
    if cc is None:
        cc = capability(device)
    if cc is None:
        return GEMM_ROWS
    key = cc if isinstance(cc, str) else "%d.%d" % (int(cc[0]), int(cc[1]))
    return GEMM_ROWS_BY_CC.get(key, GEMM_ROWS)


def gemm_rows_words(cc) -> str:
    tabled = cc is None or cc in GEMM_ROWS_BY_CC
    return f"gemm_rows={gemm_rows_cap(cc=cc)} cc={cc or 'none'}" + (
        "" if tabled else " (no tuned value for this GPU, using the default)"
    )


def slab_rows(n_token: int, rows=None, gemm_rows=None) -> int:
    """Return the number of token rows per slab, chosen to balance slab sizes."""
    rows = ROWS if rows is None else rows
    gemm_rows = GEMM_ROWS if gemm_rows is None else gemm_rows
    n = max(1, int(n_token))
    cap = max(1, min(int(rows), int(gemm_rows) // n, n))
    n_slabs = -(-n // cap)
    return -(-n // n_slabs)


def relpe_rows(relpe, feats, i0: int, i1: int):
    """Compute the relative position encoding for query rows [i0, i1).

    Follows `RelativePositionEncoding.forward` (embedders.py:136-240). Returns [..., i1 - i0, N_tok, c_z].
    """
    import torch
    import torch.nn.functional as F

    asym, res, ent, sym, tok = (feats[k] for k in RELPE_FEATURES)
    r = slice(i0, i1)
    b_same_chain = (asym[..., r, None] == asym[..., None, :]).long()
    b_same_residue = (res[..., r, None] == res[..., None, :]).long()
    b_same_entity = (ent[..., r, None] == ent[..., None, :]).long()
    d_residue = torch.clip(
        input=res[..., r, None] - res[..., None, :] + relpe.r_max, min=0, max=2 * relpe.r_max
    ) * b_same_chain + (1 - b_same_chain) * (2 * relpe.r_max + 1)
    a_rel_pos = F.one_hot(d_residue, 2 * (relpe.r_max + 1))
    d_token = torch.clip(
        input=tok[..., r, None] - tok[..., None, :] + relpe.r_max, min=0, max=2 * relpe.r_max
    ) * b_same_chain * b_same_residue + (1 - b_same_chain * b_same_residue) * (2 * relpe.r_max + 1)
    a_rel_token = F.one_hot(d_token, 2 * (relpe.r_max + 1))
    d_chain = torch.clip(
        input=sym[..., r, None] - sym[..., None, :] + relpe.s_max, min=0, max=2 * relpe.s_max
    ) * b_same_entity + (1 - b_same_entity) * (2 * relpe.s_max + 1)
    a_rel_chain = F.one_hot(d_chain, 2 * (relpe.s_max + 1))
    x = torch.cat([a_rel_pos, a_rel_token, b_same_entity[..., None], a_rel_chain], dim=-1).float()
    return relpe.linear_no_bias(x)


def pair_rows(cond, feats, z_trunk, i0: int, i1: int, inplace_safe: bool, use_conditioning: bool = True):
    """Compute rows [i0, i1) of the diffusion pair conditioning (optimization `h1`).

    Follows the `DiffusionConditioning.forward` pair lines (H1, diffusion.py:123-133).
    """
    import torch

    zt = z_trunk[..., i0:i1, :, :]
    if not use_conditioning:
        zt = 0 * zt
    pair_z = torch.cat(tensors=[zt, relpe_rows(cond.relpe, feats, i0, i1)], dim=-1)
    pair_z = cond.linear_no_bias_z(cond.layernorm_z(pair_z))
    if inplace_safe:
        pair_z += cond.transition_z1(pair_z)
        pair_z += cond.transition_z2(pair_z)
    else:
        pair_z = pair_z + cond.transition_z1(pair_z)
        pair_z = pair_z + cond.transition_z2(pair_z)
    return pair_z


def pair_derived(dm, input_feature_dict, z_trunk, inplace_safe: bool, use_conditioning: bool, rows: int):
    """Compute the token pair biases and encoder pair term in row slabs.

    Returns the per-block biases, the encoder term, an empty `pair_z` placeholder and the slab count.
    """
    import torch
    from protenix.model.utils import expand_at_dim, permute_final_dims

    cond = dm.diffusion_conditioning
    enc = dm.atom_attention_encoder
    blocks = list(dm.diffusion_transformer.blocks)
    N = int(z_trunk.shape[-2])
    R = max(1, min(int(rows), N))
    tb = None
    z16 = None
    n_slabs = 0
    for i0 in range(0, N, R):
        i1 = min(N, i0 + R)
        zs = pair_rows(cond, input_feature_dict, z_trunk, i0, i1, inplace_safe, use_conditioning)
        z_e = expand_at_dim(zs, dim=-4, n=1)
        z32 = z_e.to(dtype=torch.float32)
        for j, blk in enumerate(blocks):
            apb = blk.attention_pair_bias
            b = permute_final_dims(apb.linear_nobias_z(apb.layernorm_z(z32)), [2, 0, 1])
            if tb is None:
                tb = [b.new_empty((*b.shape[:-2], N, N)) for _ in blocks]  # [..., 1, H, N, N] fp32, contiguous.
            tb[j][..., i0:i1, :] = b
            del b
        e = enc.linear_no_bias_z(enc.layernorm_z(z_e))
        if z16 is None:
            z16 = e.new_empty((*e.shape[:-3], N, N, e.shape[-1]))
        z16[..., i0:i1, :, :] = e
        del zs, z_e, z32, e
        n_slabs += 1
    carrier = z_trunk.new_empty((CARRIER_ROWS, 0), dtype=torch.float32)
    return tb, z16, carrier, n_slabs


def prepare_cache(
    dm, input_feature_dict, s_inputs, s_trunk, z_trunk, inplace_safe, use_conditioning=True, n_sample_shape=0
):
    """Build the hoist module's sampling cache, computing the pair terms in row slabs."""
    if n_sample_shape not in (0, 1, None):
        raise RuntimeError(
            f"[{TAG}] This optimization requires PXD_HOIST_MODE=rows, got PXD_HOIST_MODE=shape "
            f"(N_sample={n_sample_shape})."
        )
    import torch
    import torch.nn.functional as F
    from protenix.model.utils import expand_at_dim, broadcast_token_to_atom, permute_final_dims
    from protenix.model.modules.primitives import rearrange_qk_to_dense_trunk, broadcast_token_to_local_atom_pair

    H = sys.modules[HOIST_MODULE]
    _ns_slice, HSTATE = H._ns_slice, H._STATE
    t0 = time.time()
    cond = dm.diffusion_conditioning
    C: Dict[str, Any] = {}
    if not use_conditioning:
        s_trunk = 0 * s_trunk
    CC = capability(z_trunk.device)
    G = gemm_rows_cap(cc=CC)
    R = slab_rows(int(z_trunk.shape[-2]), gemm_rows=G)
    tb, z16, carrier, n_slabs = pair_derived(dm, input_feature_dict, z_trunk, inplace_safe, use_conditioning, R)
    C["pair_z"] = carrier
    single_s = torch.cat(tensors=[s_trunk, s_inputs], dim=-1)
    C["single_base"] = cond.linear_no_bias_s(cond.layernorm_s(single_s))
    NS = 1
    C["n_sample_shape"] = NS
    C["tok_bias"] = tb
    # Compute the AtomAttentionEncoder invariant part (upstream's lines, verbatim).
    enc = dm.atom_attention_encoder
    atom_to_token_idx = input_feature_dict["atom_to_token_idx"]
    batch_shape = input_feature_dict["ref_pos"].shape[:-2]
    N_atom = input_feature_dict["ref_pos"].shape[-2]
    c_l = enc.linear_no_bias_ref_pos(input_feature_dict["ref_pos"]) + enc.linear_no_bias_ref_charge(
        torch.arcsinh(input_feature_dict["ref_charge"]).reshape(*batch_shape, N_atom, 1)
    )
    if inplace_safe:
        c_l += enc.linear_no_bias_f(
            torch.cat(
                [
                    input_feature_dict[name].reshape(*batch_shape, N_atom, enc.input_feature[name])
                    for name in enc.input_feature
                ],
                dim=-1,
            ).to(dtype=c_l.dtype)
        )
        c_l *= input_feature_dict["ref_mask"].reshape(*batch_shape, N_atom, 1)
    else:
        c_l = c_l + enc.linear_no_bias_f(
            torch.cat(
                [
                    input_feature_dict[name].reshape(*batch_shape, N_atom, enc.input_feature[name])
                    for name in enc.input_feature
                ],
                dim=-1,
            ).to(dtype=c_l.dtype)
        )
        c_l = c_l * input_feature_dict["ref_mask"].reshape(*batch_shape, N_atom, 1)
    q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
        q=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
        k=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
        dim_q=[-2, -1], dim_k=[-2, -1], n_queries=enc.n_queries, n_keys=enc.n_keys, compute_mask=True)
    d_lm = q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
    v_lm = (q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()).unsqueeze(dim=-1)
    p_lm = (enc.linear_no_bias_d(d_lm) * v_lm) * pad_info["mask_trunked"].unsqueeze(dim=-1)
    if inplace_safe:
        p_lm += enc.linear_no_bias_invd(1 / (1 + (d_lm**2).sum(dim=-1, keepdim=True))) * v_lm
        p_lm += enc.linear_no_bias_v(v_lm.to(dtype=p_lm.dtype))
    else:
        p_lm = p_lm + enc.linear_no_bias_invd(1 / (1 + (d_lm**2).sum(dim=-1, keepdim=True))) * v_lm
        p_lm = p_lm + enc.linear_no_bias_v(v_lm.to(dtype=p_lm.dtype))
    s1 = expand_at_dim(s_trunk, dim=-3, n=NS)
    n_token = s1.size(-2)
    c_l = c_l.unsqueeze(dim=-3) + broadcast_token_to_atom(
        x_token=enc.linear_no_bias_s(enc.layernorm_s(s1)), atom_to_token_idx=atom_to_token_idx
    )
    p_lm = (
        p_lm.unsqueeze(dim=-5)
        + broadcast_token_to_local_atom_pair(
            z_token=z16,
            atom_to_token_idx=atom_to_token_idx,
            n_queries=enc.n_queries,
            n_keys=enc.n_keys,
            compute_mask=False,
        )[0]
    )
    del z16
    c_l_q, c_l_k, _ = rearrange_qk_to_dense_trunk(
        q=c_l, k=c_l, dim_q=-2, dim_k=-2, n_queries=enc.n_queries, n_keys=enc.n_keys, compute_mask=False
    )
    if inplace_safe:
        p_lm += enc.linear_no_bias_cl(F.relu(c_l_q[..., None, :]))
        p_lm += enc.linear_no_bias_cm(F.relu(c_l_k[..., None, :, :]))
        p_lm += enc.small_mlp(p_lm)
    else:
        p_lm = (
            p_lm
            + enc.linear_no_bias_cl(F.relu(c_l_q[..., None, :]))
            + enc.linear_no_bias_cm(F.relu(c_l_k[..., None, :, :]))
        )
        p_lm = p_lm + enc.small_mlp(p_lm)
    c_l_full, p_lm_full = c_l, p_lm
    c_l = _ns_slice(c_l, -3, "enc_c_l")
    p_lm = _ns_slice(p_lm, -5, "enc_p_lm")
    C["enc_c_l"] = c_l
    C["enc_p_lm"] = p_lm
    C["n_token"] = n_token

    # Atom transformer pair biases. The decoder reuses the encoder's p_lm.
    def atom_biases(atom_transformer, p):
        out = []
        for blk in atom_transformer.diffusion_transformer.blocks:
            apb = blk.attention_pair_bias
            b = apb.linear_nobias_z(apb.layernorm_z(p))
            # [..., NS, n_heads, n_trunks, n_queries, n_keys]
            out.append(permute_final_dims(b, [3, 0, 1, 2]).contiguous())
        return out

    C["enc_bias"] = [_ns_slice(b, -5, "enc_bias") for b in atom_biases(enc.atom_transformer, p_lm_full)]
    C["dec_bias"] = [
        _ns_slice(b, -5, "dec_bias") for b in atom_biases(dm.atom_attention_decoder.atom_transformer, p_lm_full)
    ]

    # AdaLN terms and gates in the atom blocks depend only on c_l.
    def atom_adaln(atom_transformer, c):
        out = []
        for blk in atom_transformer.diffusion_transformer.blocks:
            apb = blk.attention_pair_bias
            ctb = blk.conditioned_transition_block
            e = {}
            ln_a = apb.layernorm_a
            s_n = ln_a.layernorm_s(c)
            e["attn_gate_s"] = torch.sigmoid(ln_a.linear_s(s_n))
            e["attn_bias_s"] = ln_a.linear_nobias_s(s_n)
            # Cross-attention blocks have a second AdaLN for kv, as in transformer.py AttentionPairBias.forward.
            if apb.cross_attention_mode:
                ln_kv = apb.layernorm_kv
                s_k = ln_kv.layernorm_s(c)
                e["kv_gate_s"] = torch.sigmoid(ln_kv.linear_s(s_k))
                e["kv_bias_s"] = ln_kv.linear_nobias_s(s_k)
            e["attn_out_gate"] = torch.sigmoid(apb.linear_a_last(c))
            s_n2 = ctb.adaln.layernorm_s(c)
            e["tr_gate_s"] = torch.sigmoid(ctb.adaln.linear_s(s_n2))
            e["tr_bias_s"] = ctb.adaln.linear_nobias_s(s_n2)
            e["tr_out_gate"] = torch.sigmoid(ctb.linear_s(c))
            out.append(e)
        return out

    def _slice0(d):
        return {k: _ns_slice(v, -3, "adaln." + k) for k, v in d.items()}

    C["enc_adaln"] = [_slice0(e) for e in atom_adaln(enc.atom_transformer, c_l_full)]
    C["dec_adaln"] = [_slice0(e) for e in atom_adaln(dm.atom_attention_decoder.atom_transformer, c_l_full)]
    del c_l_full, p_lm_full
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    HSTATE["stats"]["prepares"] += 1
    HSTATE["stats"]["prepare_s"].append(round(time.time() - t0, 4))
    _nu = HSTATE.pop("_nonuniform_this_call", [])
    N = int(z_trunk.shape[-2])
    _STATE["prepares"] = int(_STATE["prepares"]) + 1
    _STATE["last"] = {
        "N_token": N,
        "rows": R,
        "n_slabs": n_slabs,
        "gemm_rows": G,
        "cc": CC,
        "prepare_s": round(time.time() - t0, 4),
        "tok_bias_bytes": int(sum(t.numel() * t.element_size() for t in tb)),
        "pair_z_resident_bytes": 0,
    }
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"[pxd_hoist v1.2.2+rowpipe] prepare_cache NS={NS} rows={R} slabs={n_slabs} N_tok={N}: non-uniform "
            f"N_sample row-blocks kept full = {sorted(set(_nu)) or 'none'} ({len(_nu)} tensors); pair_z not "
            f"resident; {gemm_rows_words(CC)}",
            flush=True,
        )
    return C


def apply_rowpipe(hoist_mod=None) -> dict:
    """Replace `pxd_hoisting.hoist.prepare_cache` with this module's version, idempotently."""
    H = hoist_mod or sys.modules.get(HOIST_MODULE)
    if H is None:
        import importlib

        H = importlib.import_module(HOIST_MODULE)
    if getattr(H.prepare_cache, "_pxdesign_opt_lever", None) != "rowpipe":
        H._pxdesign_opt_stock_prepare_cache = H.prepare_cache
        prepare_cache._pxdesign_opt_lever = "rowpipe"
        H.prepare_cache = prepare_cache
    return {
        "prepare_cache_rebound": getattr(H.prepare_cache, "_pxdesign_opt_lever", None) == "rowpipe",
        "resolved_by_global": "prepare_cache"
        in getattr(getattr(H, "_resolve_cache", None), "__code__", prepare_cache.__code__).co_names,
    }


def stats() -> dict:
    return {
        "prepares": _STATE["prepares"],
        "last": dict(_STATE["last"]),
        "rows": ROWS,
        "gemm_rows_default": GEMM_ROWS,
        "gemm_rows_by_cc": dict(GEMM_ROWS_BY_CC),
    }
