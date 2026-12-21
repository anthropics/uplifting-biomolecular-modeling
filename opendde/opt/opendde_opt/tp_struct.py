"""Row-sharded structural-token stage of OpenDDE for multi-GPU `big` mode.

Each rank computes its rows of the structural pair tensor [N_st, N_st, c_z]. Structural row i reads
residue row parent_residue_idx[i], so each rank fetches the residue rows it needs over a ring.

Follows `OpenDDE.expand_to_structural_tokens`, opendde.py:422-538, and copies its code for the
structural feature dict verbatim. The expansion follows `StructuralTokenExpander.forward`
(structural_tokens.py:842-883) in its row-chunked form, `_make_structural_pair_activations_chunked`,
:726-796. The refiner is `structural_token_refiner` (`PairformerStack`). Each is upstream's code,
run on rows.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Iterator, Tuple

MOST_BIAS = 2**31 - 1  # A larger attention bias is split by queries, to stay within 32-bit indexes.

__all__ = [
    "struct_rows_needed", "fetch_rows_ring", "expand_single", "expand_rows", "refine_rows",
    "expand_to_structural_tokens_rows", "REQUIRED_FEATURES", "REPLICATED_BY_DESIGN",
]

# Required structural features, as in opendde.py:435-445.
REQUIRED_FEATURES = (
    "parent_residue_idx",
    "subtoken_role_id",
    "structural_token_index",
    "atom_to_structural_token_idx",
    "atom_to_structural_tokatom_idx",
    "structural_distogram_rep_atom_mask",
    "structural_pae_rep_atom_mask",
    "structural_has_frame",
    "structural_frame_atom_index",
)
# Residue features kept under `residue_level_*`, as in opendde.py:456-471.
RESIDUE_LEVEL_FEATURES = (
    "token_index", "asym_id", "residue_index", "entity_id", "sym_id", "atom_to_token_idx", "atom_to_tokatom_idx",
    "has_frame", "frame_atom_index", "pae_rep_atom_mask", "distogram_rep_atom_mask",
)
REPLICATED_BY_DESIGN = (
    "s_inputs_struct[N_st,c_s_inputs],s_struct[N_st,c_s],structural_token_features[N_st],pair_context[N_st]"
)


def _core():
    from opt_core.mem.rowpair import dist as D, RowpairRefused

    return D, RowpairRefused


def _refuse(msg: str):
    from opt_core.mem.rowpair import RowpairRefused
    from . import tp as _tp

    raise RowpairRefused(f"{_tp.LEVER}: structural stage failed: {msg}")


def _require_sharded(lay, what: str):
    """Return `lay`, raising if it is not sharded across several ranks."""
    D, _ = _core()
    from . import tp as _tp

    return D.require_sharded(lay, f"{_tp.LEVER}: structural stage: {what}", lever=_tp.LEVER)


def _dev_peak_bytes(device) -> int:
    import torch

    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(device))
    return 0


def _record(**facts) -> None:
    try:
        from opt_core.mem.rowpair import evidence as _ev
    except ImportError:  # pragma: no cover
        return
    _ev.record_schedule(**facts)


def struct_rows_needed(parent_idx, lay_st):
    """Return the sorted unique residue rows read by this rank's structural rows."""
    import torch

    parent = parent_idx
    while parent.dim() > 1 and int(parent.shape[0]) == 1:
        parent = parent[0]
    if parent.dim() != 1 or int(parent.shape[0]) != int(lay_st.N):
        _refuse(f"parent_residue_idx must have shape [N_st={lay_st.N}], got {tuple(parent_idx.shape)}")
    rows = parent[int(lay_st.r0) : int(lay_st.r1)].long()
    if rows.numel() and int(rows.min()) < 0:
        _refuse(f"parent_residue_idx has a negative entry ({int(rows.min())}) in rows [{lay_st.r0}, {lay_st.r1})")
    return torch.unique(rows, sorted=True)


def _ring_rows(lay_res) -> int:
    from . import tp as _tp

    return int(_tp._hostgather_rows(lay_res))


def _ring_row_slabs(z_shard, lay) -> Iterator[Tuple[int, object]]:
    """Yield (global start row, block) as each rank's rows pass around the ring.

    Collective: every rank must consume the generator fully. Every rank runs the same number of
    passes, even with no rows left, so none hangs.
    """
    D, _ = _core()
    RB, R = _ring_rows(lay), int(lay.R)
    for j0 in range(0, int(lay.Rmax), RB):
        own = z_shard[j0 : min(j0 + RB, R)] if j0 < R else z_shard[:0]
        for q, x_q in D.ring_blocks(own.contiguous(), lay, rows=(j0, RB)):
            yield int(lay.rows(q).start) + j0, x_q


def fetch_rows_ring(z_res_shard, rows_needed, lay_res) -> Tuple[object, object]:
    """Gather the requested residue pair rows from all ranks' shards.

    Returns (rows [K, N, C], index [K]). Collective: every rank must call it, even with an empty request.
    """
    import bisect
    import torch

    D, _ = _core()
    _require_sharded(lay_res, "fetch_rows_ring")
    if (
        z_res_shard.dim() != 3
        or int(z_res_shard.shape[0]) != int(lay_res.R)
        or int(z_res_shard.shape[1]) != int(lay_res.N)
    ):
        _refuse(
            f"fetch_rows_ring: z_res shard must have shape [R={lay_res.R}, N={lay_res.N}, C], got "
            f"{tuple(z_res_shard.shape)}"
        )
    idx = torch.unique(rows_needed.reshape(-1).long().to(device=z_res_shard.device), sorted=True)
    want = [int(v) for v in idx.tolist()]
    K = len(want)
    N, C = int(lay_res.N), int(z_res_shard.shape[2])
    out = z_res_shard.new_empty((K, N, C))
    got, slabs = 0, len(range(0, int(lay_res.Rmax), _ring_rows(lay_res)))
    for g0, x_q in _ring_row_slabs(z_res_shard, lay_res):
        n = int(x_q.shape[0])
        if not n or not K:
            continue
        lo, hi = bisect.bisect_left(want, g0), bisect.bisect_left(want, g0 + n)
        if hi > lo:
            out[lo:hi] = x_q.index_select(0, idx[lo:hi] - g0)
            got += hi - lo
    mine = (K, got, want[0] if K else None, want[-1] if K else None)
    ranks = D.comm().allgather_obj(mine)  # Share delivery counts so every rank raises together and none hangs.
    bad = [
        f"rank{q}: delivered {g} of K={k} (min={mn} max={mx})"
        for q, (k, g, mn, mx) in enumerate(ranks)
        if g != k or (k and (mn < 0 or mx >= N))
    ]
    if bad:
        _refuse(
            f"fetch_rows_ring: requested residue rows are outside [0, N={N}) or were not delivered: " + "; ".join(bad)
        )
    from . import tp as _tp

    _tp.STATS["zres_ring_rows"] = K
    _record(struct_ring_slabs=slabs, struct_ring_slab_rows=_ring_rows(lay_res))
    return out, idx


def _parent_role(input_feature_dict):
    """Return (parent, role) as in structural_tokens.py:849-850."""
    return input_feature_dict["parent_residue_idx"].long(), input_feature_dict["subtoken_role_id"].long()


def expand_single(expander, input_feature_dict, s_inputs, s):
    """Compute the replicated single representations (s_inputs_struct, s_struct).

    Follows `StructuralTokenExpander.forward` (structural_tokens.py:851-859).
    """
    parent, role = _parent_role(input_feature_dict)
    s_inputs_struct = expander._gather_parent_single(s_inputs, parent) + expander.single_input_role_embedding(role).to(
        dtype=s_inputs.dtype
    )
    s_parent = expander._gather_parent_single(s, parent)
    s_struct = (
        s_parent + expander.single_split_mlp(s_parent) + expander.single_role_embedding(role).to(dtype=s_parent.dtype)
    )
    return s_inputs_struct, s_struct


def _expand_block_rows(expander, lay_st) -> int:
    """Return the number of rows to expand at a time."""
    v = getattr(expander, "pair_chunk_size", None)
    R = max(1, int(lay_st.R))
    return max(1, min(int(v), R)) if v else R


def finite_rows(t, rows: int) -> bool:
    """Check that `t` is finite block by block, avoiding a full-size bool temporary."""
    import torch

    rows = max(1, int(rows))
    n = int(t.shape[0]) if t.dim() else 1
    if t.dim() == 0:
        return bool(torch.isfinite(t))
    for i0 in range(0, n, rows):
        if not bool(torch.isfinite(t[i0 : i0 + rows]).all()):
            return False
    return True


def expand_rows(
    expander,
    input_feature_dict,
    s_inputs,
    s,
    zres_rows,
    zres_index,
    lay_st,
    *,
    rows: int,
    attn_bias_out=None,
    out_dtype=None,
):
    """Compute this rank's z_struct rows [R_st, N_st, c_z] in blocks of `rows`.

    Follows `StructuralTokenExpander._make_structural_pair_activations_chunked`
    (structural_tokens.py:726-796). Optionally writes the extra attention bias rows into
    `attn_bias_out`.
    """
    import torch

    _require_sharded(lay_st, "expand_rows")
    parent, role = _parent_role(input_feature_dict)
    n_struct = int(parent.shape[-1])
    if n_struct != int(lay_st.N):
        _refuse(f"expand_rows: parent_residue_idx has {n_struct} structural tokens, expected N_st={lay_st.N}")
    if n_struct < 1:
        # Message copied from upstream (lines 740-744).
        raise ValueError(f"Structural pair context requires at least one structural token; got {n_struct}.")
    if zres_rows.dim() != 3 or int(zres_rows.shape[0]) != int(zres_index.numel()):
        _refuse(
            f"expand_rows: expected zres_rows [K, N, c_z] and zres_index [K], got {tuple(zres_rows.shape)} and "
            f"[{int(zres_index.numel())}]"
        )
    r0, R = int(lay_st.r0), int(lay_st.R)
    row_parent = parent[r0 : r0 + R]
    n_res = int(zres_rows.shape[1])
    if R and (int(row_parent.min()) < 0 or int(parent.max()) >= n_res):
        _refuse(
            f"expand_rows: parent_residue_idx outside [0, N={n_res}) (min={int(parent.min())} max={int(parent.max())})"
        )
    zres_index = zres_index.to(device=parent.device, dtype=torch.long)
    pos = torch.searchsorted(zres_index, row_parent) if R else row_parent
    if R and (
        int(pos.max()) >= int(zres_index.numel())
        or not bool((zres_index[pos.clamp(max=max(0, int(zres_index.numel()) - 1))] == row_parent).all())
    ):
        _refuse("expand_rows: a parent residue row is missing from the fetched rows (zres_index)")
    if attn_bias_out is not None and (tuple(attn_bias_out.shape) != (R, n_struct)):
        _refuse(
            f"expand_rows: attn_bias_out must have shape [R_st={R}, N_st={n_struct}], got {tuple(attn_bias_out.shape)}"
        )
    context = expander._build_structural_pair_context(input_feature_dict=input_feature_dict, role=role, parent=parent)
    # Allocate the shard in the storage dtype and cast each block into it.
    out = zres_rows.new_empty((R, n_struct, int(zres_rows.shape[2])), dtype=out_dtype or zres_rows.dtype)
    rows = max(1, int(rows))
    for i0 in range(0, R, rows):
        i1 = min(R, i0 + rows)
        row_index = torch.arange(r0 + i0, r0 + i1, device=parent.device)
        # Pairwise entries are [rows, N_st].
        pair_features = expander._build_structural_pair_features_for_rows(context=context, row_index=row_index)
        # Equivalent to _gather_parent_pair_rows(z_res, parent, row_index) on the fetched rows.
        z_chunk = zres_rows.index_select(-3, pos[i0:i1]).index_select(-2, parent)
        delta = expander._pair_project_by_role(z=z_chunk, role=role, pair_features=pair_features, row_index=row_index)
        if delta is not None:
            z_chunk = z_chunk + delta
        z_chunk = z_chunk + expander._make_pair_init_bias(pair_features, dtype=z_chunk.dtype)
        out[i0:i1].copy_(z_chunk)
        if attn_bias_out is not None:
            attn_bias_out[i0:i1].copy_(expander._make_attention_bias(pair_features, dtype=z_chunk.dtype))
        del z_chunk, delta, pair_features, row_index
    _record(struct_expand_rows=rows, struct_expand_stmt="chunked_rows")
    return out


def refine_rows(
    refiner, z_st_shard, lay_st, *, s, extra_attn_bias, pair_mask_rows=None, triangle_attention: str, chunk_size=None
):
    """Run the structural refiner on this rank's rows, updating `z_st_shard` in place.

    Returns (s, z_st_shard). A non-contiguous shard is copied first, so callers must use the
    returned shard.
    """
    import torch
    from opt_core.mem.rowpair import pairstack as _ps
    from . import tp as _tp

    _require_sharded(lay_st, "refine_rows")
    if z_st_shard.dim() != 3 or int(z_st_shard.shape[0]) != int(lay_st.R) or int(z_st_shard.shape[1]) != int(lay_st.N):
        _refuse(
            f"refine_rows: z_struct shard must have shape [R_st={lay_st.R}, N_st={lay_st.N}, c_z], got "
            f"{tuple(z_st_shard.shape)}"
        )
    blocks = list(refiner.blocks)
    single = bool(blocks) and getattr(blocks[0], "c_s", 0) > 0
    s2, ns = (None, 0) if s is None else _tp._lead(s, keep=2)
    if single and s2 is None:
        _refuse("refine_rows: s must not be None when the refiner blocks have c_s > 0")
    if s2 is not None and (s2.dim() != 2 or int(s2.shape[0]) != int(lay_st.N)):
        _refuse(f"refine_rows: s must have shape [N_st={lay_st.N}, c_s], got {tuple(s.shape)}")
    if pair_mask_rows is not None and tuple(pair_mask_rows.shape) != (int(lay_st.R), int(lay_st.N)):
        _refuse(
            f"refine_rows: pair_mask_rows must have shape [R_st={lay_st.R}, N_st={lay_st.N}], got "
            f"{tuple(pair_mask_rows.shape)}"
        )
    if extra_attn_bias is not None and (
        int(extra_attn_bias.shape[-1]) != int(lay_st.N)
        or int(extra_attn_bias.shape[-2]) not in (int(lay_st.R), int(lay_st.N))
    ):
        _refuse(
            f"refine_rows: extra_attn_bias must have shape [..., R_st={lay_st.R}, N_st] or [..., N_st={lay_st.N}, "
            f"N_st], got {tuple(extra_attn_bias.shape)}"
        )
    if z_st_shard.is_cuda:
        torch.cuda.synchronize(z_st_shard.device)
    t0 = time.perf_counter()
    # In deterministic mode, check that the replicated `s` matches across ranks.
    if torch.are_deterministic_algorithms_enabled() and s2 is not None:
        _tp._replicated(s2, f"s@struct_refiner[{len(blocks)}x{lay_st.N}]")
    z_sh = z_st_shard if z_st_shard.is_contiguous() else z_st_shard.contiguous()
    mask_sh = None if pair_mask_rows is None else pair_mask_rows.to(dtype=z_sh.dtype).contiguous()
    if s2 is not None and not s2.is_contiguous():
        s2 = s2.contiguous()
    # With our kernels off, `triatt_kernel=True` selects the route that splits the bias.
    no_kernel = os.environ.get("ROWPAIR_TRIATT_CORE") == "torch"
    fns = [
        _tp._pair_fns(
            blk,
            lay_st,
            triangle_attention=triangle_attention,
            chunk_size=chunk_size,
            extra_attn_bias=extra_attn_bias,
            trimul_rb=_tp._struct_trimul_rb(),
            triatt_kernel=no_kernel and len(blk.tri_att_start.linear.weight) * lay_st.N**2 > MOST_BIAS,
        )
        for blk in blocks
    ]  # `trimul_rb` sets the block size for triangle multiplication to limit memory use.
    # OpenDDE's pair transition takes no mask.
    z_sh, s2 = _ps.pair_stack_(fns, z_sh, mask_sh, lay_st, s=s2, transition_mask=False)
    if z_sh.is_cuda:
        torch.cuda.synchronize(z_sh.device)
    _tp.STATS["struct_presharded_calls"] = int(_tp.STATS.get("struct_presharded_calls") or 0) + 1
    _record(struct_refiner_blocks=len(blocks), struct_refiner_s=round(time.perf_counter() - t0, 3))
    return (None if s is None else _tp._relead(s2, ns)), z_sh


def _structural_feature_dict_pre(input_feature_dict) -> dict:
    """Build the structural feature dict before the expander call.

    Follows upstream verbatim: `OpenDDE.expand_to_structural_tokens` (opendde.py:455-471).
    """
    structural_feature_dict = dict(input_feature_dict)
    for residue_feature in RESIDUE_LEVEL_FEATURES:
        structural_feature_dict[f"residue_level_{residue_feature}"] = input_feature_dict[residue_feature]
    return structural_feature_dict


def _structural_feature_dict_post(
    input_feature_dict, structural_feature_dict, parent, structural_pair_features
) -> dict:
    """Fill in the structural feature dict after the expander call.

    Follows upstream verbatim: `OpenDDE.expand_to_structural_tokens` (opendde.py:492-519).
    """
    structural_feature_dict["token_index"] = input_feature_dict["structural_token_index"].long()
    structural_feature_dict["atom_to_token_idx"] = input_feature_dict["atom_to_structural_token_idx"].long()
    structural_feature_dict["atom_to_tokatom_idx"] = input_feature_dict["atom_to_structural_tokatom_idx"].long()
    for token_feature in ["asym_id", "residue_index", "entity_id", "sym_id"]:
        structural_feature_dict[token_feature] = input_feature_dict[token_feature].index_select(dim=-1, index=parent)
    structural_feature_dict["has_frame"] = input_feature_dict["structural_has_frame"]
    structural_feature_dict["frame_atom_index"] = input_feature_dict["structural_frame_atom_index"]
    structural_feature_dict["pae_rep_atom_mask"] = input_feature_dict["structural_pae_rep_atom_mask"].long()
    structural_feature_dict["distogram_rep_atom_mask"] = input_feature_dict["structural_distogram_rep_atom_mask"].long()
    for feature_name, feature_value in structural_pair_features.items():
        structural_feature_dict[feature_name] = feature_value
    return structural_feature_dict


def expand_to_structural_tokens_rows(
    model,
    input_feature_dict: dict,
    s_inputs,
    s,
    z_res_shard,
    *,
    chunk_size=None,
    inplace_safe: bool = False,
    lazy_relp: bool = True,
):
    """Run the structural-token stage on row shards.

    Follows `OpenDDE.expand_to_structural_tokens` (opendde.py:422-538). Returns
    (structural_feature_dict, s_inputs_struct, s_struct, z_struct), with z_struct as a RowShard.
    Collective: every rank must call it at the same point.
    """
    import torch
    from . import tp as _tp, tp_diffusion as _td

    if not isinstance(z_res_shard, _tp.RowShard):
        _refuse(
            f"expand_to_structural_tokens_rows: z must be a RowShard when n_gpu > 1, got {type(z_res_shard).__name__}"
        )
    if not lazy_relp:
        _refuse("expand_to_structural_tokens_rows: lazy_relp=False is not supported with n_gpu > 1")
    if not getattr(model, "enable_structural_token_expansion", False):
        _refuse("structural token expansion must be enabled when n_gpu > 1")
    if getattr(model, "_maybe_foldcp_mesh", None) is not None and model._maybe_foldcp_mesh() is not None:
        _refuse("Fold-CP is not supported with n_gpu > 1")
    missing = [key for key in REQUIRED_FEATURES if key not in input_feature_dict]
    if missing:  # The message is copied from upstream (opendde.py:446-453).
        raise KeyError(
            "Structural token expansion is enabled, but input_feature_dict is missing required structural feature(s): "
            + ", ".join(missing)
        )
    lay_res = _require_sharded(z_res_shard.lay, "expand_to_structural_tokens_rows")
    z_res = z_res_shard.z
    dev = z_res.device
    peak0 = _dev_peak_bytes(dev)
    t0 = time.perf_counter()
    expander = model.structural_token_expander
    parent, _role = _parent_role(input_feature_dict)
    n_struct = int(parent.shape[-1])
    # Validate the replicated input before any collective so all ranks raise together.
    if parent.dim() != 1 or n_struct < 1 or int(parent.min()) < 0 or int(parent.max()) >= int(lay_res.N):
        _refuse(
            f"parent_residue_idx must be a non-empty 1D tensor with values in [0, {lay_res.N}), got shape "
            f"{tuple(parent.shape)} (min={int(parent.min()) if n_struct else None} "
            f"max={int(parent.max()) if n_struct else None})"
        )
    lay_st = _require_sharded(_td.struct_layout(n_struct), "expand_to_structural_tokens_rows")
    structural_feature_dict = _structural_feature_dict_pre(input_feature_dict)
    s_inputs_struct, s_struct = expand_single(expander, input_feature_dict, s_inputs, s)
    rows_needed = struct_rows_needed(parent, lay_st)
    zres_rows, zres_index = fetch_rows_ring(z_res, rows_needed, lay_res)
    K = int(zres_index.numel())
    attn_bias_rows = z_res.new_empty((int(lay_st.R), n_struct))
    pair_dtype = _tp._struct_pair_dtype()
    _tp.STATS["struct_pair_dtype"] = pair_dtype
    z_res_shard.park()  # The residue shard may be offloaded to host, since its needed rows are already fetched.
    del z_res
    z_rows = expand_rows(
        expander,
        input_feature_dict,
        s_inputs,
        s,
        zres_rows,
        zres_index,
        lay_st,
        rows=_expand_block_rows(expander, lay_st),
        attn_bias_out=attn_bias_rows,
        out_dtype=(torch.bfloat16 if pair_dtype == "bf16" else None),
    )
    del zres_rows, zres_index, rows_needed
    structural_feature_dict = _structural_feature_dict_post(
        input_feature_dict, structural_feature_dict, parent, {_td.EXTRA_BIAS_KEY: attn_bias_rows}
    )
    structural_feature_dict[_td.EXTRA_BIAS_ROWS_KEY] = True
    structural_feature_dict = model.relative_position_encoding.generate_relp(structural_feature_dict, lazy=lazy_relp)
    if pair_dtype == "bf16" and z_rows.dtype != torch.bfloat16:
        _refuse(f"structural shard must be bfloat16 when struct_pair_bf16 is enabled, got {z_rows.dtype}")
    if getattr(model, "enable_structural_token_refiner", False):
        if pair_dtype == "bf16":
            with torch.autocast(device_type=z_rows.device.type, dtype=torch.bfloat16):
                s_struct, z_rows = refine_rows(
                    model.structural_token_refiner,
                    z_rows,
                    lay_st,
                    s=s_struct,
                    extra_attn_bias=attn_bias_rows,
                    triangle_attention=model.configs.triangle_attention,
                    chunk_size=chunk_size,
                )
            s_struct = s_struct.to(dtype=torch.float32)
            _tp.STATS["struct_bf16_calls"] += 1
        else:
            s_struct, z_rows = refine_rows(
                model.structural_token_refiner,
                z_rows,
                lay_st,
                s=s_struct,
                extra_attn_bias=attn_bias_rows,
                triangle_attention=model.configs.triangle_attention,
                chunk_size=chunk_size,
            )
        if not finite_rows(z_rows, _expand_block_rows(expander, lay_st)) or not finite_rows(
            s_struct, _expand_block_rows(expander, lay_st)
        ):
            _refuse(
                f"non-finite values in the refined structural shard (struct_pair_dtype={pair_dtype}, rows "
                f"{lay_st.r0}:{lay_st.r1})"
            )
    model.drop_residue_only_features_for_structural_branch(structural_feature_dict)
    if z_rows.is_cuda:
        torch.cuda.synchronize(dev)
    _tp.STATS["struct_rows"] = int(lay_st.R)
    _tp.STATS["struct_stage"] = "rowshard"
    _tp.STATS["struct_stage_s"] = round(time.perf_counter() - t0, 3)
    peak1 = _dev_peak_bytes(dev)
    P, r = int(lay_st.P), int(lay_st.rank)
    print(
        f"[{_tp.TAG}] STRUCT rank={r}/{P} struct_stage=rowshard N={lay_res.N} N_st={n_struct} "
        f"res_rows={lay_res.r0}:{lay_res.r1} struct_rows={lay_st.r0}:{lay_st.r1} R_st={lay_st.R} zres_ring_rows={K} "
        f"expand_rows={_expand_block_rows(expander, lay_st)} "
        f"refiner={'rows' if getattr(model, 'enable_structural_token_refiner', False) else 'off'} "
        f"struct_pair_dtype={pair_dtype} zstruct_shard_bytes={z_rows.numel() * z_rows.element_size()} "
        f"dev_peak_before={peak0} dev_peak_after={peak1} s={_tp.STATS['struct_stage_s']}",
        file=sys.stderr,
        flush=True,
    )
    return structural_feature_dict, s_inputs_struct, s_struct, _tp.RowShard(z_rows, lay_st)


def fields() -> list:
    """Return this stage's (name, value) statistics pairs."""
    from . import tp as _tp

    st = _tp.STATS
    return [
        ("struct_stage", st.get("struct_stage")),
        ("struct_pair_dtype", st.get("struct_pair_dtype")),
        ("struct_bf16_calls", st.get("struct_bf16_calls")),
        ("struct_R", st.get("struct_rows")),
        ("zres_ring_rows", st.get("zres_ring_rows")),
        ("struct_presharded_calls", st.get("struct_presharded_calls", 0)),
        ("struct_replicated_by_design", REPLICATED_BY_DESIGN),
    ]
