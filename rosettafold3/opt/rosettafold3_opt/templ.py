"""Log template selections, and build template distogram features in row shards.

In multi-process `--n_gpu` runs, upstream's `featurize_noised_ground_truth_as_template_distogram` is
replaced by a version that returns per-token precursors instead of [N, N] tensors. The replacement
keeps upstream's statements up to the [N, N] allocations, with the three random draws in the
same order.
"""

from __future__ import annotations

import sys
from typing import Optional

from . import report as _report

MODULE = "rf3.utils.inference"
FUNCTION = "apply_template_selection"
ANNOTATION = "is_input_file_templated"
STATE: dict = {"installed": False, "declared": 0, "items": []}
FEATURIZER_MODULE = "rf3.data.ground_truth_template"
FEATURIZER = "featurize_noised_ground_truth_as_template_distogram"
DENSE = ("distogram_condition", "has_distogram_condition")
PRECURSORS = (
    "distogram_condition_centers",
    "distogram_condition_fill",
    "distogram_condition_molecule",
    "distogram_condition_edges",
)
_BITS_OF = {"torch.float32": "int32", "torch.float64": "int64"}
_FLOAT_OF = {"torch.int32": "float32", "torch.int64": "float64"}


def _as_list(sel) -> list:
    if sel is None:
        return []
    if isinstance(sel, str):
        return [sel] if sel.strip() else []
    return [s for s in list(sel) if s]


def census(atom_array, template_selection) -> Optional[dict]:
    """Count atoms chosen by a template selection, or return None if none was declared."""
    sel = _as_list(template_selection)
    if not sel:
        return None
    try:
        ann = atom_array.get_annotation(ANNOTATION)
        n, total = int(ann.astype(bool).sum()), int(len(ann))
    except Exception:  # noqa: BLE001
        n, total = 0, int(len(atom_array)) if hasattr(atom_array, "__len__") else 0
    return {"syntaxes": len(sel), "selection": list(sel), "atoms_selected": n, "atoms": total}


def line(c: dict) -> str:
    return f"{_report.PREFIX} TEMPLATE selection={c['syntaxes']} atoms_selected={c['atoms_selected']}/{c['atoms']}"


def gate(orig):
    """Wrap `apply_template_selection` to log selection counts, returning its result unchanged."""

    def apply_template_selection(atom_array, template_selection):
        out = orig(atom_array, template_selection)
        c = census(out, template_selection)
        if c is None:
            return out
        STATE["declared"] += 1
        STATE["items"].append({k: c[k] for k in ("syntaxes", "atoms_selected", "atoms")})
        del STATE["items"][:-32]
        _report.print_status(line(c), problem=not c["atoms_selected"])
        return out

    apply_template_selection.__wrapped__ = orig
    apply_template_selection._rosettafold3_opt_gate = True
    return apply_template_selection


def wrap(module) -> bool:
    fn = getattr(module, FUNCTION, None)
    if fn is None or getattr(fn, "_rosettafold3_opt_gate", False):
        return False
    setattr(module, FUNCTION, gate(fn))
    STATE["installed"] = True
    return True


def state() -> dict:
    return {"installed": STATE["installed"], "declared": STATE["declared"], "items": list(STATE["items"])}


def distogram_condition_precursors(
    stock,
    atom_array,
    *,
    noise_scale,
    distogram_bins,
    allowed_chain_types,
    is_unconditional: bool = True,
    p_condition_per_token: float = 0.0,
    p_provide_inter_molecule_distances: float = 0.0,
    existing_annotation_to_check: str = "is_input_file_templated",
) -> dict:
    """Return per-token precursors of the template distogram features.

    This matches upstream's `featurize_noised_ground_truth_as_template_distogram` (`stock`, rebound
    to this under `--n_gpu > 1`) statement for statement up to its `[N, N]` allocations. Random
    draws stay in upstream's order.
    """
    M = sys.modules[stock.__module__]
    np, torch = M.np, M.torch
    _a_token_starts = M.get_token_starts(atom_array)
    _n_token = len(_a_token_starts)
    noise_scale_t = M.cast(M.Tensor, noise_scale)
    noise = torch.normal(mean=0.0, std=1.0, size=(_n_token, 3)) * noise_scale_t.unsqueeze(-1)
    center_token_mask = M.get_af3_token_center_masks(atom_array)
    noisy_center_coords = torch.from_numpy(atom_array.coord[center_token_mask]) + noise
    tokens_with_supported_chain_types_mask = np.isin(
        atom_array.chain_type[center_token_mask], allowed_chain_types or []
    )
    resolved_tokens_mask = atom_array.occupancy[center_token_mask] > 0
    token_to_fill_mask = (
        tokens_with_supported_chain_types_mask & resolved_tokens_mask & torch.isfinite(noise).all(dim=-1).numpy()
    )
    if existing_annotation_to_check and existing_annotation_to_check in atom_array.get_annotation_categories():
        forced_template_mask = np.asarray(
            atom_array.get_annotation(existing_annotation_to_check)[center_token_mask], dtype=bool
        )
    else:
        forced_template_mask = np.full(_n_token, False, dtype=bool)
    if is_unconditional:
        token_to_fill_mask = np.full_like(token_to_fill_mask, False)
    else:
        _should_apply_condition = np.random.rand(_n_token) < p_condition_per_token
        token_to_fill_mask = (token_to_fill_mask & _should_apply_condition) | forced_template_mask
    mask_inter_molecule = np.random.rand() > p_provide_inter_molecule_distances
    if mask_inter_molecule:
        molecule = np.asarray(atom_array.molecule_id[center_token_mask]).astype(np.int64)
    else:
        molecule = np.zeros(_n_token, dtype=np.int64)
    expanded_noise_scale = (
        noise_scale.expand(_n_token)
        if isinstance(noise_scale, M.Tensor)
        else torch.full_like(noise, fill_value=noise_scale)
    )
    expanded_noise_scale[~token_to_fill_mask] = 0.0
    out = {
        "distogram_condition_noise_scale": expanded_noise_scale,
        "distogram_condition_centers": float_bits(noisy_center_coords),
        "distogram_condition_fill": torch.as_tensor(token_to_fill_mask, dtype=torch.bool),
        "distogram_condition_molecule": torch.as_tensor(molecule),
        "distogram_condition_edges": float_bits(distogram_bins),
    }
    # Centers are skipped because unresolved tokens have NaN coordinates.
    M.assert_no_nans(
        {k: v for k, v in out.items() if k != "distogram_condition_centers"}, msg="Conditioning features contain NaNs!"
    )
    return out


def float_bits(t):
    """Reinterpret floats as integers so upstream doesn't cast them to its AMP dtype."""
    torch = sys.modules["torch"]
    return t.contiguous().view(getattr(torch, _BITS_OF[str(t.dtype)]))


def bits_float(t):
    """Invert `float_bits`, returning float tensors unchanged."""
    torch = sys.modules["torch"]
    return t.contiguous().view(getattr(torch, _FLOAT_OF[str(t.dtype)])) if str(t.dtype) in _FLOAT_OF else t


def precursors_of(f: dict) -> Optional[dict]:
    """Return the decoded precursors from a feature dict, or None if any is missing."""
    vals = [f.get(k) for k in PRECURSORS]
    if any(v is None for v in vals):
        return None
    centers, fill, molecule, edges = vals
    return {"centers": bits_float(centers), "fill": fill, "molecule": molecule, "edges": bits_float(edges)}


def distogram_condition_rows(centers, fill, molecule, edges, g0: int, g1: int):
    """Build global pair rows [g0, g1) of `distogram_condition` and `has_distogram_condition`.

    The rows are computed by the steps of upstream's dense code, run on the row slab. Inputs and
    outputs are CPU tensors. Keep `donot_use_mm_for_euclid_dist` so distances match the dense call
    bit for bit.
    """
    torch = sys.modules["torch"]
    g0, g1 = int(g0), int(g1)
    n = int(centers.shape[0])
    dist = torch.full((g1 - g0, n), float("nan"))
    rows_fill = fill[g0:g1]
    ri = rows_fill.nonzero()[:, 0]
    ci = fill.nonzero()[:, 0]
    if len(ri) and len(ci):
        dist[ri[:, None], ci[None, :]] = torch.cdist(
            centers[g0:g1][rows_fill], centers[fill], compute_mode="donot_use_mm_for_euclid_dist"
        )
    has = rows_fill[:, None] & fill[None, :]
    inter = molecule[g0:g1][:, None] != molecule[None, :]
    has[inter] = False
    dist[inter] = float("nan")
    binned = torch.bucketize(dist, boundaries=edges)
    return torch.nn.functional.one_hot(binned, num_classes=int(edges.shape[0]) + 1).to(torch.float32), has
