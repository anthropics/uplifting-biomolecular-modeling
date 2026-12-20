# Parts are from OpenDDE's template_utils.py and template_featurizer.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): builds only one GPU's rows of the
# template pair features.
"""Build each rank's rows of the template pair features when `big` mode runs on several GPUs.

Upstream builds dense [T, N, N, *] template pair features on the host in every rank process,
following `opendde/data/template/template_featurizer.py` `Templates.as_opendde_dict`. In a rank
process, :func:`pair_rows_from` runs the featurizer's own statements RESTRICTED TO ROWS `r0:r1` of
this rank's layout. That covers the distogram and unit-vector statements of
`opendde/data/template/template_utils.py` (`dgram_from_positions`, `compute_template_unit_vector`)
with the row index restricted, and each element equals the dense feature's.
"""

from __future__ import annotations

import numpy as np

TEMPL_TARGET = "opendde.data.template.template_featurizer"  # Defines Templates.as_opendde_dict.
UTILS_TARGET = "opendde.data.utils"
ROWS_KEY = "_rowpair_input_rows"  # Feature-dict key for the row marker: (first row, row count, total rows).
PAIR_KEYS = ("template_distogram", "template_unit_vector", "template_pseudo_beta_mask", "template_backbone_frame_mask")
PAIR_CHANNELS = {
    "template_distogram": 39,
    "template_unit_vector": 3,
    "template_pseudo_beta_mask": 1,
    "template_backbone_frame_mask": 1,
}
STATS = {"rows_calls": 0, "rows_born": 0, "rows_bytes": 0, "full_bytes": 0, "dummy_refused": 0}


def full_pair_bytes(T: int, N: int) -> int:
    return int(T) * int(N) * int(N) * sum(PAIR_CHANNELS.values()) * 4


def rows_pair_bytes(T: int, R: int, N: int) -> int:
    return int(T) * int(R) * int(N) * sum(PAIR_CHANNELS.values()) * 4


# Helpers below follow upstream's code, with rows r0:r1 in place of all rows.
def dgram_rows(positions: np.ndarray, r0: int, r1: int, config) -> np.ndarray:
    """Compute the pseudo-beta distogram for one rank's rows.

    Rows `r0:r1` of `TemplateFeatures.dgram_from_positions(positions, config)` (template_utils.py):
    the same fp32 statements with the first pair index restricted.
    """
    from opendde.data.template.template_utils import TemplateFeatures

    key = (config.min_bin, config.max_bin, config.num_bins)
    if key not in TemplateFeatures._dgram_cache:
        TemplateFeatures.dgram_from_positions(positions[:1], config=config)
    lower_breaks, upper_breaks = TemplateFeatures._dgram_cache[key]
    pos = positions.astype(np.float32, copy=False)
    diff = pos[r0:r1, np.newaxis, :] - pos[np.newaxis, :, :]
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)[..., np.newaxis]
    return ((dist2 > lower_breaks) & (dist2 < upper_breaks)).astype(np.float32)


def unit_vector_rows(
    aatype: np.ndarray, atom_positions: np.ndarray, atom_mask: np.ndarray, r0: int, r1: int, epsilon: float = 1e-6
):
    """Compute template unit vectors and backbone masks for one rank's rows.

    Rows `r0:r1` of `TemplateFeatures.compute_template_unit_vector(aatype, atom_positions,
    atom_mask)` (template_utils.py), returned as `(unit_vector [r1 - r0, N, 3], mask_2d [r1 -
    r0, N])`.

    The per-residue backbone frames are upstream's O(N) code; the pair statements (`diff`, the frame
    projection, the normalisation, the 2-D mask) run with the first index restricted to the rows.
    """
    from opendde.data.constants import RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX

    backbone_indices = RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX[aatype, 0]
    c_idx, ca_idx, n_idx = backbone_indices[:, 0], backbone_indices[:, 1], backbone_indices[:, 2]
    num_res = aatype.shape[0]
    res_indices = np.arange(num_res)
    c_pos = atom_positions[res_indices, c_idx].astype(np.float32, copy=False)
    ca_pos = atom_positions[res_indices, ca_idx].astype(np.float32, copy=False)
    n_pos = atom_positions[res_indices, n_idx].astype(np.float32, copy=False)
    mask = (atom_mask[res_indices, c_idx] * atom_mask[res_indices, ca_idx] * atom_mask[res_indices, n_idx]).astype(
        np.float32
    )
    v1 = c_pos - ca_pos
    v2 = n_pos - ca_pos
    v1_norm = np.sqrt(np.einsum("ij,ij->i", v1, v1))[:, np.newaxis] + epsilon
    e1 = v1 / v1_norm
    e2 = v2 - np.einsum("ij,ij->i", v2, e1)[:, np.newaxis] * e1
    e2_norm = np.sqrt(np.einsum("ij,ij->i", e2, e2))[:, np.newaxis] + epsilon
    e2 = e2 / e2_norm
    e3 = np.cross(e1, e2)
    R = np.stack([e1, e2, e3], axis=-1)  # [num_res, 3, 3]
    diff = ca_pos[np.newaxis, :, :] - ca_pos[r0:r1, np.newaxis, :]
    unit_vector = np.einsum("ilk,ijl->ijk", R[r0:r1], diff)
    uv_norm = np.sqrt(np.einsum("ijk,ijk->ij", unit_vector, unit_vector))[..., np.newaxis]
    unit_vector = unit_vector / (uv_norm + epsilon)
    mask_2d = mask[r0:r1, None] * mask[None, :]
    return unit_vector, mask_2d


# Upstream's TEMPLATE_FEATURES, from which the pair features are computed.
PRECURSOR_KEYS = ("template_aatype", "template_atom_positions", "template_atom_mask")


def pair_rows_from(
    aatype: np.ndarray, atom_positions: np.ndarray, atom_mask: np.ndarray, r0: int, r1: int, config
) -> dict:
    """Compute the four template pair features for rows r0:r1 only.

    This follows the statements of `Templates.as_opendde_dict` with the row index restricted.
    """
    from opendde.data.template.template_utils import TemplateFeatures

    num_templates, num_res = int(aatype.shape[0]), int(aatype.shape[1])
    R = int(r1) - int(r0)
    all_pb_masks = np.empty((num_templates, R, num_res), dtype=np.float32)
    all_dgrams = np.empty((num_templates, R, num_res, 39), dtype=np.float32)
    all_unit_vectors = np.empty((num_templates, R, num_res, 3), dtype=np.float32)
    all_bb_masks = np.empty((num_templates, R, num_res), dtype=np.float32)
    for i in range(num_templates):
        aa = aatype[i]
        mask = atom_mask[i]
        pos = atom_positions[i] * mask[..., None]
        # Computed for all N residues, as in upstream's code.
        pb_pos, pb_mask = TemplateFeatures.pseudo_beta_fn(aa, pos, mask)
        pb_mask_2d = pb_mask[r0:r1, None] * pb_mask[None, :]
        dgram = dgram_rows(pb_pos, r0, r1, config)
        all_dgrams[i] = dgram * pb_mask_2d[..., None]
        all_pb_masks[i] = pb_mask_2d
        uv, bb_mask_2d = unit_vector_rows(aa, pos, mask, r0, r1)
        all_unit_vectors[i] = uv * bb_mask_2d[..., None]
        all_bb_masks[i] = bb_mask_2d
    return {
        "template_pseudo_beta_mask": all_pb_masks,
        "template_distogram": all_dgrams,
        "template_unit_vector": all_unit_vectors,
        "template_backbone_frame_mask": all_bb_masks,
    }


def pair_feature_rows(templates, r0: int, r1: int) -> dict:
    """Return row-restricted template features.

    Like `Templates.as_opendde_dict()` with the four pair features computed for rows `r0:r1` only.
    """
    features = templates.as_data_dict()
    features.update(
        pair_rows_from(
            templates.aatype, templates.atom_positions, templates.atom_mask, r0, r1, type(templates)._DGRAM_CONFIG
        )
    )
    return features


def rows_for_rank(fd) -> dict:
    """Add this rank's template pair rows to the feature dict received from rank 0."""
    from . import tp as _tp
    from opendde.data.template.template_featurizer import Templates
    from opendde.utils.torch_utils import dict_to_tensor

    missing = [k for k in PRECURSOR_KEYS if k not in fd]
    if missing:
        raise _tp._malformed(
            missing[0],
            f"the received features are missing {missing}, which this rank needs to build the template pair features "
            f"({', '.join(PAIR_KEYS)})",
        )
    aatype, pos, mask = (np.asarray(fd[k].cpu() if hasattr(fd[k], "cpu") else fd[k]) for k in PRECURSOR_KEYS)
    T, N = int(aatype.shape[0]), int(aatype.shape[1])
    lay = _tp.layout_of(N, _tp.rank_world(), _tp.rank())
    r0, R = int(lay.r0), int(lay.R)
    rows = pair_rows_from(aatype, pos, mask, r0, r0 + R, Templates._DGRAM_CONFIG)
    rows[ROWS_KEY] = np.array([r0, R, N], dtype=np.int64)
    fd.update(dict_to_tensor(rows))
    STATS["rows_calls"] += 1
    STATS["rows_born"] += len(PAIR_KEYS)
    STATS["rows_bytes"] = rows_pair_bytes(T, R, N)
    STATS["full_bytes"] = full_pair_bytes(T, N)
    return fd


def _make_as_opendde_dict_rows(orig):
    def as_opendde_dict(self):
        from . import tp as _tp

        if not _tp.in_rank_process():
            return orig(self)
        N = int(self.aatype.shape[1])
        lay = _tp.layout_of(N, _tp.rank_world(), _tp.rank())
        r0, R = int(lay.r0), int(lay.R)
        feats = pair_feature_rows(self, r0, r0 + R)
        feats[ROWS_KEY] = np.array([r0, R, N], dtype=np.int64)
        T = int(self.aatype.shape[0])
        STATS["rows_calls"] += 1
        STATS["rows_born"] += len(PAIR_KEYS)
        STATS["rows_bytes"] = rows_pair_bytes(T, R, N)
        STATS["full_bytes"] = full_pair_bytes(T, N)
        return feats

    return as_opendde_dict


def _make_dummy_feature_refusing(orig):
    """Wrap make_dummy_feature to reject dummy template features in multi-GPU runs."""

    def make_dummy_feature(features_dict, dummy_feats=("msa",)):
        from . import tp as _tp

        if _tp.in_rank_process() and "template" in list(dummy_feats):
            from opt_core.mem.rowpair import RowpairRefused

            STATS["dummy_refused"] += 1
            raise RowpairRefused(
                f"{_tp.LEVER}: ERROR: make_dummy_feature(dummy_feats={list(dummy_feats)}): dummy template features "
                "are not supported with --n_gpu > 1"
            )
        return orig(features_dict, dummy_feats=dummy_feats)

    return make_dummy_feature


def install_patches(autoload, tag: str, lever: str) -> list:
    return [
        autoload.patch_attr_at_import(
            TEMPL_TARGET, "Templates.as_opendde_dict", _make_as_opendde_dict_rows, tag=tag, name=lever + "_templ_rows"
        ),
        autoload.patch_attr_at_import(
            UTILS_TARGET, "make_dummy_feature", _make_dummy_feature_refusing, tag=tag, name=lever + "_templ_dummy"
        ),
    ]


def born_rows(fd):
    """Return (r0, R, N) from the row marker, or None if absent."""
    m = fd.get(ROWS_KEY) if isinstance(fd, dict) else None
    if m is None:
        return None
    vals = np.asarray(m.cpu() if hasattr(m, "cpu") else m).reshape(-1).astype(np.int64).tolist()
    if len(vals) != 3:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(f"rowpair_tp: ERROR: malformed {ROWS_KEY} marker {vals} (expected [r0, R, N])")
    return tuple(vals)
