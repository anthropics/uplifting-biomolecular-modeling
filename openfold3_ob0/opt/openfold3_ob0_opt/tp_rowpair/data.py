"""Lazy template pair features for OpenFold3's data pipeline.

Replaces the template featurizer `featurize_template_structures_of3`
(`core/data/pipelines/featurization/template.py`) so that `template_distogram` and
`template_unit_vector` become `[T, 1, 1, F]` placeholders. Each rank builds its rows of them, using
per-token precursors for real templates. No `[T, N, N, F]` tensor is formed.

The token-level template features are computed by OpenFold3's code, repeated here unchanged.
"""

from __future__ import annotations

import os
import sys

import torch

from opt_core.mem.patchset import PatchSet

from . import LEVER, core as C

LAZY_FLAG = "_lazy_template_pair"
REAL_FLAG = "_lazy_template_real"
PB_COORDS_KEY = "template_pseudo_beta_coords_f64bits"  # [T, N, 3] float64 coordinates stored as int64 bits.
# [T, N, 3, 3] fp32 backbone coordinates, NaN set to 0.0 as in create_template_unit_vector's own first statement.
FRAMES_KEY = "template_frame_atom_coords"
ASYM_KEY = "template_asym_id"  # [N] int32 chain ids, as in featurization/template.py:99-105.
# [2, n_bins] squared float64 bin edges (as in primitives/featurization/template.py:240-243) stored as int64 bits.
EDGES_KEY = "template_dgram_edges_f64bits"
REAL_KEYS = (PB_COORDS_KEY, FRAMES_KEY, ASYM_KEY, EDGES_KEY)
DGRAM_INF = 1e8  # Matches create_template_distogram's inf_value default.
PATCHES = PatchSet(LEVER)


class DataRefused(RuntimeError):
    pass


def log_data(msg: str) -> None:
    rank = (os.environ.get("OF3TP_RANK") or "0").strip()
    sys.stderr.write(f"[rowpair data rank{rank}] {msg}\n")
    sys.stderr.flush()


def real_template_precursors(atom_array, pre, n_tokens, min_bin, max_bin, n_bins, real: bool) -> dict:
    """Return per-token precursors for the template pair features.

    The per-token chain ids and the bin edges are featurization/template.py:99-105 and
    primitives/featurization/template.py:240-243 verbatim.
    """
    import numpy as np
    from openfold3.core.data.primitives.featurization.padding import pad_token_dim
    from openfold3.core.data.primitives.featurization.structure import extract_starts_entities

    if pre.pseudo_beta_atom_coords.dtype != np.float64:
        raise DataRefused(
            "template pseudo-beta coordinates must be float64 (as in OpenFold3 0.5.0), got "
            f"{pre.pseudo_beta_atom_coords.dtype}"
        )
    pb = np.ascontiguousarray(pre.pseudo_beta_atom_coords)
    if tuple(pb.shape[1:]) != (int(n_tokens), 3) or tuple(pre.frame_atom_coords.shape[1:]) != (int(n_tokens), 3, 3):
        raise DataRefused(
            f"template precursor shapes {pb.shape} / {pre.frame_atom_coords.shape} do not match n_tokens={n_tokens}. "
            "The lazy template code path supports OpenFold3 0.5.0."
        )
    token_starts_with_stop, _ = extract_starts_entities(atom_array)  # Asym ids, as in featurization/template.py:99-105.
    token_starts = token_starts_with_stop[:-1]
    chain_ids_token = atom_array.chain_id[token_starts]
    _, renum_ids = np.unique(chain_ids_token, return_inverse=True)
    asym_id = pad_token_dim(
        {"asym_id": torch.tensor(np.asarray(renum_ids).reshape(-1) + 1, dtype=torch.int32)}, n_tokens
    )["asym_id"]
    # Squared bin edges, as in primitives/featurization/template.py:240-243.
    lower = np.linspace(min_bin, max_bin, n_bins) ** 2
    upper = np.concatenate([lower[1:], np.array([DGRAM_INF], dtype=lower.dtype)], axis=-1)
    return {
        PB_COORDS_KEY: torch.from_numpy(pb.copy()).view(torch.int64),
        # Follows create_template_unit_vector's first statement.
        FRAMES_KEY: torch.nan_to_num(torch.tensor(pre.frame_atom_coords, dtype=torch.float32), nan=0.0),
        ASYM_KEY: asym_id,
        EDGES_KEY: torch.from_numpy(np.ascontiguousarray(np.stack([lower, upper]), dtype=np.float64)).view(torch.int64),
        REAL_FLAG: torch.ones(1) if real else torch.zeros(1),
    }


def real_slot_words(features) -> str:
    pbm = features["template_pseudo_beta_mask"]
    T, N = int(pbm.shape[0]), int(pbm.shape[1])
    real = [
        t
        for t in range(T)
        if bool((pbm[t] != 0).any()) or bool((features["template_backbone_frame_mask"][t] != 0).any())
    ]
    per = "; ".join(f"t{t}: tokens {int((pbm[t] != 0).sum())}/{N}" for t in real)
    return f"slots {len(real)}/{T} real ({per})"


def featurize_template_structures_lazy(
    atom_array, template_slice_collection, n_templates, n_tokens, min_bin, max_bin, n_bins
):
    """Return featurize_template_structures_of3's features in lazy form.

    The pair features are placeholders, and the token-level features (`template_pseudo_beta_mask`,
    `template_backbone_frame_mask`, `template_restype`) are computed by OpenFold3's code,
    repeated here.
    """
    import numpy as np
    from openfold3.core.data.primitives.featurization.template import (
        create_template_feature_precursor_of3,
        create_template_restype,
    )

    pre = create_template_feature_precursor_of3(template_slice_collection, n_templates, n_tokens)
    features = {}
    features["template_pseudo_beta_mask"] = torch.tensor(
        ~np.isnan(pre.pseudo_beta_atom_coords).any(axis=-1), dtype=torch.float
    )
    features["template_backbone_frame_mask"] = torch.tensor(
        ~np.isnan(pre.frame_atom_coords).any(axis=(-2, -1)), dtype=torch.float
    )
    features["template_restype"] = create_template_restype(pre.res_names, features["template_pseudo_beta_mask"])
    T = int(features["template_pseudo_beta_mask"].shape[0])
    real = bool((features["template_pseudo_beta_mask"] != 0).any()) or bool(
        (features["template_backbone_frame_mask"] != 0).any()
    )
    # Every item carries these keys so all ranks share one batch schema.
    features.update(real_template_precursors(atom_array, pre, n_tokens, min_bin, max_bin, n_bins, real=real))
    if real:
        log_data(
            f"REAL templates: {real_slot_words(features)}. Pair features are computed per rank "
            f"from {', '.join(REAL_KEYS)}"
        )
    features["template_distogram"] = torch.zeros((T, 1, 1, int(n_bins)), dtype=torch.float32)
    features["template_unit_vector"] = torch.zeros((T, 1, 1, 3), dtype=torch.float32)
    features[LAZY_FLAG] = torch.ones(1)
    return features


DATASET_MODULES = (
    "openfold3.core.data.framework.single_datasets.inference",
    "openfold3.core.data.framework.single_datasets.base_of3",
)


def install(loaded_only: bool = False) -> bool:
    """Install the lazy template featurizer, or return False if it is already installed.

    Call this in every DataLoader worker, since forkserver workers do not inherit the patch. With
    `loaded_only`, skip dataset modules that are not yet imported.
    """
    import sys

    patches = PATCHES
    from openfold3.core.data.pipelines.featurization import template as _T

    stock = _T.featurize_template_structures_of3
    if stock is featurize_template_structures_lazy:
        return False
    patches.replace(_T, "featurize_template_structures_of3", featurize_template_structures_lazy)
    rebound = []
    for modname in DATASET_MODULES:
        if loaded_only:
            mod = sys.modules.get(modname)
            if mod is None:
                continue
        else:
            try:
                mod = __import__(modname, fromlist=["_"])
            except ImportError:  # Skip dataset modules with missing dependencies.
                continue
        if getattr(mod, "featurize_template_structures_of3", None) is stock:
            patches.replace(mod, "featurize_template_structures_of3", featurize_template_structures_lazy)
            rebound.append(modname.rsplit(".", 1)[-1])
    C.comm().log(
        f"[data] lazy template pair features installed in rank {os.environ.get('OF3TP_RANK', '-')} pid {os.getpid()} "
        f"(placeholders + {LAZY_FLAG}, per-token precursors + {REAL_FLAG}; dataset modules patched: "
        f"{', '.join(rebound) or ('none loaded yet' if loaded_only else 'none')})"
    )
    return True


def uninstall() -> list:
    return PATCHES.restore()


RANK_STUB_FLAG = "_rank0_bcast_stub"

REGISTRY_NAME = "InferenceDataset"
_REGISTRY_ORIG = []


def rank_stub_record(dataset, index: int) -> dict:
    """Return a stub item so that ranks other than 0 skip featurization.

    It has upstream `InferenceDataset.__getitem__`'s own fields plus `RANK_STUB_FLAG`. The fields
    follow single_datasets/inference.py, the featurised branch minus `create_all_features`.
    """
    dp = dataset.datapoint_cache.iloc[index]
    return {
        "query_id": dp["query_id"],
        "seed": torch.tensor([dp["seed"]]),
        "repeated_sample": torch.tensor([bool(dp["repeated_sample"])], dtype=torch.bool),
        "valid_sample": torch.tensor([True], dtype=torch.bool),
        RANK_STUB_FLAG: torch.tensor([1]),
    }


_STUB_CLASS = None


def rank_stub_class():
    global _STUB_CLASS
    if _STUB_CLASS is None:
        from openfold3.core.data.framework.single_datasets.inference import InferenceDataset

        class RankStubInferenceDataset(InferenceDataset):
            __getitem__ = rank_stub_record

        RankStubInferenceDataset.__module__ = __name__
        RankStubInferenceDataset.__qualname__ = "RankStubInferenceDataset"
        _STUB_CLASS = RankStubInferenceDataset
    return _STUB_CLASS


def __getattr__(name):  # Lets pickle find RankStubInferenceDataset in workers that never built it.
    if name == "RankStubInferenceDataset":
        return rank_stub_class()
    raise AttributeError(name)


def install_rank_stub() -> bool:
    """Register the rank stub dataset under upstream's `InferenceDataset` registry name.

    When only rank 0 featurizes (`rank0_bcast`), call this in each nonzero rank's main process
    before datasets are built.
    """
    from openfold3.core.data.framework.single_datasets.abstract_single import DATASET_REGISTRY
    import openfold3.core.data.framework.single_datasets.inference  # noqa: F401

    cls = rank_stub_class()
    if DATASET_REGISTRY.get(REGISTRY_NAME) is cls:
        return False
    _REGISTRY_ORIG.append((DATASET_REGISTRY, DATASET_REGISTRY[REGISTRY_NAME]))
    DATASET_REGISTRY[REGISTRY_NAME] = cls
    log_data("rank0_bcast: this rank does not featurize and receives rank 0's featurized batch instead")
    return True


def uninstall_rank_stub() -> bool:
    done = False
    while _REGISTRY_ORIG:
        reg, orig = _REGISTRY_ORIG.pop()
        reg[REGISTRY_NAME] = orig
        done = True
    return done
