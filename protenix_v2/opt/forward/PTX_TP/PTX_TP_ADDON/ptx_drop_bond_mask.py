"""Skip building Protenix's [N_atom, N_atom] int64 `bond_mask` feature at inference.

Only the training bond loss reads it, so inference outputs are unchanged.

Call apply() before the DataLoader starts iterating.
"""

from __future__ import annotations

import os
import sys

__version__ = "1.0"
_STATE = {"applied": False, "calls": 0, "atoms_last": None, "orig": None}


def _log(msg: str) -> None:
    print(f"[ptx_drop_bond_mask] {msg}", file=sys.stderr, flush=True)


def apply(verbose: bool = True) -> bool:
    import numpy as np
    import protenix.data.core.featurizer as FZ

    cls = FZ.Featurizer
    if _STATE["applied"]:
        return True
    orig = cls.get_mask_features
    glpbm = FZ.get_ligand_polymer_bond_mask

    def get_mask_features(self):
        n = len(self.cropped_atom_array)
        np_zeros = np.zeros

        def zeros(shape, *a, **k):  # Redirect only the exact (N_atom, N_atom) allocation to a 1x1 dummy.
            if isinstance(shape, tuple) and shape == (n, n) and not a and not k:
                return np_zeros((1, 1))
            return np_zeros(shape, *a, **k)

        # Return no bonds, so none are scattered into the 1x1 array.
        FZ.get_ligand_polymer_bond_mask = lambda atom_array: np_zeros((0, 3), dtype=np.int64)
        FZ.np.zeros = zeros
        try:
            feats = orig(self)
        finally:
            FZ.np.zeros = np_zeros
            FZ.get_ligand_polymer_bond_mask = glpbm
        feats.pop("bond_mask", None)
        _STATE["calls"] += 1
        _STATE["atoms_last"] = n
        return feats

    get_mask_features._ptx_drop_bond_mask = True
    cls.get_mask_features = get_mask_features
    _STATE.update(applied=True, orig=orig)
    if verbose:
        _log(
            "APPLIED: Featurizer.get_mask_features no longer builds the [N_atom,N_atom] int64 'bond_mask' "
            "(training-loss-only feature)"
        )
    return True


def remove() -> bool:
    import protenix.data.core.featurizer as FZ

    if not _STATE["applied"]:
        return False
    FZ.Featurizer.get_mask_features = _STATE["orig"]
    _STATE.update(applied=False, orig=None)
    _log("removed (original get_mask_features restored)")
    return True


def enabled_from_env() -> bool:
    return os.environ.get("PTX_DROP_BOND_MASK", os.environ.get("PTX_TP_DROP_BOND_MASK", "0")) == "1"


def apply_from_env(verbose: bool = True) -> bool:
    if enabled_from_env():
        return apply(verbose=verbose)
    if verbose:
        _log("not applied (set PTX_DROP_BOND_MASK=1)")
    return False


def report() -> dict:
    return {
        "applied": _STATE["applied"],
        "calls": _STATE["calls"],
        "atoms_last": _STATE["atoms_last"],
        "version": __version__,
    }


if __name__ == "__main__":
    print(report())
