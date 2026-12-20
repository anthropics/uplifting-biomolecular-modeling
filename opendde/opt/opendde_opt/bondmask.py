"""Drop the unused [N_atom, N_atom] `bond_mask` feature so it is never copied to the GPU.

A user's script gets a stand-in that builds the mask on first use.
"""

import sys

from opt_core import autoload

TARGET = "opendde.data.core.featurizer"
CLASS, METHOD, KEY = "Featurizer", "get_mask_features", "bond_mask"
TAG = "opendde-opt"
STATS = {"installed": False, "armed": False, "dropped": 0, "bytes_dropped": 0, "missing": 0}


class ActivationError(RuntimeError):
    """Raised when Featurizer.get_mask_features cannot be wrapped."""


def make_wrapper(orig):
    """Wrap `get_mask_features` to remove `bond_mask` from its result."""

    def get_mask_features(self):
        out = orig(self)
        t = out.pop(KEY, None)
        if t is None:
            STATS["missing"] += 1
        else:
            STATS["dropped"] += 1
            STATS["bytes_dropped"] += int(t.numel()) * int(t.element_size())
            # Only outside the kit's own command, where a user's script may read it.
            if "opendde_opt.ownprogram" in sys.modules and "opendde_opt.cli" not in sys.modules:
                from .lazymask import BondMask

                bonds = sys.modules[TARGET].get_ligand_polymer_bond_mask(self.cropped_atom_array)
                out[KEY] = BondMask(len(t), t.new_tensor([[int(i), int(j)] for i, j, _ in bonds]).view(-1, 2))
        return out

    get_mask_features._drop_bond_mask = True
    get_mask_features._orig = orig
    return get_mask_features


def _sync() -> None:
    p = STATS.get("patch")
    if p is not None:
        STATS["installed"], STATS["armed"] = p.state == "installed", p.state == "armed"


def install() -> None:
    _sync()
    if STATS["installed"] or STATS["armed"]:
        return
    try:
        STATS["patch"] = autoload.patch_attr_at_import(
            TARGET, f"{CLASS}.{METHOD}", make_wrapper, tag=TAG, name="drop_bond_mask"
        )
    except autoload.PatchError as e:
        raise ActivationError(str(e)) from None
    _sync()


def fallbacks(planned) -> list:
    if "drop_bond_mask" not in planned:
        return []
    out = []
    _sync()
    if TARGET in sys.modules and not STATS["installed"]:
        out.append(
            "drop_bond_mask: the featurizer was imported but not wrapped (the optimization was "
            "installed after the import)"
        )
    if STATS["missing"]:
        out.append(
            f"drop_bond_mask: {STATS['missing']} featurizer calls returned no bond_mask (the "
            "original code may have changed)"
        )
    return out
