# Parts are from xfold's alphafold3.py and geometry.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): keeps constant scalars on the device,
# and supports the OpenFold3 weights.
"""Keep constant scalars on the device to avoid host-to-device copies in the trunk.

Two upstream functions, restated statement for statement but for where the scalar comes from, are
patched here: `xfold/geometry.py` `Vec3Array.norm` and `xfold/alphafold3.py`
`Evoformer._embed_bonds`. Outputs are bitwise identical to upstream's. Tensors are not cached during
CUDA graph capture, since their memory would belong to the graph's pool.
"""

from __future__ import annotations

import types

COUNTS = {"norm_calls": 0, "eps_tensors": 0, "bond_calls": 0}
_EPS2 = {}


def take() -> dict:
    """Return and reset the counters."""
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    return out


def eps2_tensor(epsilon, dtype, device):
    """Return epsilon**2 as a tensor, cached per (epsilon, dtype, device) except during CUDA graph capture."""
    import torch

    key = (epsilon, dtype, device)
    t = _EPS2.get(key)
    if t is None:
        t = torch.tensor(epsilon**2, dtype=dtype, device=device)
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return t
        _EPS2[key] = t
        COUNTS["eps_tensors"] += 1
    return t


def norm(self, epsilon: float = 1e-6):
    """Compute Norm of Vec3Array, clipped to epsilon."""
    import torch

    COUNTS["norm_calls"] += 1
    # To avoid NaN on the backward pass, we must use maximum before the sqrt
    norm2 = self.dot(self)
    if epsilon:
        norm2 = torch.maximum(norm2, eps2_tensor(epsilon, norm2.dtype, norm2.device))
    return torch.sqrt(norm2)


def _embed_bonds(self, batch, pair_activations):
    """Embeds bond features and merges into pair activations."""
    import torch
    from xfold import of3

    COUNTS["bond_calls"] += 1
    # Construct contact matrix.
    num_tokens = batch.token_features.token_index.shape[0]
    contact_matrix = torch.zeros(
        (num_tokens, num_tokens), dtype=pair_activations.dtype, device=pair_activations.device)

    tokens_to_polymer_ligand_bonds = (
        batch.polymer_ligand_bond_info.tokens_to_polymer_ligand_bonds
    )
    gather_idxs_polymer_ligand = tokens_to_polymer_ligand_bonds.gather_idxs
    gather_mask_polymer_ligand = (
        tokens_to_polymer_ligand_bonds.gather_mask.prod(dim=1).to(
            dtype=gather_idxs_polymer_ligand.dtype)[:, None]
    )
    # If valid mask then it will be all 1's, so idxs should be unchanged.
    gather_idxs_polymer_ligand = (
        gather_idxs_polymer_ligand * gather_mask_polymer_ligand
    )

    tokens_to_ligand_ligand_bonds = (
        batch.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds
    )
    gather_idxs_ligand_ligand = tokens_to_ligand_ligand_bonds.gather_idxs
    gather_mask_ligand_ligand = tokens_to_ligand_ligand_bonds.gather_mask.prod(
        dim=1
    ).to(dtype=gather_idxs_ligand_ligand.dtype)[:, None]
    gather_idxs_ligand_ligand = (
        gather_idxs_ligand_ligand * gather_mask_ligand_ligand
    )

    gather_idxs = torch.concatenate(
        [gather_idxs_polymer_ligand, gather_idxs_ligand_ligand]
    )
    one = contact_matrix.new_ones(())
    zero = contact_matrix.new_zeros(())
    contact_matrix[
        gather_idxs[:, 0], gather_idxs[:, 1]
    ] = one
    if of3.OF3:
        # OF3 weights were trained with a symmetric bond matrix
        contact_matrix[gather_idxs[:, 1], gather_idxs[:, 0]] = one

    # Because all the padded index's are 0's.
    contact_matrix[0, 0] = zero

    bonds_act = self.bond_embedding(contact_matrix[:, :, None])

    return pair_activations + bonds_act


def install(model) -> dict:
    """Replace xfold's Vec3Array.norm and _embed_bonds with the restatements above. Idempotent."""
    import importlib

    evo = model.evoformer
    if getattr(evo, "_dev_scalars", False):
        return {"installed": True, "already": True}
    for name in ("_embed_bonds", "bond_embedding"):
        if not hasattr(evo, name):
            raise RuntimeError(
                f"dev_scalars: {type(evo).__name__} has no {name!r}. xfold's code may have been modified."
            )
    geometry = importlib.import_module("xfold.geometry")
    V = getattr(geometry, "Vec3Array", None)
    if V is None or not callable(getattr(V, "norm", None)) or not callable(getattr(V, "dot", None)):
        raise RuntimeError(
            "dev_scalars: xfold.geometry.Vec3Array has no norm/dot. xfold's code may have been modified."
        )
    if not getattr(V, "_dev_scalars", False):
        V._stock_norm = V.norm
        V.norm = norm
        V._dev_scalars = True
    evo._embed_bonds = types.MethodType(_embed_bonds, evo)
    evo._dev_scalars = True
    return {"installed": True, "already": False}
