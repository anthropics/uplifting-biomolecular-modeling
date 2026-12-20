# Parts are from OpenDDE's structural_tokens.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the role-pair projections make fewer
# host syncs.
"""Faster role-pair projections for OpenDDE's structural-token expander.

Replaces StructuralTokenExpander._pair_project_by_role_full{,_chunk,_tile} in
opendde/model/modules/structural_tokens.py with versions that copy role-pair counts to the host once
per call, not once per pair. Operands, shapes, modules and statement order are upstream's, so
outputs should be bit-identical.
"""

from __future__ import annotations

import json

LEVER = "structok_sync"
TAG = "opendde-opt"
MODULE, CLASS = "opendde.model.modules.structural_tokens", "StructuralTokenExpander"
METHODS = ("_pair_project_by_role_full", "_pair_project_by_role_full_chunk", "_pair_project_by_role_full_tile")

_STATS0 = {
    "installed": False,
    "patches": 0,
    "calls": 0,
    "pairs": 0,
    "empty": 0,
    "host_reads": 0,
    "by_method": {},
    "failures": 0,
    "failure": None,
}
STATS = json.loads(json.dumps(_STATS0))
_PATCH: dict = {}


class ActivationError(RuntimeError):
    pass


def project_rows(expander, flat_z, role_i, role_j):
    """Apply each role pair's projection to its rows of `flat_z` [..., rows, c_z]."""
    import torch

    n_roles = int(expander.n_roles)
    flat_delta = torch.zeros_like(flat_z)
    dummy_input = flat_z[..., :1, :]
    dummy_use = flat_z.new_zeros(())
    pair = role_i.to(torch.long) * n_roles + role_j.to(torch.long)
    counts = torch.bincount(pair, minlength=n_roles * n_roles).tolist()  # The only host sync in this call.
    STATS["host_reads"] += 1
    order = torch.sort(pair, stable=True).indices if pair.numel() else pair
    start = 0
    for proj_idx in range(n_roles * n_roles):
        projection = expander.pair_block_proj[proj_idx]
        n = int(counts[proj_idx]) if proj_idx < len(counts) else 0
        if n:
            idx = order[start : start + n]
            flat_delta[..., idx, :] = projection(flat_z[..., idx, :])
            STATS["pairs"] += 1
        else:
            # Keep every projection in the autograd graph for DDP, as upstream does.
            dummy_use = dummy_use + projection(dummy_input).sum() * 0.0
            STATS["empty"] += 1
        start += n
    return flat_delta, dummy_use


def _full(orig):
    def _pair_project_by_role_full(self, z, role):
        n_struct = role.shape[-1]
        batch_shape = z.shape[:-3]
        flat_z = z.reshape(*batch_shape, n_struct * n_struct, self.c_z)
        role_i = role[:, None].expand(n_struct, n_struct).reshape(-1)
        role_j = role[None, :].expand(n_struct, n_struct).reshape(-1)
        flat_delta, dummy_use = project_rows(self, flat_z, role_i, role_j)
        _count("_pair_project_by_role_full")
        return flat_delta.reshape(*batch_shape, n_struct, n_struct, self.c_z) + dummy_use

    _pair_project_by_role_full._orig = orig
    _pair_project_by_role_full._structok_sync = True
    return _pair_project_by_role_full


def _chunk(orig):
    def _pair_project_by_role_full_chunk(self, z, role, row_index):
        n_struct = role.shape[-1]
        chunk_len = row_index.numel()
        batch_shape = z.shape[:-3]
        flat_z = z.reshape(*batch_shape, chunk_len * n_struct, self.c_z)
        row_role = role.index_select(dim=0, index=row_index)
        role_i = row_role[:, None].expand(chunk_len, n_struct).reshape(-1)
        role_j = role[None, :].expand(chunk_len, n_struct).reshape(-1)
        flat_delta, dummy_use = project_rows(self, flat_z, role_i, role_j)
        _count("_pair_project_by_role_full_chunk")
        return flat_delta.reshape(*batch_shape, chunk_len, n_struct, self.c_z) + dummy_use

    _pair_project_by_role_full_chunk._orig = orig
    _pair_project_by_role_full_chunk._structok_sync = True
    return _pair_project_by_role_full_chunk


def _tile(orig):
    def _pair_project_by_role_full_tile(self, z, role, row_index, col_index):
        row_len = row_index.numel()
        col_len = col_index.numel()
        batch_shape = z.shape[:-3]
        flat_z = z.reshape(*batch_shape, row_len * col_len, self.c_z)
        row_role = role.index_select(dim=0, index=row_index)
        col_role = role.index_select(dim=0, index=col_index)
        role_i = row_role[:, None].expand(row_len, col_len).reshape(-1)
        role_j = col_role[None, :].expand(row_len, col_len).reshape(-1)
        flat_delta, dummy_use = project_rows(self, flat_z, role_i, role_j)
        _count("_pair_project_by_role_full_tile")
        return flat_delta.reshape(*batch_shape, row_len, col_len, self.c_z) + dummy_use

    _pair_project_by_role_full_tile._orig = orig
    _pair_project_by_role_full_tile._structok_sync = True
    return _pair_project_by_role_full_tile


FACTORIES = {
    "_pair_project_by_role_full": _full,
    "_pair_project_by_role_full_chunk": _chunk,
    "_pair_project_by_role_full_tile": _tile,
}


def _count(method: str) -> None:
    STATS["calls"] += 1
    STATS["by_method"][method] = STATS["by_method"].get(method, 0) + 1


def _sync() -> None:
    ps = list(_PATCH.values())
    STATS["patches"] = sum(1 for p in ps if getattr(p, "state", None) == "installed")
    STATS["installed"] = bool(ps) and STATS["patches"] == len(ps)


def install() -> None:
    """Patch the expander's role-pair projection methods. Idempotent."""
    from opt_core import autoload

    if not _PATCH:
        try:
            for m in METHODS:
                _PATCH[m] = autoload.patch_attr_at_import(MODULE, f"{CLASS}.{m}", FACTORIES[m], tag=TAG, name=LEVER)
        except autoload.PatchError as e:
            raise ActivationError(str(e)) from None
    _sync()


def armed() -> bool:
    return bool(_PATCH)


def _reset() -> None:
    STATS.clear()
    STATS.update(json.loads(json.dumps(_STATS0)))


def fallbacks(planned) -> list:
    if LEVER not in planned or not STATS["failure"]:
        return []
    return [f"{LEVER}:{STATS['failure']}"]


def kit_stats() -> dict:
    _sync()
    return json.loads(json.dumps(STATS, default=str))
