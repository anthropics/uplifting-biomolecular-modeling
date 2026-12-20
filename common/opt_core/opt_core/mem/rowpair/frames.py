"""Row-blocked versions of pieces of an AF3-style engine's post-processing.

The AF3 token-frame search runs without the all-pairs tensors. The clash count avoids them when they
would be too large.
"""

from __future__ import annotations

from typing import Optional, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import env_int

__all__ = [
    "ENV_FRAME_ROWS",
    "ENV_FRAME_BUDGET_MB",
    "ENV_CLASH_MAX_GB",
    "ENV_CLASH_ROWS",
    "frame_rows",
    "nearest_atoms_rows",
    "count_pairs_within",
]

ENV_FRAME_ROWS = "ROWPAIR_FRAME_ROWS"
ENV_FRAME_BUDGET_MB = "ROWPAIR_FRAME_BUDGET_MB"
ENV_CLASH_MAX_GB = "ROWPAIR_CLASH_MAX_GB"
ENV_CLASH_ROWS = "ROWPAIR_CLASH_ROWS"


def frame_rows(
    n_keys: int,
    rows: Optional[int] = None,
    bytes_per_pair: int = 40,
    budget_bytes: Optional[int] = None,
    *,
    record: bool = True,
) -> Tuple[int, str]:
    """Return the query block size for `nearest_atoms_rows` and where it came from."""
    from .shard import choose_block_rows

    env_rows = env_int(ENV_FRAME_ROWS, 0)
    given = int(rows) if (rows is not None and int(rows) > 0) else (env_rows if env_rows > 0 else None)
    r, src = choose_block_rows(
        rows=given,
        budget_bytes=budget_bytes,
        env=ENV_FRAME_BUDGET_MB,
        default_mb=1024,
        bytes_per_row=max(1, int(n_keys) * int(bytes_per_pair)),
        cap_elems=None,
    )
    if given is not None and not (rows is not None and int(rows) > 0):
        src = src.replace("given", "env:" + ENV_FRAME_ROWS, 1)
    if record:
        from .evidence import record_schedule

        record_schedule(frame_rows=r, frame_rows_source=src)
    return r, src


def nearest_atoms_rows(
    x, query_index, atom_mask, atom_group, k: int = 3, eps: float = 1e-8, inf: float = 1e9, rows: Optional[int] = None
):
    """Return indices [*, n_q, k] of each query atom's k nearest unmasked same-group atoms."""
    lead = tuple(x.shape[:-2])
    n_atom = int(x.shape[-2])
    query_index = query_index.long().expand(*lead, query_index.shape[-1])
    n_q = int(query_index.shape[-1])
    rb, _ = frame_rows(n_atom, rows)
    mask_k = atom_mask.expand(*lead, n_atom)
    group_k = atom_group.expand(*lead, n_atom)
    out = torch.empty(lead + (n_q, int(k)), dtype=torch.long, device=x.device)
    for t0 in range(0, n_q, rb):
        t1 = min(n_q, t0 + rb)
        q = query_index[..., t0:t1]
        xq = torch.gather(x, dim=-2, index=q.unsqueeze(-1).expand(*lead, t1 - t0, 3))
        mq = torch.gather(mask_k, dim=-1, index=q)
        gq = torch.gather(group_k, dim=-1, index=q)
        # Keep upstream's exact elementwise operations so the top-k indices stay bit-identical.
        pair_mask = mq[..., None] * mask_k[..., None, :]
        same_group = gq[..., None] == group_k[..., None, :]
        pair_mask = pair_mask * same_group
        d = torch.sum(eps + (xq[..., None, :] - x[..., None, :, :]) ** 2, dim=-1) ** 0.5  # [*, t1 - t0, N_atom]
        d = d * pair_mask + inf * (1 - pair_mask)
        _, idx = torch.topk(d, k=int(k), dim=-1, largest=False)
        out[..., t0:t1, :] = idx
        del xq, mq, gq, pair_mask, same_group, d, idx
    return out


def count_pairs_within(
    a, b, threshold: float, rows: Optional[int] = None, max_pair_bytes: Optional[float] = None
) -> int:
    """Count pairs closer than `threshold`, in row blocks if the [n_a, n_b] matrix is too large."""
    if a.dim() != 2 or b.dim() != 2:
        raise RowpairRefused(f"count_pairs_within: a, b must be [n, 3]; got {tuple(a.shape)}, {tuple(b.shape)}")
    cap = float(max_pair_bytes) if max_pair_bytes is not None else float(env_int(ENV_CLASH_MAX_GB, 8)) * 1e9
    rb = int(rows) if rows else env_int(ENV_CLASH_ROWS, 8192)
    if int(a.shape[0]) * int(b.shape[0]) * 4 <= cap:
        return int((torch.cdist(a, b, p=2) < threshold).sum().item())
    n = 0
    for r0 in range(0, int(a.shape[0]), rb):
        n += int((torch.cdist(a[r0 : r0 + rb], b, p=2) < threshold).sum().item())
    return n
