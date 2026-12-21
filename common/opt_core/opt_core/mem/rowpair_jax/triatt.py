"""Triangle attention helpers for a row-sharded pair tensor.

The pair mask need not be symmetric.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from . import LEVER, _lazy
from . import shard as _shard

NUMERICS_CLASS = "moves_bytes"


def bias_full(bias_local: Any, axis: str, row_dim: int = 0):
    """All-gather the row-sharded attention bias along `row_dim`."""
    return _shard.gather(bias_local, axis, dim=row_dim)


def enter_transposed(x_rows: Any, axis: str, row_dim: int = 0, col_dim: int = 1):
    """Return this device's row block of `x^T` from its row block of `x`."""
    return _shard.transpose_block(x_rows, axis, row_dim, col_dim)


def exit_transposed(y_rows_t: Any, axis: str, row_dim: int = 0, col_dim: int = 1):
    return _shard.transpose_block(y_rows_t, axis, row_dim, col_dim)


def mask_rows(pair_mask_full: Any, axis: str, n_loc: int):
    return _shard.local_block(pair_mask_full, axis, n_loc, dim=0)


def mask_cols(pair_mask_full: Any, axis: str, n_loc: int):
    jnp = _lazy.jnp()
    return jnp.swapaxes(_shard.local_block(pair_mask_full, axis, n_loc, dim=1), 0, 1)


def kernel_gate(n_loc: int, n_cols: int, constraints: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """Return `(ok, reason)` for whether a fused attention kernel fits the local block."""
    c = dict(constraints or {})
    if not c:
        return True, "unconstrained"
    checks = (
        ("min_rows", lambda v: n_loc >= int(v), n_loc),
        ("min_cols", lambda v: n_cols >= int(v), n_cols),
        ("row_multiple", lambda v: n_loc % int(v) == 0, n_loc),
        ("col_multiple", lambda v: n_cols % int(v) == 0, n_cols),
        ("max_cols", lambda v: n_cols <= int(v), n_cols),
        ("max_rows", lambda v: n_loc <= int(v), n_loc),
    )
    for key, ok, extent in checks:
        if key in c and c[key] is not None and not ok(c[key]):
            return False, f"{key}={c[key]}:{extent}"
    unknown = sorted(k for k in c if k not in {k for k, _, _ in checks})
    if unknown:
        return False, f"unknown_constraint={','.join(unknown)}"
    return True, "fits"


def kernel_fields(name: str, ok: bool, reason: str) -> dict:
    return {"kernel": str(name) if ok else "jnp", "kernel_reason": str(reason).replace(" ", "_")}
