"""Sharding specs and collectives for the row-sharded pair representation.

With P devices, device d holds rows [d*N/P, (d+1)*N/P) of the [N, N, C] pair tensor.
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import MemLeverRefused
from . import LEVER, _lazy

A2A_MAX_ELEMS = 2**31  # Tiled all_to_all requires fewer than 2**31 local elements on jax 0.5-era GPU runtimes.
A2A_MAX_ELEMS_ENV = "ROWPAIR_JAX_A2A_MAX_ELEMS"
_A2A_RECORD: Dict[str, int] = {"kmax": 1, "calls": 0}


def rows_spec(axis: str, ndim: int = 3, row_dim: int = 0):
    _Mesh, _NS, P = _lazy.sharding()
    rd = row_dim % ndim
    return P(*[axis if i == rd else None for i in range(ndim)])


def cols_spec(axis: str, ndim: int = 3, col_dim: int = 1):
    return rows_spec(axis, ndim, col_dim)


def replicated_spec():
    _Mesh, _NS, P = _lazy.sharding()
    return P()


def named(rmesh: Any, spec: Any):
    _Mesh, NamedSharding, _P = _lazy.sharding()
    return NamedSharding(getattr(rmesh, "mesh", rmesh), spec)


def constrain(x: Any, rmesh: Any, row_dim: int = 0, axis: Optional[str] = None):
    jax = _lazy.jax()
    ax = axis or getattr(rmesh, "axis", None)
    if ax is None:
        raise MemLeverRefused(LEVER, "constrain: an axis name is required (pass a RowMesh or axis=)")
    return jax.lax.with_sharding_constraint(x, named(rmesh, rows_spec(ax, x.ndim, row_dim)))


def replicate(x: Any, rmesh: Any):
    """Constrain `x` to the replicated layout."""
    jax = _lazy.jax()
    return jax.lax.with_sharding_constraint(x, named(rmesh, replicated_spec()))


def put(tree: Any, rmesh: Any, spec: Any = None):
    jax = _lazy.jax()
    sh = named(rmesh, replicated_spec() if spec is None else spec)
    return jax.device_put(tree, sh)


def shard_map(f: Callable, rmesh: Any, in_specs: Any, out_specs: Any, check: bool = False) -> Callable:
    """Wrap `f` in shard_map, handling API differences between JAX versions."""
    fn, _flavour = _lazy.shard_map_impl()
    mesh = getattr(rmesh, "mesh", rmesh)
    params = inspect.signature(fn).parameters
    flag = "check_vma" if "check_vma" in params else "check_rep"
    if flag not in params:
        raise MemLeverRefused(LEVER, f"shard_map has neither check_vma nor check_rep ({sorted(params)})")
    return fn(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **{flag: bool(check)})


def shard_map_flavour() -> str:
    return _lazy.shard_map_impl()[1]


def next_multiple(n: int, p: int) -> int:
    n, p = int(n), int(p)
    if p < 1 or n < 0:
        raise ValueError(f"next_multiple: need n >= 0 and p >= 1 (got n={n}, p={p})")
    return ((n + p - 1) // p) * p


def pad_plan(n_rows: int, n_gpu: int) -> Dict[str, int]:
    n, p = int(n_rows), int(n_gpu)
    npad = next_multiple(n, p)
    return {"n": n, "n_padded": npad, "pad": npad - n, "n_loc": npad // p}


def pad_pair(x: Any, n_padded: int, dims: Sequence[int] = (0, 1), value: float = 0.0):
    """Right-pad `x` to length `n_padded` along `dims`.

    Callers must mask the padded rows.
    """
    jnp = _lazy.jnp()
    widths = [(0, 0)] * x.ndim
    for d in dims:
        d = d % x.ndim
        if x.shape[d] > int(n_padded):
            raise MemLeverRefused(LEVER, f"pad_pair: dim {d} has {x.shape[d]} > n_padded={n_padded}")
        widths[d] = (0, int(n_padded) - int(x.shape[d]))
    return jnp.pad(x, widths, mode="constant", constant_values=value)


def unpad_pair(x: Any, n_rows: int, dims: Sequence[int] = (0, 1)):
    jax = _lazy.jax()
    out = x
    for d in dims:
        out = jax.lax.slice_in_dim(out, 0, int(n_rows), axis=d % x.ndim)
    return out


def local_extent(n_rows: int, n_gpu: int, lever: str = LEVER) -> int:
    """Return rows per device, given `n_rows` already padded to a multiple of `n_gpu`."""
    n, p = int(n_rows), int(n_gpu)
    if p < 1:
        raise MemLeverRefused(lever, f"n_gpu must be >= 1, got {p}")
    if n % p != 0:
        raise MemLeverRefused(
            lever, f"num_rows={n} is not divisible by n_gpu={p} (pad or bucket to {next_multiple(n, p)})"
        )
    return n // p


def axis_index(axis: str):
    jax = _lazy.jax()
    return jax.lax.axis_index(axis)


def axis_size(axis: str) -> int:
    jax = _lazy.jax()
    fn = getattr(jax.lax, "axis_size", None)
    if fn is not None:
        return int(fn(axis))
    return int(jax.lax.psum(1, axis))


def gather(x_local: Any, axis: str, dim: int = 0):
    jax = _lazy.jax()
    return jax.lax.all_gather(x_local, axis, axis=dim % x_local.ndim, tiled=True)


def a2a_max_elems(environ: Optional[Mapping[str, str]] = None, lever: str = LEVER) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(A2A_MAX_ELEMS_ENV)
    if raw is None or str(raw).strip() == "":
        return A2A_MAX_ELEMS
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise MemLeverRefused(lever, f"{A2A_MAX_ELEMS_ENV} must be a positive integer, got {raw!r}") from None
    if value < 1:
        raise MemLeverRefused(lever, f"{A2A_MAX_ELEMS_ENV} must be a positive integer, got {raw!r}")
    return value


def a2a_plan(
    shape: Sequence[int], split_axis: int, concat_axis: int, limit: Optional[int] = None
) -> Tuple[Optional[int], List[int]]:
    """Plan slices that keep each all_to_all under `limit` elements, if possible."""
    dims = [int(s) for s in shape]
    nd = len(dims)
    lim = a2a_max_elems() if limit is None else int(limit)
    total = 1
    for s in dims:
        total *= s
    if total < lim:
        return None, []
    sa, ca = split_axis % nd, concat_axis % nd
    free = [d for d in range(nd) if d not in (sa, ca) and dims[d] > 1]
    if not free:
        return None, []
    dim = max(free, key=lambda d: (dims[d], d))
    per_index = total // dims[dim]
    if per_index >= lim:
        return None, []
    width = (lim - 1) // per_index
    k = -(-dims[dim] // width)
    base, extra = divmod(dims[dim], k)
    return dim, [base + 1] * extra + [base] * (k - extra)


def a2a_record() -> Dict[str, int]:
    return dict(_A2A_RECORD)


def a2a_reset() -> None:
    _A2A_RECORD.update(kmax=1, calls=0)


def a2a_fields() -> Dict[str, Any]:
    rec = a2a_record()
    return {"a2a_split": int(rec["kmax"])} if int(rec["calls"]) > 0 else {}


def all_to_all(x: Any, axis: str, split_axis: int, concat_axis: int, lever: str = LEVER):
    """Run a tiled all_to_all, slicing the input if it reaches the element limit.

    Slicing a dim that is neither split nor concatenated gives identical results.
    """
    jax = _lazy.jax(lever)
    nd = x.ndim
    sa, ca = split_axis % nd, concat_axis % nd
    dim, sizes = a2a_plan(x.shape, sa, ca)
    if dim is None:
        return jax.lax.all_to_all(x, axis, split_axis=sa, concat_axis=ca, tiled=True)
    jnp = _lazy.jnp(lever)
    pieces, start = [], 0
    for width in sizes:
        blk = jax.lax.slice_in_dim(x, start, start + width, axis=dim)
        pieces.append(jax.lax.all_to_all(blk, axis, split_axis=sa, concat_axis=ca, tiled=True))
        start += width
    _A2A_RECORD["calls"] = int(_A2A_RECORD["calls"]) + 1
    _A2A_RECORD["kmax"] = max(int(_A2A_RECORD["kmax"]), len(sizes))
    return jnp.concatenate(pieces, axis=dim)


def rows_to_cols(x_rows: Any, axis: str, row_dim: int = 0, col_dim: int = 1):
    """Convert the row block [N/P, N, ...] to the column block [N, N/P, ...]."""
    nd = x_rows.ndim
    return all_to_all(x_rows, axis, split_axis=col_dim % nd, concat_axis=row_dim % nd)


def cols_to_rows(x_cols: Any, axis: str, row_dim: int = 0, col_dim: int = 1):
    nd = x_cols.ndim
    return all_to_all(x_cols, axis, split_axis=row_dim % nd, concat_axis=col_dim % nd)


def transpose_block(x_rows: Any, axis: str, row_dim: int = 0, col_dim: int = 1):
    """Return this device's row block of `x^T` from its row block of `x`."""
    jnp = _lazy.jnp()
    return jnp.swapaxes(rows_to_cols(x_rows, axis, row_dim, col_dim), row_dim % x_rows.ndim, col_dim % x_rows.ndim)


def local_block(x_full: Any, axis: str, n_loc: int, dim: int = 0):
    jax = _lazy.jax()
    start = jax.lax.axis_index(axis) * int(n_loc)
    return jax.lax.dynamic_slice_in_dim(x_full, start, int(n_loc), axis=dim % x_full.ndim)


def psum(x: Any, axis: str):
    jax = _lazy.jax()
    return jax.lax.psum(x, axis)


def ppermute_shift(x: Any, axis: str, shift: int = 1):
    jax = _lazy.jax()
    p = axis_size(axis)
    perm = [(j, (j + int(shift)) % p) for j in range(p)]
    return jax.lax.ppermute(x, axis, perm)
