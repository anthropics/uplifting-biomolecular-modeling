"""Custom vmap rules for FFI kernel calls."""

from typing import Callable, Optional

_STATE = {"custom_vmap": None, "folded": 0, "unrolled": 0, "sequential_ffi": None}


def custom_vmap_available() -> Optional[str]:
    """Return None if custom_vmap is importable, else the reason it is not."""
    if _STATE["custom_vmap"] is None:
        try:
            from jax import custom_batching  # noqa: F401

            _ = custom_batching.custom_vmap
            _STATE["custom_vmap"] = ""
        except Exception as e:  # noqa: BLE001
            _STATE["custom_vmap"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    return _STATE["custom_vmap"] or None


def _bcast(x, batched: bool, V: int):
    import jax.numpy as jnp

    return x if batched else jnp.broadcast_to(x[None], (V,) + tuple(x.shape))


def fold_into_batch(fixed: Callable, generic: Callable, n_out: int = 1) -> Callable:
    """Wrap `fixed` so that vmap folds the mapped axis into batch axis B.

    Every array must have batch axis B leading. Under vmap, `generic` runs on the folded batch, or
    once per sample if it raises `Refused`.
    """
    if custom_vmap_available() is not None:
        return fixed
    import jax.numpy as jnp
    from jax import custom_batching
    from . import Refused

    @custom_batching.custom_vmap
    def call(*arrays):
        return fixed(*arrays)

    @call.def_vmap
    def rule(axis_size, in_batched, *arrays):
        V = int(axis_size)
        xs = [_bcast(x, bool(b), V) for x, b in zip(arrays, in_batched)]
        B = int(xs[0].shape[1])
        folded = [x.reshape((V * B,) + tuple(x.shape[2:])) for x in xs]
        try:
            out = generic(*folded)
            outs = list(out) if n_out > 1 else [out]
            outs = [o.reshape((V, B) + tuple(o.shape[1:])) for o in outs]
            _STATE["folded"] += 1
        except Refused:
            per = [generic(*[x[i] for x in xs]) for i in range(V)]
            outs = [jnp.stack([p[j] for p in per]) for j in range(n_out)] if n_out > 1 else [jnp.stack(per)]
            _STATE["unrolled"] += 1
        if n_out > 1:
            return tuple(outs), tuple(True for _ in outs)
        return outs[0], True

    return call


def per_sample(fn: Callable, n_out: int) -> Callable:
    """Wrap `fn` with a vmap rule that runs each sample separately.

    `fn` must return a tuple of `n_out` arrays, even when `n_out` is 1.
    """
    if custom_vmap_available() is not None:
        return fn
    import jax.numpy as jnp
    from jax import custom_batching

    @custom_batching.custom_vmap
    def call(*arrays):
        return fn(*arrays)

    @call.def_vmap
    def rule(axis_size, in_batched, *arrays):
        V = int(axis_size)
        xs = [_bcast(x, bool(b), V) for x, b in zip(arrays, in_batched)]
        per = [fn(*[x[i] for x in xs]) for i in range(V)]
        _STATE["unrolled"] += 1
        outs = tuple(jnp.stack([p[j] for p in per]) for j in range(n_out))
        return outs, tuple(True for _ in outs)

    return call


def status() -> dict:
    why = custom_vmap_available()
    return {
        "rule": (
            "custom_vmap: folds the vmapped axis into B (one launch), or runs one launch per sample when the "
            "folded call is not supported"
        )
        if why is None
        else "none (%s), ffi_call vmap_method=%s" % (why, _STATE["sequential_ffi"]),
        "ffi_vmap_method": _STATE["sequential_ffi"],
        "folded": _STATE["folded"],
        "unrolled": _STATE["unrolled"],
    }
