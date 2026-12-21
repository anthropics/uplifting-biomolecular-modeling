"""Keep AlphaFold parameters and recycling inputs on the device across recycles.

Outputs are cast to float16 on the device. By default, scalars are fetched each recycle and the rest
once per prediction. A custom recycle loop disables this optimization, and a custom callback
receives each result fully fetched.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional, Tuple

from . import edits

NAME = "DEVICE_RESIDENT"
TARGET_MODULE = "alphafold.model.model"
TARGET_CLASS = "RunModel"
MARKER = "_device_resident"

_STATE: Dict[str, Any] = {
    "enabled": False,
    "calls": 0,
    "uploads": 0,
    "hits": 0,
    "fetched_bytes": 0,
    "fetch": "last",
    "deferred": 0,
    "deferred_fetches": 0,
}
FETCH_LAST, FETCH_EACH = "last", "each"
EACH_FLAGS = ("--save-recycles", "--save-all")


def fetch_policy(argv=None) -> str:
    args = list(sys.argv[1:] if argv is None else argv)
    return FETCH_EACH if any(a in EACH_FLAGS for a in args) else FETCH_LAST


class _Deferred(dict):
    """Result dict whose array leaves stay on the device until read.

    `items()` and `values()` yield uninitialized placeholders for deferred arrays, so read them by key.
    """

    __slots__ = ("_dev", "_jax", "_twin")

    def __init__(self, *args, jax=None, twin=None, **kwargs):
        # Accept the same arguments as dict(), since dm-tree rebuilds mappings as type(d)(pairs).
        dict.__init__(self, *args, **kwargs)
        self._dev: Dict[Any, Any] = {}
        self._jax = jax
        self._twin = twin

    def _fetch(self, key):
        _fetch_pending([self])
        return dict.__getitem__(self, key)

    def __getitem__(self, key):
        if key in self._dev:
            return self._fetch(key)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        return self[key] if dict.__contains__(self, key) else default

    def pop(self, key, *default):
        if key in self._dev and not isinstance(dict.get(self, key), dict):
            self._fetch(key)
        self._dev.pop(key, None)
        return dict.pop(self, key, *default)

    def __setitem__(self, key, value):
        # Keep the entry deferred when upstream's float16 cast writes the same placeholder array back.
        if key in self._dev and value is not dict.get(self, key):
            self._dev.pop(key, None)
        dict.__setitem__(self, key, value)

    def __delitem__(self, key):
        self._dev.pop(key, None)
        dict.__delitem__(self, key)

    def release(self) -> None:
        """Drop unread device arrays, leaving uninitialized placeholders."""
        self._dev.clear()
        for v in dict.values(self):
            if isinstance(v, _Deferred):
                v.release()

    def __reduce_ex__(self, protocol):
        return (dict, (materialize(self),))


def _host_f16(jax, tree):
    import numpy as np

    return jax.tree_util.tree_map(lambda v: _writable(np.asarray(v, np.float16)), tree)


def _writable(array):
    """Return a fetched array in writable form, copying it only if NumPy requires that."""
    try:
        array.setflags(write=True)
    except ValueError:
        if not "".join(sys.argv[:1]).endswith("colabfold_batch"):  # That command never writes into a result.
            return array.copy()
    return array


def _nbytes(jax, tree) -> int:
    return sum(int(getattr(v, "nbytes", 0)) for v in jax.tree_util.tree_leaves(tree))


def _fetch_pending(roots) -> int:
    pending, slots = [], []
    for r in roots:
        _collect_pending(r, pending, slots)
    if not pending:
        return 0
    jax = next(d._jax for d, _ in slots)
    host = _host_f16(jax, jax.device_get(pending))
    _STATE["fetched_bytes"] += _nbytes(jax, host)
    _STATE["deferred_fetches"] += 1
    for (d, k), h, dev in zip(slots, host, pending):
        if d._twin is not None and _is_host_array(h):
            d._twin[id(h)] = (h, dev)
        dict.__setitem__(d, k, h)
    return len(pending)


def _collect_pending(d, pending, slots) -> None:
    if isinstance(d, _Deferred):
        for k in list(d._dev):
            pending.append(d._dev.pop(k))
            slots.append((d, k))
    for k in list(dict.keys(d)):
        v = dict.__getitem__(d, k)
        if isinstance(v, dict):
            _collect_pending(v, pending, slots)


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(dict.__getitem__(x, k)) for k in dict.keys(x)}
    return x


def materialize(tree):
    """Return plain dicts of host float16 arrays, fetching deferred ones together."""
    if not isinstance(tree, dict):
        return tree
    _fetch_pending([tree])
    return _plain(tree)


_MESH: Dict[str, Any] = {"rmesh": None}


def set_mesh(rmesh) -> None:
    """Set the mesh for runners built afterward, or None for one device."""
    _MESH["rmesh"] = rmesh


def _device_put(jax, v, replicated: bool):
    """Place a host leaf on the device, or replicate a parameter on the mesh.

    On a mesh, batch leaves stay on the host until the jitted function places them.
    """
    rmesh = _MESH["rmesh"]
    if rmesh is None:
        return jax.device_put(v)
    if not replicated:
        return v
    from opt_core.mem.rowpair_jax import shard as _shard  # noqa: PLC0415

    return _shard.put(v, rmesh)


def _is_host_array(v) -> bool:
    import numpy as np

    return isinstance(v, np.ndarray)


class _Resident:
    """Map host array ids to (host array, device copy).

    Holding the host array keeps its id from being reused.
    """

    def __init__(self):
        self.table: Dict[int, Tuple[Any, Any]] = {}

    def purge(self) -> None:
        """Drop all cached device copies so the next prediction sees edited host arrays."""
        self.table.clear()

    def to_device(self, tree, jax, keep: Dict[int, Tuple[Any, Any]], replicated: bool = True):
        def leaf(v):
            if not _is_host_array(v):
                return v
            hit = self.table.get(id(v))
            if hit is not None and hit[0] is v:
                keep[id(v)] = hit
                _STATE["hits"] += 1
                return hit[1]
            d = _device_put(jax, v, replicated)
            _STATE["uploads"] += 1
            if d is not v:
                keep[id(v)] = (v, d)
            return d

        return jax.tree_util.tree_map(leaf, tree)


def _cast_tree_f16(jax, jnp):
    """Return a function that casts an output tree to float16 on the device.

    Each original leaf is freed once cast, to lower peak memory.
    """
    f16 = jnp.float16

    def cast_leaf(v):
        w = v.astype(f16)
        if w is not v and hasattr(v, "delete"):
            try:
                w.block_until_ready()  # Wait for the copy before deleting its source.
                v.delete()
            except Exception:  # noqa: BLE001
                pass
        return w

    def cast(tree):
        return jax.tree_util.tree_map(cast_leaf, tree)

    return cast


def _build_deferred(jax, node, resident, keep, scal_dev, scal_slot):
    """Build a _Deferred tree from `node`.

    Defined at module level, since a recursive closure's reference cycle would keep device arrays alive.
    """
    import numpy as np

    if not isinstance(node, dict):
        return node
    d = _Deferred(jax=jax, twin=keep if resident else None)
    for k, v in node.items():
        if isinstance(v, dict):
            dict.__setitem__(d, k, _build_deferred(jax, v, resident or k == "prev", keep, scal_dev, scal_slot))
        elif getattr(v, "ndim", None) == 0:
            scal_dev.append(v)
            scal_slot.append((d, k))
            dict.__setitem__(d, k, None)
        else:
            ph = np.empty(tuple(v.shape), np.float16)
            if resident:
                keep[id(ph)] = (ph, v)
            dict.__setitem__(d, k, ph)
            d._dev[k] = v
            _STATE["deferred"] += 1
    return d


def _defer_tree(jax, out16, keep):
    """Fetch 0-d outputs now and defer the rest behind float16 placeholders."""
    scal_dev, scal_slot = [], []
    host = _build_deferred(jax, out16, False, keep, scal_dev, scal_slot)
    if scal_dev:
        vals = _host_f16(jax, jax.device_get(scal_dev))
        _STATE["fetched_bytes"] += _nbytes(jax, vals)
        for (d, k), hv in zip(scal_slot, vals):
            dict.__setitem__(d, k, hv)
    return host


def _wrap_apply(apply, jax, jnp, runner=None):
    import numpy as np

    res = _Resident()
    cast = _cast_tree_f16(jax, jnp)
    last: Dict[str, Any] = {"tree": None}

    def is_concrete(v) -> bool:
        return isinstance(v, jax.Array) and not isinstance(v, jax.core.Tracer)

    def wrapped(params, key, batch):
        if (for_a_script := wrapped.for_a_script) and isinstance(prev := batch.get("prev"), _Deferred):
            batch = {**batch, "prev": {**_plain(prev), **prev._dev}}
        if not wrapped.resident:
            _STATE["calls"] += 1
            return edits.retrying_without_kernels(apply, params, key, batch, config=getattr(runner, "config", None))
        if last["tree"] is not None:  # Free the previous recycle's deferred leaves.
            last["tree"].release()
            last["tree"] = None
        batch = _plain(batch)
        keep: Dict[int, Tuple[Any, Any]] = {}
        params_d = res.to_device(params, jax, keep, replicated=True)
        batch_d = res.to_device(batch, jax, keep, replicated=False)
        out = edits.retrying_without_kernels(apply, params_d, key, batch_d, config=getattr(runner, "config", None))
        _STATE["calls"] += 1
        leaves = jax.tree_util.tree_leaves(out)
        if not leaves or not all(is_concrete(v) for v in leaves):
            res.table = keep
            return out
        out16 = cast(out)
        policy = getattr(runner, "_fetch_policy", None) or _STATE["fetch"]
        # With --save-recycles or --save-all, fetch the whole tree now.
        if policy == FETCH_EACH or not isinstance(out16, dict):
            # Convert 0-d leaves from NumPy scalars to arrays, as upstream does.
            host = _host_f16(jax, jax.device_get(out16))
            _STATE["fetched_bytes"] += _nbytes(jax, host)
            prev_h = host.get("prev") if isinstance(host, dict) else None
            prev_d = out16.get("prev") if isinstance(out16, dict) else None
            if isinstance(prev_h, dict) and isinstance(prev_d, dict):
                for k, hv in prev_h.items():
                    dv = prev_d.get(k)
                    if _is_host_array(hv) and dv is not None:
                        keep[id(hv)] = (hv, dv)
            res.table = keep
            return host
        host = _defer_tree(jax, out16, keep)
        res.table = keep
        if for_a_script:  # Fetch all outputs but `prev` now, since a user's callback may keep, copy or walk them.
            wrapped.prev = host.pop("prev")
            return {"prev": wrapped.prev, **materialize(host)}
        last["tree"] = host
        return host

    def purge() -> None:
        if last["tree"] is not None:
            last["tree"].release()
            last["tree"] = None
        res.purge()

    wrapped.resident = wrapped.for_a_script = False
    wrapped._device_resident_inner = apply  # type: ignore[attr-defined]
    wrapped._device_resident_purge = purge  # type: ignore[attr-defined]
    return wrapped


def _subclass(base):
    class RunModel(base):  # noqa: D401
        __doc__ = base.__doc__

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            import jax
            import jax.numpy as jnp

            apply = self.apply
            if _MESH["rmesh"] is not None:
                from opt_core.mem.rowpair_jax import alphafold as _recipe  # noqa: PLC0415

                apply = _recipe.jit_sharded(apply, _MESH["rmesh"], n_args=3)
            self.apply = self._resident_apply = _wrap_apply(apply, jax, jnp, runner=self)
            self._fetch_policy = FETCH_LAST

        def predict(self, *args, **kwargs):
            """Run upstream's recycle loop, then fetch remaining outputs to the host once."""
            self._fetch_policy = _STATE["fetch"] = fetch_policy()
            if not hasattr(self, "_resident_apply"):  # A subclass may skip the __init__ above.
                return super().predict(*args, **kwargs)
            callback = args[3] if len(args) > 3 else kwargs.get("callback")
            apply = self._resident_apply
            stocks_loop = not edits.replaced(base.predict, base.__init__)
            apply.resident = stocks_loop and self.apply is apply
            apply.for_a_script = callback is not None and edits.replaced(
                getattr(callback, "_colabfold_opt_callback", callback)
            )

            def on_pass(*given, **named):
                prev = vars(apply).pop("prev", None)
                apply.resident = False  # The callback may reuse this runner and edit its inputs in place.
                apply._device_resident_purge()
                reply = callback(*given, **named)
                apply.resident, apply.for_a_script = self.apply is apply, True
                if not apply.resident:
                    materialize(prev)
                return reply

            if apply.for_a_script and stocks_loop:
                args, kwargs = args[:3], {**kwargs, "callback": on_pass}
            try:
                result = super().predict(*args, **kwargs)
                if isinstance(result, tuple):
                    return (materialize(result[0]),) + tuple(result[1:])
                return materialize(result)
            finally:
                apply.resident = apply.for_a_script = False
                apply._device_resident_purge()

    setattr(RunModel, MARKER, True)
    RunModel.__qualname__ = base.__qualname__
    RunModel.__module__ = base.__module__
    return RunModel


def enable(module=None) -> bool:
    """Replace `alphafold.model.model.RunModel` with the device-resident subclass."""
    import importlib

    m = module if module is not None else importlib.import_module(TARGET_MODULE)
    base = getattr(m, TARGET_CLASS)
    if not getattr(base, MARKER, False):
        setattr(m, TARGET_CLASS, _subclass(base))
    _STATE["enabled"] = True
    return True


def reset_for_tests() -> None:
    _STATE.update(
        enabled=False, calls=0, uploads=0, hits=0, fetched_bytes=0, fetch=FETCH_LAST, deferred=0, deferred_fetches=0
    )
    _MESH["rmesh"] = None


def marker_present(module=None) -> Optional[bool]:
    m = module if module is not None else sys.modules.get(TARGET_MODULE)
    if m is None:
        return None
    return bool(getattr(getattr(m, TARGET_CLASS, None), MARKER, False))
