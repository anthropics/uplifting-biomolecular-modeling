"""Cache the permuted pair input that OpenDDE's diffusion module recomputes every step.

A cached copy is reused while its source tensor is unchanged, so outputs are bit-identical.
"""

from __future__ import annotations

import json
import threading
import weakref

LEVER = "zprep_hoist"
TAG = "opendde-opt"
MODULE, ATTR = "opendde.model.modules.diffusion", "permute_final_dims"
PERM = (2, 0, 1)
MAX_ENTRIES = 1

_STATS0 = {
    "installed": False,
    "patches": 0,
    "calls": 0,
    "hits": 0,
    "records": 0,
    "passthrough": 0,
    "entries": 0,
    "failures": 0,
    "failure": None,
}
STATS = json.loads(json.dumps(_STATS0))
_PATCH = {"perm": None}
_LOCK = threading.Lock()
_MEMO: "dict[int, _Entry]" = {}


class ActivationError(RuntimeError):
    pass


class _Entry:
    __slots__ = ("ref", "key", "out", "__weakref__")

    def __init__(self, src, key, out):
        self.ref = weakref.ref(src, lambda _, at=id(src): _MEMO.pop(at, None))
        self.key = key
        self.out = out


def _key(t):
    return (t.data_ptr(), t.is_inference() or t._version, tuple(t.shape), t.dtype, tuple(t.stride()), str(t.device))


def _evict_dead() -> None:
    for k in [k for k, e in _MEMO.items() if e.ref() is None]:
        _MEMO.pop(k, None)


def lookup(src):
    """Return the cached permutation of `src`, or None if missing or stale."""
    ent = _MEMO.get(id(src))
    if ent is None:
        return None
    if ent.ref() is not src or ent.key != _key(src):
        _MEMO.pop(id(src), None)  # The id was reused, or the tensor has changed.
        return None
    return ent.out


def record(src, out) -> None:
    _evict_dead()
    while len(_MEMO) >= MAX_ENTRIES:  # Evict oldest first, in dict order.
        _MEMO.pop(next(iter(_MEMO)))
    _MEMO[id(src)] = _Entry(src, _key(src), out)
    STATS["entries"] = len(_MEMO)


def clear() -> None:
    _MEMO.clear()
    STATS["entries"] = 0


def make_perm_wrapper(orig):
    """Wrap `permute_final_dims` with a one-entry cache."""
    import torch

    def permute_final_dims(tensor, inds):
        try:
            eligible = (
                tuple(int(i) for i in inds) == PERM
                and isinstance(tensor, torch.Tensor)
                and tensor.is_cuda
                and tensor.dim() >= 3
                and not (torch.is_grad_enabled() and tensor.requires_grad)
            )
        except Exception:  # noqa: BLE001
            eligible = False
        if not eligible:
            STATS["passthrough"] += 1
            return orig(tensor, inds)
        with _LOCK:
            STATS["calls"] += 1
            hit = lookup(tensor)
            if hit is not None:
                STATS["hits"] += 1
                return hit
            clear()  # Release the old cached copy before allocating a new one.
            out = orig(tensor, inds).contiguous()
            record(tensor, out)
            STATS["records"] += 1
            return out

    permute_final_dims.__wrapped__ = orig
    return permute_final_dims


def _sync() -> None:
    p = _PATCH["perm"]
    STATS["patches"] = 1 if (p is not None and getattr(p, "state", None) == "installed") else 0
    STATS["installed"] = p is not None and STATS["patches"] == 1
    STATS["entries"] = len(_MEMO)


def install() -> None:
    from opt_core import autoload

    if _PATCH["perm"] is None:
        try:
            _PATCH["perm"] = autoload.patch_attr_at_import(MODULE, ATTR, make_perm_wrapper, tag=TAG, name=LEVER)
        except autoload.PatchError as e:
            raise ActivationError(str(e)) from None
    _sync()


def armed() -> bool:
    return _PATCH["perm"] is not None


def _reset() -> None:
    clear()
    STATS.clear()
    STATS.update(json.loads(json.dumps(_STATS0)))


def served() -> int:
    return int(STATS["calls"])


def fallbacks(planned) -> list:
    if LEVER not in planned or not STATS["failure"]:
        return []
    return [f"{LEVER}:{STATS['failure']}"]


def kit_stats() -> dict:
    _sync()
    return json.loads(json.dumps(STATS, default=str))
