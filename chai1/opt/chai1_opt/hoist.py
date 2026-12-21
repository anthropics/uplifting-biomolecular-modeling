"""Reset the denoiser's hoisted (step-invariant) state between folds.

HoistedDiffusionWrapper caches it by tensor address, so a reused address would give stale results.
"""

from __future__ import annotations

import gc
import sys
import weakref
from typing import Optional, Tuple

ITEM_TENSORS = ("token_pair_trunk_repr", "atom_single_input_feats")  # Inputs compared by identity to detect a new fold.
KEYED = "item"
RELEASE = "trunk_boundary"
STATE = {"keyed": KEYED, "release": RELEASE}
HOIST_FIELDS = ("cache", "_graph", "_static_kw", "_static_out")
CONF_KEY = "confidence_head.pt"
LOADER_ATTR = "chai1_opt_hoist"

_LIVE: "weakref.WeakSet" = weakref.WeakSet()
_CLASSES = {}
_COUNTS = {"conf_entry": 0}


class ConfidenceEntry:
    """Confidence head that releases hoisted denoiser state before its forward."""

    chai1_opt_lever = "hoist"

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def forward(self, *args, **kw):
        if release_all():
            _COUNTS["conf_entry"] += 1
        return self._inner.forward(*args, **kw)

    def __call__(self, *args, **kw):
        if release_all():
            _COUNTS["conf_entry"] += 1
        return self._inner(*args, **kw)


def serve(handle, parts: Optional[dict] = None) -> bool:
    """Wrap `handle.loader` so that it returns the confidence head as a ConfidenceEntry."""
    loader = getattr(handle, "loader", None)
    if not callable(loader) or getattr(loader, LOADER_ATTR, False):
        return False
    if parts is not None and not parts.get("flat_rest", True):
        return False

    def load_exported(comp_key, device, _inner=loader):
        part = _inner(comp_key, device)
        return ConfidenceEntry(part) if str(comp_key) == CONF_KEY else part

    setattr(load_exported, LOADER_ATTR, True)
    load_exported.__wrapped__ = loader
    load_exported.__name__ = getattr(loader, "__name__", "load_exported")
    C1 = getattr(handle, "C1", None)
    if C1 is not None and getattr(C1, "load_exported", None) is loader:
        C1.load_exported = load_exported
    handle.loader = load_exported
    return True


def static_key(crop_size, kw: dict) -> tuple:
    return (crop_size,) + tuple(
        (k, tuple(v.shape), str(v.dtype)) for k, v in sorted(kw.items()) if hasattr(v, "shape") and hasattr(v, "dtype")
    )


def same_item(refs: Tuple[weakref.ref, ...], kw: dict) -> bool:
    return len(refs) == len(ITEM_TENSORS) and all(r() is kw[n] for r, n in zip(refs, ITEM_TENSORS))


def _empty_cache() -> None:
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.cuda.empty_cache()


def release_all() -> int:
    return sum(1 for d in list(_LIVE) if d.release())


def classes(S):
    if id(S) in _CLASSES:
        return _CLASSES[id(S)]

    class ItemKeyedDenoiser(S.HoistedDiffusionWrapper):
        n_precompute = 0
        n_release = 0
        _sig = None
        _item: tuple = ()
        _collected: tuple = ()

        def forward(self, crop_size, *, return_on_cpu=False, move_to_device=None, **kw):
            kw = S._move(kw, move_to_device)
            sig = static_key(crop_size, kw)
            if sig != self._sig or not same_item(self._item, kw):
                self.release()  # Clear the hoisted state so the base forward recomputes it for this fold.
                self.n_precompute += 1
                self._sig = sig
                self._item = tuple(weakref.ref(kw[n]) for n in ITEM_TENSORS)
            return super().forward(crop_size, return_on_cpu=return_on_cpu, **kw)

        def release(self) -> bool:
            """Free the hoisted state and return True if there was any."""
            if self.key is None and self._sig is None:
                return False
            for hf in self.hf.values():
                for f in HOIST_FIELDS:
                    setattr(hf, f, None)
            if getattr(self, "compile", None) and self._sig not in self._collected:
                # Compiling leaves reference cycles that hold GPU memory.
                self._collected += (self._sig,)
                gc.collect()
            self.key = None
            self._sig = None
            self._item = ()
            self.n_release += 1
            _empty_cache()
            return True

    class ItemBoundaryTrunk(S.EagerTrunkWrapper):
        def forward(self, crop_size, **kw):
            release_all()  # Release any hoisted state that earlier folds left behind.
            from . import stack

            # In `exact` mode on compute capability 8.0, use the `as_traced` path above crop size
            # 1024, since large matmul rounding can depend on shape.
            if stack.status().get("mode") == "exact" and stack.gpu_info()["cc"] == "8.0":
                sys.modules["chai1_eager.trunk"].CFG["as_traced"] = crop_size > 1024
            return super().forward(crop_size, **kw)

    _CLASSES[id(S)] = (ItemKeyedDenoiser, ItemBoundaryTrunk)
    return _CLASSES[id(S)]


def adopt(parts: dict, S, handle=None) -> dict:
    D, T = classes(S)
    dw, tw = parts.get("diffusion"), parts.get("trunk")
    if type(dw) is not S.HoistedDiffusionWrapper or type(tw) is not S.EagerTrunkWrapper:
        raise TypeError(
            f"the installed modules are not the expected eager wrappers: diffusion={type(dw).__name__} "
            f"trunk={type(tw).__name__}"
        )
    dw.__class__ = D
    tw.__class__ = T
    _LIVE.add(dw)
    if handle is not None:
        serve(handle, parts)
    return dict(STATE)


def conf_entry_releases() -> int:
    return int(_COUNTS["conf_entry"])


def stats(dw) -> Optional[dict]:
    if not isinstance(dw, tuple(c[0] for c in _CLASSES.values())):
        return None
    return dict(STATE, n_precompute=dw.n_precompute, n_release=dw.n_release)


def verdict(st: Optional[dict], items: Optional[int], ok: Optional[int] = None) -> Optional[str]:
    """Return an error message if the number of precomputes isn't between `ok` and `items`.

    `items` and `ok` count attempted and completed fold calls, one per seed and trunk sample.
    """
    if st is None or items is None:
        return None
    n = st.get("n_precompute")
    if n == items:
        return None
    if n > items:
        return f"hoist_precomputes={n}>{items}: the denoiser precomputation ran more than once for a prediction"
    covered = items if ok is None else ok
    if n >= covered:
        return None
    return (
        f"hoist_precomputes={n}<{covered} completed predictions: a completed prediction was denoised with stale "
        "tensors from an earlier prediction"
    )


def unreached(st: Optional[dict], items: Optional[int], ok: Optional[int] = None) -> Optional[int]:
    if st is None or items is None:
        return None
    n = st.get("n_precompute")
    if n is None or n >= items:
        return None
    covered = items if ok is None else ok
    return (items - n) if n >= covered else None
