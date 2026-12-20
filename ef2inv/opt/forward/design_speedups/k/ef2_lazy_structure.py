"""Defer ESMFold2 diffusion sampling until `sample_atom_coords` is read.

Only seeded calls that do not run the confidence head are deferred. Callers must not modify the
sampler's inputs in place before reading the coordinates.
"""

from __future__ import annotations

import types

import torch
from transformers.models.esmfold2.modeling_esmfold2_common import _seed_context

KEY = "sample_atom_coords"


class _Deferred:
    __slots__ = ("fn", "args", "kwargs", "seed", "autocast", "z_bf16", "result")

    def __init__(self, fn, args, kwargs, seed, autocast):
        self.fn, self.args, self.kwargs, self.seed, self.autocast, self.result = (
            fn,
            args,
            dict(kwargs),
            seed,
            autocast,
            None,
        )
        self.z_bf16 = None
        z = self.kwargs.get("z_trunk")
        if torch.is_tensor(z) and z.dtype == torch.float32 and z.is_contiguous():
            # Store `z_trunk` as bf16 when that loses no precision.
            if not bool(z.view(torch.int16)[..., 0::2].any()):
                self.z_bf16 = z.to(torch.bfloat16)
                self.kwargs["z_trunk"] = None

    def materialize(self):
        if self.result is None:
            kw = self.kwargs
            if self.z_bf16 is not None:
                kw = dict(kw)
                kw["z_trunk"] = self.z_bf16.float()
            with torch.no_grad(), _seed_context(self.seed), torch.autocast(
                "cuda", enabled=self.autocast[0], dtype=self.autocast[1]
            ):
                self.result = self.fn(*self.args, **kw)
            self.fn = self.args = self.kwargs = self.z_bf16 = None
        return self.result


class LazyOutput(dict):
    __slots__ = ("_lazy", "_stats")

    def __init__(self, base: dict, deferred: _Deferred, stats: dict):
        super().__init__(base)
        self._lazy = deferred
        self._stats = stats

    def _materialize(self):
        d = self._lazy
        if d is not None:
            out = d.materialize()
            dict.__setitem__(self, KEY, out[KEY])
            self._lazy = None
            self._stats["materialized"] += 1

    def lazy_state(self) -> str:
        return "deferred" if self._lazy is not None else "materialized"

    def __getitem__(self, k):
        if k == KEY:
            self._materialize()
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if k == KEY:
            self._materialize()
        return dict.get(self, k, default)

    def pop(self, k, *d):
        if k == KEY:
            self._materialize()
        return dict.pop(self, k, *d)

    def setdefault(self, k, default=None):
        if k == KEY:
            self._materialize()
        return dict.setdefault(self, k, default)

    def __iter__(self):  # Overridden so that dict(...), update() and ** unpacking go through __getitem__.
        return dict.__iter__(self)

    def keys(self):
        return dict.keys(self)

    def values(self):
        self._materialize()
        return dict.values(self)

    def items(self):
        self._materialize()
        return dict.items(self)

    def copy(self):
        self._materialize()
        return dict(self)

    def __reduce__(self):
        self._materialize()
        return (dict, (dict(self),))

    def __repr__(self):
        self._materialize()
        return dict.__repr__(self)

    def __eq__(self, other):
        self._materialize()
        return dict.__eq__(self, other)

    __hash__ = None


class _Placeholder:
    """Placeholder returned by the sampler while sampling is deferred."""


def _forward(model, orig_forward, *args, **kw):
    seed = kw.get("seed")
    if seed is None:  # Unseeded calls use the global RNG, so run them eagerly.
        model._els_stats["eager"] += 1
        return orig_forward(*args, **kw)
    head = model.structure_head
    stock_sample = head.sample
    slot = {}

    def sample(*a, **k):
        if model.confidence_head is not None:  # The confidence head reads the coordinates inside forward.
            model._els_stats["eager"] += 1
            return stock_sample(*a, **k)
        slot["d"] = _Deferred(
            stock_sample, a, k, seed, (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        )
        return {KEY: _Placeholder()}

    had = "sample" in vars(head)
    head.sample = sample
    try:
        out = orig_forward(*args, **kw)
    finally:
        if had:
            head.sample = stock_sample
        else:
            del head.sample
    d = slot.get("d")
    if d is None:
        return out
    if not isinstance(out, dict) or not isinstance(dict.get(out, KEY), _Placeholder):
        raise RuntimeError(
            "ef2_lazy_structure: the model's forward did not return the sampler's output as 'sample_atom_coords', so "
            "its code may have changed. Add ef2_lazy_structure to MODEL_OPT_LEVERS_OFF"
        )
    model._els_stats["deferred"] += 1
    return LazyOutput(out, d, model._els_stats)


def enable(model) -> None:
    if hasattr(model, "_els_orig_forward"):
        return
    if not hasattr(model, "structure_head") or not hasattr(model.structure_head, "sample"):
        raise RuntimeError("ef2_lazy_structure: model has no structure_head.sample")
    orig = model.forward
    model._els_orig_forward = orig
    model._els_stats = dict(deferred=0, materialized=0, eager=0)
    model._els_wrapper = types.MethodType(lambda self, *a, **kw: _forward(self, orig, *a, **kw), model)
    model.forward = model._els_wrapper


def disable(model) -> None:
    """Restore the original forward.

    Any forward wrapper added after this one must be removed first.
    """
    if hasattr(model, "_els_orig_forward"):
        if vars(model).get("forward") is not model._els_wrapper:
            raise RuntimeError(
                'ef2_lazy_structure.disable: another optimization wrapped model.forward after '
                'enable(). Disable that one first'
            )
        model.forward = model._els_orig_forward
        del model._els_orig_forward, model._els_wrapper


def stats(model) -> dict:
    return dict(getattr(model, "_els_stats", {}))
