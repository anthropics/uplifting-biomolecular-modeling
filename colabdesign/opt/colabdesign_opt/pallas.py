"""Pallas flash-attention kernel from opt_core for ColabDesign's AlphaFold attention."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import sys
from typing import Optional

from opt_core import report as _core_report
from opt_core.kernels import pallas_attn_serve as F1

from .kernels import provider
from .names import LEVER_PALLAS, TAG

# Expected per-call fallbacks to upstream attention.
EXPECTED_FALLBACKS = (
    F1.HEAD_DIM_LT_16,
    F1.NO_PAIR_BIAS,
    F1.KEY_DIM_NE_VALUE_DIM,
    F1.BIAS_FORM,
    F1.BELOW_KEYS_RULE,
    F1.BELOW_SIZE_RULE,
)
ATTENTION_FWD_KERNELS = ("af2_flash_fwd",)
SCOPE = "all_calls"
LEDGER: Optional[F1.Ledger] = None
MARKER = "_opt_core_pallas_attn"
REFUSALS = (F1.Refusal, provider.ProviderRefusal)
NUMERICS = "precision"
MASKS = ("seq_mask", "msa_mask", "extra_msa_mask", "template_mask", "template_all_atom_mask", "all_atom_mask")
# Dummy input that gives calls with soft masks their own JIT cache entry. Also the key of `_watched`'s flag.
SOFT_MASK = "_colabdesign_opt_soft_mask"
BY_STOCK = contextvars.ContextVar(SOFT_MASK, default=False)


def _traced(x) -> bool:
    return isinstance(x, sys.modules["jax"].core.Tracer)


def _any_soft(masks):
    return sum(((x > 0.9) & (x != 1)).any() for x in masks) > 0


def _has_soft_mask(inputs) -> bool:
    import numpy as np

    masks = map({**(inputs.get("batch") or {}), **inputs}.get, MASKS)
    return SOFT_MASK in inputs or _any_soft(np.asarray(x) for x in masks if x is not None and not _traced(x))


@contextlib.contextmanager
def _by_stock(inputs):
    from .lowercache import _say_once

    _say_once(
        "WARNING: a mask has values other than 0 and 1, so the original attention runs. It is slower "
        "and needs more GPU memory."
    )
    nested, inputs[SOFT_MASK], before = SOFT_MASK in inputs, None, BY_STOCK.set(True)
    try:
        yield
    finally:
        BY_STOCK.reset(before)
        if not nested:
            inputs.pop(SOFT_MASK, None)


def _watched(callback):
    """Wrap a pre-callback so that `aux` records whether it computed a soft mask."""

    def call(inputs, opt, aux, seq, key, params):
        given, before = dict(inputs=inputs, opt=opt, aux=aux, seq=seq, key=key, params=params), dict(inputs)
        callback(**{name: given.get(name) for name in inspect.signature(callback).parameters})
        if new := [inputs[n] for n in MASKS if _traced(inputs.get(n)) and inputs[n] is not before.get(n)]:
            aux[SOFT_MASK] = aux.get(SOFT_MASK, False) | _any_soft(new)

    return call


class _MaskCheck:
    """Run a program, whose third argument is the model's inputs, with upstream attention if a mask is soft.

    A soft mask computed in a callback is known only after a run, so that call runs twice.
    """

    def __init__(self, program, model=None):
        self._program, self._model = program, model

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_program"), name)

    def __getstate__(self):
        return vars(self)

    def __deepcopy__(self, memo):  # The program keeps using the original model's callbacks.
        return self

    def __call__(self, *arguments, **keywords):
        inputs = next(filter(None, (*arguments[2:3], *map(keywords.get, ("inputs", "feat", "batch")))), {})
        if not _has_soft_mask(inputs):
            result, soft = self._run(*arguments, **keywords)
            if _traced(soft) or not soft:
                return result
            del result
        with _by_stock(inputs):
            return self._program(*arguments, **keywords)

    def _run(self, *arguments, **keywords):
        if self._model is None:
            return self._program(*arguments, **keywords), False
        callbacks = self._model._callbacks["model"]
        pre, callbacks["pre"] = callbacks["pre"], [*map(_watched, callbacks["pre"])]
        try:
            result = self._program(*arguments, **keywords)
        finally:
            callbacks["pre"] = pre
        aux = (result[0] if isinstance(result[0], tuple) else result)[1]  # (loss, aux) or ((loss, aux), grad)
        return result, aux.pop(SOFT_MASK, False)


def leave_soft_masks_to_stock() -> None:
    """Use upstream attention when a mask has values above 0.9 other than 1.

    The optimized attention kernels read any mask value above 0.9 as 1. Call after the optimizations
    are installed.
    """
    attention = getattr(sys.modules.get("colabdesign.af.alphafold.model.modules"), "Attention", None)
    if not hasattr(attention, "_stock_cls"):
        return
    from colabdesign.af.alphafold.model.model import RunModel
    from colabdesign.af.design import _af_design
    from colabdesign.af.model import mk_af_model

    kernel, stock, recycle = attention.__call__, attention._stock_cls.__call__, _af_design._recycle
    get_model, init = mk_af_model._get_model, RunModel.__init__

    @functools.wraps(recycle)
    def _recycle(self, *arguments, **keywords):  # Also covers scripts that build or re-jit their own programs.
        with _by_stock(self._inputs) if _has_soft_mask(self._inputs) else contextlib.nullcontext():
            return recycle(self, *arguments, **keywords)

    @functools.wraps(get_model)
    def _get_model(self, *arguments, **keywords):
        programs = get_model(self, *arguments, **keywords)
        return {name: _MaskCheck(x, self) if name in ("fn", "grad_fn") else x for name, x in programs.items()}

    @functools.wraps(init)
    def __init__(self, *arguments, **keywords):
        init(self, *arguments, **keywords)
        self.apply, self.apply_fn = _MaskCheck(self.apply), _MaskCheck(self.apply_fn)

    _af_design._recycle, mk_af_model._get_model, RunModel.__init__ = _recycle, _get_model, __init__
    attention.__call__ = lambda *arguments, **keywords: (stock if BY_STOCK.get() else kernel)(*arguments, **keywords)


def off_line(reason: str) -> str:
    return _core_report.lever_line(TAG, F1.LEVER, "off", reason=reason, impl=F1.NAME, origin="core")


def exit_line() -> str:
    if LEDGER is None:
        return off_line("not_installed")
    if LEDGER.origin is None:
        LEDGER.origin = F1.kernel_origin()
    if LEDGER.impl in (None, F1.NAME):
        LEDGER.impl = F1.kernel_impl()
    return LEDGER.line(TAG, scope=SCOPE, source="exit")


def install() -> dict:
    """Enable the Pallas kernel for ColabDesign's `Attention` class.

    Call before the model function is traced.
    """
    global LEDGER
    facts = F1.require()
    provider.require_products(LEVER_PALLAS)
    from colabdesign.af.alphafold.model import modules as CDM

    if LEDGER is None:
        LEDGER = F1.ledger(min_tokens=0, expected=EXPECTED_FALLBACKS)
    F1.enable([CDM], ledger=LEDGER, all_calls=True)
    from .kernels import register_exit_line

    register_exit_line(LEVER_PALLAS, exit_line)
    return {
        "impl": F1.kernel_impl(),
        "origin": F1.kernel_origin(),
        "scope": SCOPE,
        "expected_fallbacks": list(EXPECTED_FALLBACKS),
        "jax": facts.get("jax") if isinstance(facts, dict) else None,
    }


def uninstall() -> None:
    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    if mods is not None:
        F1.disable([mods])


def installed() -> bool:
    """Return whether `Attention` is patched with this module's kernel and counters."""
    import sys

    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    A = getattr(mods, "Attention", None) if mods else None
    return bool(
        A is not None and getattr(A, MARKER, False) and LEDGER is not None and getattr(A, "_ledger", LEDGER) is LEDGER
    )


def evidence() -> dict:
    """Return the kernel's call and fallback counts and the result of `LEDGER.gate()`."""
    if LEDGER is None:
        return {}
    g = LEDGER.gate()
    return {**LEDGER.fields(), "scope": SCOPE, "gate_ok": bool(g.ok), "gate_reason": g.reason}
