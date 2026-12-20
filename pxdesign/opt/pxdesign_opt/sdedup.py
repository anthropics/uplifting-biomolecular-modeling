"""Deduplicates the single conditioning of DiffusionConditioning.forward across samples.

All samples share a step's noise level, so the conditioning is computed once and broadcast. Results
are close to upstream's but not bit-identical.
"""

from __future__ import annotations

import inspect
import sys

from . import host

NAME = "sdedup"
STRATEGY = "F7.row_dedup"
IMPL = "opt_core.capture.hoist.RowDedup"
KLASS = "tolerance"
# apply() looks for this call in the source of hoist._f_forward_hoisted.
HOOK_TOKEN = "_fuse._cond_forward_single_dedup("
SAMPLE_DIM_IN, SAMPLE_DIM_OUT = -1, -3
_STATE = {"on": False, "dedup": None}


def dedup():
    if _STATE["dedup"] is None:
        from opt_core.capture.hoist import RowDedup

        _STATE["dedup"] = RowDedup(NAME, klass=KLASS, verify_every=0, strict=True, materialize=False)
    return _STATE["dedup"]


def state() -> dict:
    return {"sdedup": bool(_STATE["on"])}


def _single_path(cond, single_base, inplace_safe: bool):
    """Return DiffusionConditioning.forward's single path as a function of the noise level.

    Starts from the step-invariant `single_base` and follows protenix/model/modules/diffusion.py.
    """
    import torch

    def fn(t_hat_noise_level):
        noise_n = cond.fourier_embedding(t_hat_noise_level=torch.log(input=t_hat_noise_level / cond.sigma_data) / 4).to(
            single_base.dtype
        )
        single_s = single_base.unsqueeze(dim=-3) + cond.linear_no_bias_n(cond.layernorm_n(noise_n)).unsqueeze(dim=-2)
        if inplace_safe:
            single_s += cond.transition_s1(single_s)
            single_s += cond.transition_s2(single_s)
        else:
            single_s = single_s + cond.transition_s1(single_s)
            single_s = single_s + cond.transition_s2(single_s)
        return single_s

    return fn


def _cond_forward_single_dedup(cond, t_hat_noise_level, s_inputs, s_trunk, inplace_safe, single_base=None):
    """Return the single conditioning, or None if disabled or `single_base` is None."""
    if single_base is None or not _STATE["on"]:
        return None
    D = dedup()
    before = D.stats()
    y = D.apply(_single_path(cond, single_base, inplace_safe), t_hat_noise_level, SAMPLE_DIM_IN, out_dim=SAMPLE_DIM_OUT)
    after = D.stats()
    one_row = any(int(after.get(k) or 0) != int(before.get(k) or 0) for k in ("served", "single"))
    if not one_row:
        return y
    return y.narrow(SAMPLE_DIM_OUT, 0, 1)


def apply(hoist_mod=None) -> dict:
    """Bind this module as `pxd_hoisting.fuse` and enable the dedup hook."""
    import pxd_hoisting

    me = sys.modules[__name__]
    other = getattr(pxd_hoisting, "fuse", None)
    if other is not None and other is not me:
        return {"hook": False, "reason": f"pxd_hoisting.fuse is already set to {getattr(other, '__name__', other)!r}"}
    hoist_mod = hoist_mod or sys.modules.get("pxd_hoisting.hoist")
    try:
        consulted = HOOK_TOKEN in inspect.getsource(hoist_mod._f_forward_hoisted)
    except Exception:  # noqa: BLE001
        consulted = False
    if not consulted:
        return {"hook": False, "reason": "hoist._f_forward_hoisted does not call pxd_hoisting.fuse"}
    pxd_hoisting.fuse = me
    sys.modules.setdefault("pxd_hoisting.fuse", me)
    dedup()
    _STATE["on"] = True
    return {"hook": True, "class": KLASS}


def stats() -> dict:
    D = _STATE["dedup"]
    return dict(D.stats()) if D is not None else {}


def gate() -> list:
    D = _STATE["dedup"]
    if not _STATE["on"] or D is None:
        return []
    st = D.stats()
    dedupable = int(st.get("calls") or 0) - int(st.get("single") or 0) - int(st.get("bypassed") or 0)
    served = dedupable > 0 and "sampler" not in host._LOST  # A restarted task may have failed inside its first call.
    return list(D.gate(expect_fallback=(), max_fallback=0, require_served=served))


def lever_line(tag: str, planned: bool) -> str:
    from opt_core import report as _core

    D = _STATE["dedup"]
    if planned and _STATE["on"] and D is not None:
        return D.evidence_line(tag, name=NAME, strategy=STRATEGY)
    if planned:
        return _core.lever_line(tag, NAME, "skipped", reason="not_applied", impl=IMPL, origin="core", strategy=STRATEGY)
    return _core.lever_line(tag, NAME, "off", impl=IMPL, origin="core", strategy=STRATEGY)


def reset_for_tests() -> None:
    _STATE.update(on=False, dedup=None)
    mod = sys.modules.get("pxd_hoisting")
    if mod is not None and getattr(mod, "fuse", None) is sys.modules.get(__name__):
        delattr(mod, "fuse")
    sys.modules.pop("pxd_hoisting.fuse", None)
