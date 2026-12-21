"""Numerics policy for each mode: upstream's fp32 matmuls or TF32.

Modes `off` and `exact` leave the precision settings unchanged.
"""

from __future__ import annotations

import os
import threading

from typing import Optional

from opt_core.precision import policy as _policy

from .host import _ALONE, _rebind

Policy = _policy.Policy
STOCK = Policy(
    "stock", matmul="highest", note="float32 sampling with PyTorch's default matmul precision, as in the original code"
)
TF32 = Policy(
    "tf32",
    matmul="high",
    cudnn_tf32=True,
    note="float32 matmuls run as TF32 tensor-core products with float32 accumulation",
)
LEVER = "tf32"
IMPL = "opt_core.precision.policy"
STRATEGY = "F4.tf32_matmul"


def policy_of(mode: str, package_levers=None) -> Policy:
    """Return the TF32 policy if `tf32` is enabled, else upstream's policy."""
    from .modes import KIT_MODES, check_mode

    levers = KIT_MODES[check_mode(mode)].package_levers if package_levers is None else package_levers
    return TF32 if LEVER in levers else STOCK


def exit_check(planned: Policy, torch=None) -> dict:
    """Compare the live precision settings at exit with the planned policy."""
    try:
        mm = _policy.mismatches(planned, torch=torch)
        live = _policy.live(torch=torch)
    except Exception as e:  # noqa: BLE001
        # Some torch versions lack the precision getters, so report the settings as unreadable.
        return {"precision_planned": planned.name, "precision_ok": None, "precision_unreadable": type(e).__name__}
    return {
        "precision_planned": planned.name,
        "precision_live": _live_word(live),
        "precision_ok": 0 if mm else 1,
        **({"precision_mismatch": ",".join(f"{k}:{v[0]}!={v[1]}" for k, v in sorted(mm.items()))} if mm else {}),
    }


def exit_problems(check: dict) -> list:
    """List problems when TF32 was planned but the live settings differ or are unreadable at exit."""
    if check.get("precision_planned") != TF32.name or check.get("precision_ok") == 1:
        return []
    if check.get("precision_ok") is None:
        return [
            (
                "precision: tf32 was requested, but the PyTorch precision settings could not be read "
                f"({check.get('precision_unreadable')}). Use --mode exact to run without it"
            )
        ]
    return [
        (
            f"precision: tf32 was requested, but the PyTorch precision settings are {check.get('precision_live')} "
            f"({check.get('precision_mismatch')}). Use --mode exact to run without it"
        )
    ]


def override_words(environ=None) -> str:
    environ = os.environ if environ is None else environ
    return ",".join(f"{h}={environ.get(h, '')}" for h in _policy.tf32_override_env(environ))


def attest(torch=None) -> dict:
    """Check the live precision settings against upstream's policy without changing them."""
    try:
        mm = _policy.mismatches(STOCK, torch=torch)
        live = _policy.live(torch=torch)
    except Exception as e:  # noqa: BLE001
        return {"precision_policy": STOCK.name, "precision_attested": None, "precision_unreadable": type(e).__name__}
    return {
        "precision_policy": STOCK.name,
        "precision_attested": 0 if mm else 1,
        "precision_live": _live_word(live),
        **({"precision_mismatch": ",".join(f"{k}:{v[0]}!={v[1]}" for k, v in sorted(mm.items()))} if mm else {}),
    }


def apply_tf32(_hoist=None, torch=None) -> dict:
    own, rec = _as_now(torch), _policy.apply(TF32, torch=torch)
    mm = _policy.mismatches(TF32, torch=torch)
    # Outside the `design` and `pxdesign infer` commands, restore the prior settings so TF32 is not left on.
    if not _ALONE:
        _policy.apply(own, torch=torch)
    return {
        "policy": TF32.name,
        "matmul": TF32.matmul,
        "cudnn_tf32": TF32.cudnn_tf32,
        "live": rec.get("live") or _live_word(_policy.live(torch=torch)),
        "changed": ",".join(rec.get("changed") or []) or "none",
        "applied": not mm,
        **({"mismatch": ",".join(f"{k}:{v[0]}!={v[1]}" for k, v in sorted(mm.items()))} if mm else {}),
    }


_OPEN, _LOCK = [], threading.Lock()


def _as_now(torch=None) -> Policy:
    live = _policy.live(torch=torch)
    return Policy("own", matmul=live["matmul"], cudnn_tf32=live["cudnn_tf32"])


def _in_tf32(stock, *args, **kwargs):
    """Call `stock` with TF32 enabled.

    The prior settings are restored once all nested and concurrent calls have exited. Nested calls
    do not reapply TF32, so inner code can turn it off.
    """
    with _LOCK:
        _OPEN.append(_as_now())
        if len(_OPEN) == 1:
            _policy.apply(TF32)
    try:
        return stock(*args, **kwargs)
    finally:
        with _LOCK:
            own = _OPEN.pop()
            if not _OPEN:
                _policy.apply(own)


def _embed(stock, model, *args, **kwargs):
    """Run the condition embedder under TF32 unless user code has replaced or modified it."""
    from .guard import changed, wrapped

    own = (
        wrapped(stock)
        or not hasattr(embedder := model.design_condition_embedder, "modules")
        or changed([*embedder.modules()])
    )
    return stock(model, *args, **kwargs) if own else _in_tf32(stock, model, *args, **kwargs)


def within_the_model() -> None:
    """Enable TF32 only while the design model runs.

    Call this after the other optimizations are installed and before guard.apply().
    """
    import pxdesign.model.pxdesign as P

    _rebind(P.ProtenixDesign, "get_condition_embedding", LEVER, _embed)
    _rebind(P, "sample_diffusion", LEVER, _in_tf32)


def keep_positions(model) -> None:
    """Keep the atom-position projection out of TF32, which would distort bond geometry."""
    import torch

    net = getattr(model, "diffusion_module", model)
    # Use float64 so this matmul does not run in TF32.
    net.atom_attention_encoder.linear_no_bias_r.precision = torch.float64


def _live_word(live: dict) -> str:
    return "/".join(str(live.get(k)) for k in ("matmul", "matmul_tf32", "cudnn_tf32") if k in live) or "unknown"


def lever_line(tag: str, fields: Optional[dict], planned: bool) -> str:
    from opt_core import report as _core

    f = dict(fields or {})
    if planned and f.get("applied"):
        try:
            live = _live_word(_policy.live())
        except Exception:  # noqa: BLE001
            live = "unreadable"
        return _core.lever_line(
            tag,
            LEVER,
            "on",
            impl=IMPL,
            origin="core",
            strategy=STRATEGY,
            policy=TF32.name,
            matmul=TF32.matmul,
            cudnn_tf32=TF32.cudnn_tf32,
            live=live,
        )
    if planned:
        return _core.lever_line(
            tag,
            LEVER,
            "skipped",
            reason=(f.get("mismatch") or "not_applied").replace(" ", ""),
            impl=IMPL,
            origin="core",
            strategy=STRATEGY,
        )
    return _core.lever_line(tag, LEVER, "off", impl=IMPL, origin="core", strategy=STRATEGY)
