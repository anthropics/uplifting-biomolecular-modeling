"""Use the opt_core transition kernel for OpenFold3's SwiGLU transitions in mode `exact`.

Like upstream's LigerSiLUMulFunction(linear_a(x), linear_b(x)), the kernel computes the activation
as silu(fp32 a) * fp32 b rounded once. It runs only where it is bit-identical to upstream, and other
calls fall back.

Enabled by OPENFOLD3_OPT_TRANSITION_EXACT=1. Log lines start with `[openfold3-opt/transition_exact]`.
"""

import atexit
import importlib
import os
import sys

from .. import of3_transition as _t

ENV = "OPENFOLD3_OPT_TRANSITION_EXACT"
PREFIX = _t.PREFIX
M_TRANSITION = "openfold3.core.model.layers.transition"
VALUES = ("1",)
STATE = _t.STATE


def requested(environ=None) -> bool:
    v = ((os.environ if environ is None else environ).get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return bool(STATE.get("installed")) and STATE.get("state") == "on"


def census_line() -> str:
    body = (
        _t.census()
        if STATE.get("installed") and STATE.get("state") == "on"
        else f" reason={STATE.get('reason') or 'not_installed'}"
    )
    return f"{PREFIX} LEVER name=transition_exact state={STATE.get('state', 'off')}{body}"


def install(environ=None) -> dict:
    if STATE.get("installed") or STATE.get("state") == "refused" or not requested(environ):
        return STATE
    env = os.environ if environ is None else environ
    pair = [w for w in (env.get("OPENFOLD3_OPT_PAIR") or "").split(":") if w]
    if "pair_transition" in pair:  # The fused `pair_transition` optimization also replaces SwiGLUTransition.
        STATE.update(installed=True, state="refused", reason="pair_transition_routes")
        sys.stderr.write(
            f"{PREFIX} Skipping transition_exact: OPENFOLD3_OPT_PAIR includes pair_transition. Falling back to the "
            "fused SwiGLUTransition from fast mode.\n"
        )
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    mod = sys.modules.get(M_TRANSITION) or importlib.import_module(M_TRANSITION)
    _t.install(mod)
    if STATE.get("state") == "refused":
        STATE["installed"] = True
    atexit.register(
        lambda: (
            any(k.startswith("exact:import") for k in STATE["reasons"]) or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        )
        and sys.stderr.write(census_line() + "\n")
    )
    return STATE
