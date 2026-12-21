"""Route OpenFold3's cuEquivariance triangle attention through `opt_core.kernels.triattn`.

Output is bit-identical with or without this optimization. Enabled by OPENFOLD3_OPT_TRIATT_EXACT=1.
Kernel fallbacks are logged under `[openfold3-opt/triattn]`.
"""

import atexit
import os
import sys

from .. import of3_triattn as _t

ENV = "OPENFOLD3_OPT_TRIATT_EXACT"
PREFIX = "[openfold3-opt/triatt_exact]"
M_ATT = "openfold3.core.model.primitives.attention"
VALUES = ("1",)
STATE = _t.EXACT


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
    r = STATE.get("router")
    body = r.fields() if r is not None else f"reason={STATE.get('reason') or 'not_installed'}"
    return f"{PREFIX} LEVER name=triatt_exact state={STATE.get('state', 'off')} {body}"


def install(environ=None) -> dict:
    if STATE.get("installed") or not requested(environ):
        return STATE
    env = os.environ if environ is None else environ
    # Skip when OF3T_TRIATT is set, so only one optimization handles triangle attention.
    if (env.get("OF3T_TRIATT") or "").strip():
        STATE.update(installed=True, state="refused", reason="of3t_triatt_routes")
        sys.stderr.write(
            f"{PREFIX} Skipping triatt_exact: OF3T_TRIATT={env.get('OF3T_TRIATT')} is set. Falling back to the "
            "trunk_kernels optimization for TriangleAttention.\n"
        )
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    _t.install_exact(M_ATT, word="exact", tag="triatt_exact")
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
