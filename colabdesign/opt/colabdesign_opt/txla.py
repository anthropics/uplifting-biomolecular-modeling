"""Triangle attention using opt_core's forward-only XLA-FFI kernels.

Requires the `triatt` optimization, which still handles calls under jax.grad and calls that are too
small or unsupported. Results can differ slightly from using `triatt` alone.
"""

from __future__ import annotations

import atexit
import functools
import os
from typing import Callable, Dict, Optional, Tuple

from opt_core import report as _core_report
from opt_core.counters import Ledger
from opt_core.kernels import pallas_attn_serve as F1

from .names import TAG
from .lowercache import _say_once
from .report import status

LEVER = "txla"
NUMERICS = "precision"
REQUIRES = "triatt"
IMPL_WORD = "auto"  # Let the kernel library pick the kernel for each call.
LAYOUT = "BNHSD"  # Inputs are already heads-major, so no transpose is needed.
PRECISION = "bf16"
MIN_SEQ = 16  # Must match MIN_SEQ in triatt_attn.
MIN_HEAD_DIM = 16  # Must match MIN_HEAD_DIM in triatt_attn.
PAD_HEAD_DIM_BELOW_MIN = True  # Must match the head-dim padding rule in triatt_lever.install.
SMALL_CALL = "small_call"
REFUSED = "refused"
NEEDS_TRIATT = "needs_triatt"
TX_UNAVAILABLE = "tx_unavailable"


class NeedsTriatt(RuntimeError):
    """Raised when `triatt` is not installed on colabdesign's model modules."""


class TxUnavailable(RuntimeError):
    """Raised when `opt_core.kernels.triattn_xla` or its launcher fails to load."""


EXPECTED_FALLBACKS = (SMALL_CALL, REFUSED)
REFUSALS = (NeedsTriatt, TxUnavailable)
ATTENTION_FWD_KERNELS = ()
MARKER = "_colabdesign_opt_txla"
LEDGER: Optional[Ledger] = None
_STATE: Dict[str, object] = {
    "skipped": None,
    "installed_on": None,
    "op": None,
    "tri_op": None,
    "proj_restacked": 0,
    "cc": None,
    "vjp_traced": 0,
    "vmap_traced": 0,
    "refusals": {},
    "refused_shapes": {},
    "rows_seen": {},
    "exit_registered": False,
    "atexit": False,
}


def core_version() -> str:
    try:
        import opt_core  # noqa: WPS433

        return str(getattr(opt_core, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


def impl_word() -> str:
    return f"triattn_xla@{core_version()}"


def tx_version() -> str:
    try:
        from opt_core.kernels import triattn_xla as TX  # noqa: WPS433

        return str(getattr(TX, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return "unavailable"


def _ledger() -> Ledger:
    global LEDGER
    if LEDGER is None:
        LEDGER = Ledger(LEVER, impl=impl_word(), origin="core", expected=EXPECTED_FALLBACKS)
    return LEDGER


def route(n_queries: int, n_keys: int, head_dim_q: int, head_dim_v: int) -> str:
    """Return `small_call` if a sequence length or head dim is too small, else `bridge`."""
    if (
        int(n_queries) < MIN_SEQ
        or int(n_keys) < MIN_SEQ
        or int(head_dim_q) < MIN_HEAD_DIM
        or int(head_dim_v) < MIN_HEAD_DIM
    ):
        return SMALL_CALL
    return "bridge"


def _cc() -> str:
    if _STATE["cc"] is None:
        from opt_core.kernels import triattn_xla as TX  # noqa: WPS433

        _STATE["cc"] = TX.compute_capability()
    return str(_STATE["cc"])


def select_row(
    TX, cc: str, dtype, D: int, Sq: int, Sk: int, B: int, H: int, bias_dtype, has_mask: bool, impl: str = IMPL_WORD
) -> str:
    """Return the name of the kernel to use, or raise TX.Refused."""
    r, _cell = TX.select(cc, dtype, D, Sq, N=B, H=H, B=1, has_mask=has_mask, impl=impl, bias_dtype=bias_dtype, SK=Sk)
    return r


def make_op(tri_op: Callable, impl: str = IMPL_WORD) -> Callable:
    """Build an attention op that runs the XLA-FFI kernel where it can, else `tri_op`."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    from opt_core.kernels import triattn_xla as TX  # noqa: WPS433

    led = _ledger()

    faces: Dict[Tuple[str, str], Callable] = {}

    def _face(w0: str, w1: str) -> Callable:
        if (w0, w1) in faces:
            return faces[(w0, w1)]

        def _face_plain(qq, k, v, bias, key_mask):
            free = lambda: TX.triangle_attention(qq, k, v, bias, None, 1.0, impl=w0, layout=LAYOUT)  # noqa: E731
            masked = lambda: TX.triangle_attention(
                qq, k, v, bias, key_mask.astype(jnp.uint8), 1.0, impl=w1, layout=LAYOUT
            )  # noqa: E731
            return jax.lax.cond(jnp.all(key_mask), free, masked)

        face = jax.custom_batching.custom_vmap(_face_plain)  # Under vmap, run the kernel one slice at a time.

        @face.def_vmap
        def _face_vmap(axis_size, in_batched, qq, k, v, bias, key_mask):
            _STATE["vmap_traced"] = int(_STATE["vmap_traced"]) + 1
            args = (qq, k, v, bias, key_mask)
            idx = [i for i, b in enumerate(in_batched) if b]

            def body(ms):
                full = list(args)
                for i, m in zip(idx, ms):
                    full[i] = m
                return _face_plain(*full)

            return jax.lax.map(body, [args[i] for i in idx]), True

        faces[(w0, w1)] = face
        return face

    def _primal(q, k, v, bias, key_mask, scale):
        B, H, Sq, D = (int(x) for x in q.shape)
        Sk = int(k.shape[2])
        key = F1.shape_key(q)
        cc = _cc()
        try:
            r0 = select_row(TX, cc, q.dtype, D, Sq, Sk, B, H, bias.dtype, False, impl)
            r1 = select_row(TX, cc, q.dtype, D, Sq, Sk, B, H, bias.dtype, True, impl)
            # Scale and round q first, as upstream does, then call the kernel with scale 1.0.
            qq = (q.astype(jnp.float32) * float(scale)).astype(q.dtype)
            out = _face(r0, r1)(qq, k, v, bias, key_mask)
        except TX.Refused as e:
            led.fallback(REFUSED)
            _STATE["refused_shapes"][key] = int(_STATE["refused_shapes"].get(key, 0)) + 1
            _STATE["refusals"][key] = str(e)[:400]
            _say_once(
                "WARNING: txla could not run some attention calls, so they use slower code. Set "
                "MODEL_OPT_VERBOSE=1 for details."
            )
            return None
        led.serve(key)
        for r in {r0, r1}:
            _STATE["rows_seen"][r] = int(_STATE["rows_seen"].get(r, 0)) + 1
        return out

    @functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
    def bridged(q, k, v, bias, key_mask, scale):
        out = _primal(q, k, v, bias, key_mask, scale)
        return tri_op(q, k, v, bias, key_mask, scale) if out is None else out

    def _fwd(q, k, v, bias, key_mask, scale):
        _STATE["vjp_traced"] = int(_STATE["vjp_traced"]) + 1
        out, vjp_fn = jax.vjp(lambda q_, k_, v_, b_: tri_op(q_, k_, v_, b_, key_mask, scale), q, k, v, bias)
        return out, vjp_fn

    def _bwd(scale, vjp_fn, do):
        dq, dk, dv, db = vjp_fn(do)
        return dq, dk, dv, db, None

    bridged.defvjp(_fwd, _bwd)

    def op(q, k, v, bias, key_mask, scale):
        why = route(q.shape[2], k.shape[2], q.shape[-1], v.shape[-1])
        if why != "bridge":
            led.fallback(why)
            return tri_op(q, k, v, bias, key_mask, scale)
        return bridged(q, k, v, bias, key_mask, float(scale))

    op.__name__ = "txla_bridged_attention"
    op.__qualname__ = "txla_bridged_attention"
    setattr(op, MARKER, True)
    op.tri_op = tri_op
    op.knobs = dict(getattr(tri_op, "knobs", {}) or {})
    op.impl = impl
    return op


def _modules_pkg():
    from colabdesign.af.alphafold.model import modules as CDM  # noqa: WPS433

    return CDM


def triatt_record(modules_pkg=None) -> Optional[dict]:
    from .kernels import triatt_lever as TL  # noqa: WPS433

    m = modules_pkg if modules_pkg is not None else _modules_pkg()
    rec = F1._ENABLED.get(id(m))
    if rec is None or TL.LEDGER is None or rec.get("ledger") is not TL.LEDGER:
        return None
    A = getattr(m, "Attention", None)
    if A is None or not getattr(A, TL.MARKER, False):
        return None
    return rec


def _register_exit() -> None:
    if _STATE["exit_registered"] or _STATE["atexit"]:
        return
    try:
        from . import registry  # noqa: WPS433

        if LEVER in registry.LEVERS:
            from .kernels import register_exit_line  # noqa: WPS433

            register_exit_line(LEVER, exit_line)
            _STATE["exit_registered"] = True
            return
    except (ImportError, ValueError):
        pass
    atexit.register(lambda: status(exit_line()))
    _STATE["atexit"] = True


def install() -> dict:
    """Patch colabdesign's Attention to use the XLA-FFI attention op.

    Call before any model function is traced.
    """
    _ledger()
    if installed():
        return info()
    CDM = _modules_pkg()
    rec = triatt_record(CDM)
    tri_op = rec.get("op") if rec is not None else None
    if tri_op is None:
        _STATE["skipped"] = NEEDS_TRIATT
        raise NeedsTriatt("it needs triatt, which is off")
    try:
        from opt_core.kernels.triattn_xla import _launch  # noqa: WPS433

        _launch.load()  # Every kernel needs the launcher, so load it up front.
    except Exception as e:  # noqa: BLE001
        _STATE["skipped"] = TX_UNAVAILABLE
        raise TxUnavailable(f"{type(e).__name__}: {e}") from e
    from .kernels import proj_attn as PJ, triatt_lever as TL  # noqa: WPS433

    _register_exit()
    op = make_op(tri_op, IMPL_WORD)
    proj_on = bool(PJ.installed())
    F1.disable([CDM])
    F1.enable(
        [CDM],
        ledger=TL.LEDGER,
        all_calls=(TL.SCOPE == "all_calls"),
        op=op,
        pad_head_dim_below_min=PAD_HEAD_DIM_BELOW_MIN,
        min_keys=TL.MIN_KEYS,
    )
    if proj_on:
        PJ.install()  # Reinstall `proj_attn` on top of the new Attention class.
    _STATE.update({"skipped": None, "installed_on": CDM, "op": op, "tri_op": tri_op, "proj_restacked": int(proj_on)})
    return info()


def uninstall() -> bool:
    """Restore `triatt`'s op and return True if anything changed.

    Re-trace model functions afterwards.
    """
    import sys

    CDM = sys.modules.get("colabdesign.af.alphafold.model.modules")
    if CDM is None or not installed():
        _STATE["installed_on"] = None
        return False
    from .kernels import proj_attn as PJ, triatt_lever as TL  # noqa: WPS433

    proj_on = bool(PJ.installed())
    F1.disable([CDM])
    F1.enable(
        [CDM],
        ledger=TL.LEDGER,
        all_calls=(TL.SCOPE == "all_calls"),
        op=_STATE.get("tri_op"),
        pad_head_dim_below_min=PAD_HEAD_DIM_BELOW_MIN,
        min_keys=TL.MIN_KEYS,
    )
    if proj_on:
        PJ.install()
    _STATE["installed_on"] = None
    return True


def installed() -> bool:
    import sys

    CDM = sys.modules.get("colabdesign.af.alphafold.model.modules")
    if CDM is None:
        return False
    try:
        rec = triatt_record(CDM)
    except Exception:  # noqa: BLE001
        return False
    return bool(rec is not None and getattr(rec.get("op"), MARKER, False))


def tx_rows() -> Dict[str, int]:
    try:
        from opt_core.kernels import triattn_xla as TX  # noqa: WPS433

        counts = dict((TX.report() or {}).get("counts") or {})
    except Exception:  # noqa: BLE001
        try:
            from opt_core.kernels import triattn_xla as TX  # noqa: WPS433

            counts = dict(getattr(TX, "COUNTS", {}) or {})
        except Exception:  # noqa: BLE001
            return {}
    return {k: int(v) for k, v in counts.items() if k != "refused" and int(v) > 0}


def _token(text: str) -> str:
    import re  # noqa: WPS433

    return re.sub(r"\s+", "_", str(text).strip()).replace("=", ":") or "none"


def _csv(d: Dict[str, int]) -> str:
    return ",".join(f"{k}:{int(v)}" for k, v in sorted(d.items())) if d else "none"


def _words() -> dict:
    led = _ledger()
    return {
        "rows": _csv(tx_rows()),
        "served_fn": int(led.served),
        "served_grad": 0,
        "vjp_traced": int(_STATE["vjp_traced"]),
        "vmap": int(_STATE["vmap_traced"]),
        "refused": _csv(_STATE["refused_shapes"]),
        "layout": LAYOUT,
        "impl_word": IMPL_WORD,
        "requires": REQUIRES,
        "grad": REQUIRES,
        "proj_restacked": int(_STATE["proj_restacked"]),
        "numerics": NUMERICS,
        "precision": PRECISION,
        "cc": str(_STATE["cc"]) if _STATE["cc"] is not None else "unread",
        "tx": tx_version(),
        "source": "exit",
        "pid": os.getpid(),
    }


def off_line(reason: str) -> str:
    return _core_report.lever_line(
        TAG, LEVER, "off", reason=reason, impl="triattn_xla", origin="core", requires=REQUIRES, numerics=NUMERICS
    )


def exit_line() -> str:
    if LEDGER is None:
        return off_line("not_installed")
    if _STATE["skipped"]:
        return LEDGER.line(TAG, "skipped", "cannot_run", detail=_token(f"{_STATE['skipped']}"), **_words())
    if not installed() and _STATE["installed_on"] is None:
        return LEDGER.line(TAG, "skipped", "not_installed", **_words())
    return LEDGER.line(TAG, None, None, **_words())


def lever_line(state: Optional[str] = None, reason: Optional[str] = None) -> str:
    return _ledger().line(TAG, state if state is not None else ("on" if installed() else "off"), reason, **_words())


def info() -> dict:
    return {
        "lever": LEVER,
        "impl": impl_word(),
        "origin": "core",
        "numerics": NUMERICS,
        "requires": REQUIRES,
        "layout": LAYOUT,
        "impl_word": IMPL_WORD,
        "installed": installed(),
        "skipped": _STATE["skipped"],
        "proj_restacked": int(_STATE["proj_restacked"]),
        "expected_fallbacks": list(EXPECTED_FALLBACKS),
        "tx": tx_version(),
    }


def evidence() -> dict:
    if LEDGER is None:
        return {}
    g = LEDGER.gate(require_served=False)
    return {
        **LEDGER.fields(),
        **_words(),
        "skipped": _STATE["skipped"],
        "refusal_texts": dict(_STATE["refusals"]),
        "rows_selected": dict(_STATE["rows_seen"]),
        "gate_ok": bool(g.ok),
        "gate_reason": g.reason,
    }


def reset_for_tests() -> None:
    global LEDGER
    LEDGER = None
    _STATE.update(
        {
            "skipped": None,
            "installed_on": None,
            "op": None,
            "tri_op": None,
            "proj_restacked": 0,
            "cc": None,
            "vjp_traced": 0,
            "vmap_traced": 0,
            "refusals": {},
            "refused_shapes": {},
            "rows_seen": {},
        }
    )
