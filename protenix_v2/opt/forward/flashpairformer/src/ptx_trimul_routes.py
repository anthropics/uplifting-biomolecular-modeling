"""Dispatch Protenix's c_z=256 triangle multiplications to the `opt_core` TriMul kernels.

`PTX_TRIMUL=exact` selects exact mode. `PTX_TRIMUL=tier` selects fast or big mode from PROTENIX_OPT.

MIN_TOKENS is 101 because cuEquivariance falls back to torch for 100 tokens or fewer.
"""

import os
import sys
import threading

TAG = "ptx_trimul_routes"
WORD_ENV = "PTX_TRIMUL"
MODE_ENV = "PROTENIX_OPT"
WORDS = {"exact": ("exact", "trimul_core_exact"), "tier": ("fast", "trimul_core")}
ARM_T_TIERS = ("fast", "big")
CHANNELS = 256
MIN_TOKENS = 101
STATE = {
    "word": "off",
    "bind": "none",
    "lever": None,
    "opt_core": None,
    "first": {},
    "passthrough": 0,
    "off_calls": 0,
    "lever_calls": 0,
    "smalln_exact_calls": 0,
}
_LEVER = None
_ATEXIT = False
_EXACT_LEVER = None  # Exact-mode handler for small inputs when `PTX_TRIMUL=tier`.
_LOCK = threading.Lock()


def _say(msg):
    print(f"[{TAG}] {msg}", flush=True)


def _tok(x) -> str:
    return "_".join(str(x).split()) or "-"


def tier_word(environ=None) -> str:
    """Return `big` if PROTENIX_OPT is `big`, else `fast`."""
    m = ((environ if environ is not None else os.environ).get(MODE_ENV, "") or "").strip().lower()
    return m if m in ARM_T_TIERS else "fast"


def weights_of(m):
    """Return the ten TriMul weight tensors that `opt_core.trimul` expects."""
    return dict(
        ln_in_w=m.layer_norm_in.weight,
        ln_in_b=m.layer_norm_in.bias,
        w_ag=m.linear_a_g.weight,
        w_ap=m.linear_a_p.weight,
        w_bg=m.linear_b_g.weight,
        w_bp=m.linear_b_p.weight,
        ln_out_w=m.layer_norm_out.weight,
        ln_out_b=m.layer_norm_out.bias,
        w_o=m.linear_z.weight,
        w_og=m.linear_g.weight,
    )


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _stock(op: str):
    import fpf

    return fpf.original(op)


def _trimul_args(
    z,
    mask=None,
    inplace_safe=False,
    _add_with_inplace=False,
    _inplace_chunk_size=256,
    triangle_multiplicative="torch",
    **rest,
):
    return z, mask, inplace_safe, _add_with_inplace, triangle_multiplicative, rest


def _direction(module, op=None) -> str:
    if op == "trimul_out":
        return "outgoing"
    if op == "trimul_in":
        return "incoming"
    return "outgoing" if bool(getattr(module, "_outgoing", True)) else "incoming"


def _serve(op, module, a, kw, which="word"):
    """Run one TriMul call with `opt_core`, or upstream's forward if unsupported."""
    direction = _direction(module, op)
    stock_op = op or ("trimul_out" if direction == "outgoing" else "trimul_in")

    def orig():
        return _stock(stock_op)(module, *a, **kw)

    lever = (_EXACT_LEVER or _LEVER) if which == "exact" else _LEVER
    if lever is None:
        STATE["off_calls"] += 1
        return orig()
    if which == "exact":
        STATE["smalln_exact_calls"] += 1
    try:
        z, mask, inplace_safe, add_inplace, tm, rest = _trimul_args(*a, **kw)
    except TypeError:  # Unknown call signature: use upstream's forward.
        STATE["passthrough"] += 1
        return orig()
    if rest or tm != "cuequivariance" or getattr(z, "dim", lambda: 0)() < 3 or int(z.shape[-1]) != CHANNELS:
        STATE["passthrough"] += 1
        return orig()
    from opt_core.kernels.trimul import call_precision

    # Use upstream, since under bfloat16 autocast some kernels would round float32 z.
    if str(z.dtype) == "torch.float32" and call_precision(z)[0] == "f32z_bf16":
        STATE["passthrough"] += 1
        return orig()
    from opt_core import trimul as T

    # Set `residual` when `inplace_safe` is True and `add_inplace` is set, since the library branch
    # returns z + update exactly then, else the bare update: the row fuses the same add.
    residual = bool(inplace_safe is True and add_inplace)
    call = T.Call(module, z, mask, direction, residual=residual, orig=orig)
    STATE["lever_calls"] += 1
    out = lever.serve(call)
    if direction not in STATE["first"] and not _capturing():
        with _LOCK:
            if direction not in STATE["first"]:
                try:
                    from opt_core.kernels import trimul as KT

                    sel = call.extra.get("trimul_selection")
                    desc = KT.describe(sel) if sel is not None else "none(the stock forward served: see fallback_by)"
                    STATE["first"][direction] = f = {
                        "N": int(z.shape[-2]),
                        "C": int(z.shape[-1]),
                        "dtype": str(z.dtype).replace("torch.", ""),
                        "residual": residual,
                        "mask": None if mask is None else list(mask.shape),
                        "row": getattr(sel, "row", None),
                        "cell": getattr(sel, "cell", None),
                        "selection": desc,
                    }
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        _say(
                            f"FIRST trimul {direction} N={f['N']} C={f['C']} dtype={f['dtype']} residual={residual} "
                            f"mask={f['mask']} selection=[{desc}]"
                        )
                except Exception as e:  # noqa: BLE001  # Logging must not fail the call.
                    STATE["first"][direction] = {"error": repr(e)}
                    _say(f"FIRST trimul {direction} details unavailable: {e!r}")
    return out


def _make(op, which="word"):
    def provider(module, *a, **kw):
        return _serve(op, module, a, kw, which)

    provider.__name__ = provider.__qualname__ = op or ("trimul_exact_c256" if which == "exact" else "trimul_c256")
    provider._ptx_trimul_routes = True
    return provider


trimul_out = _make("trimul_out")
trimul_in = _make("trimul_in")
trimul_c256 = _make(None)
trimul_exact_c256 = _make(None, "exact")  # Exact-mode entry point for small inputs.
fn = trimul_c256


def _line() -> str:
    from opt_core import report as R

    lever_name = STATE.get("lever") or "trimul_core"
    if _LEVER is None:
        why = STATE["word"] if str(STATE["word"]).startswith("aside:") else f"word:{STATE['word']}"
        return R.lever_line(
            TAG,
            "F2.trimul",
            "skipped",
            reason=_tok(why),
            impl="none",
            origin="core",
            bind=STATE.get("bind", "none"),
            lever=lever_name,
            passthrough=STATE["passthrough"],
            off_calls=STATE["off_calls"],
        )
    return (
        _LEVER.line()
        + " "
        + R.kv(
            ("word", STATE["word"]),
            ("bind", STATE.get("bind", "none")),
            ("lever", lever_name),
            ("passthrough", STATE["passthrough"]),
        )
    )


def _exit_line():
    try:
        ln = _line()
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _say(ln.split("] ", 1)[-1] if ln.startswith("[") else ln)
        if _EXACT_LEVER is not None:
            from opt_core import report as R

            lx = (
                _EXACT_LEVER.line()
                + " "
                + R.kv(
                    ("word", "exact"),
                    ("bind", "tier:exact"),
                    ("lever", STATE.get("lever") or "trimul_core"),
                    ("smalln_exact_calls", STATE["smalln_exact_calls"]),
                )
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say(lx.split("] ", 1)[-1] if lx.startswith("[") else lx)
    except Exception as e:  # noqa: BLE001
        _say(f"LEVER name=F2.trimul state=unknown reason=line_failed:{_tok(repr(e))[:120]}")


def apply(environ=None) -> dict:
    """Configure TriMul dispatch from PTX_TRIMUL and return the state dict."""
    global _LEVER, _EXACT_LEVER, _ATEXIT
    environ = os.environ if environ is None else environ
    _LEVER = _EXACT_LEVER = None
    STATE.update(word="off", bind="none", lever=None)
    w = (environ.get(WORD_ENV, "") or "").strip().lower()
    try:
        import opt_core

        core_v, core_f = getattr(opt_core, "__version__", None), getattr(opt_core, "__file__", None)
    except Exception as e:  # noqa: BLE001
        core_v, core_f = None, f"import-failed:{e!r}"
    STATE["opt_core"] = {"version": core_v, "file": core_f}
    if not w:
        STATE["word"] = "off"
    elif w not in WORDS:
        STATE["word"] = f"aside:unknown_word:{_tok(w)}"
    elif core_v is None:
        STATE["word"] = f"aside:opt_core_unavailable:{_tok(core_f)[:80]}"
    else:
        try:
            from opt_core import trimul as T

            mode_w, lever_name = WORDS[w]
            word = tier_word(environ) if w == "tier" else "exact"
            prov = T.by_word(weights_of, word, name=f"trimul:{word}")
            _LEVER = T.Lever(
                TAG, mode_w, provider=prov, min_tokens=MIN_TOKENS, expected=("mode_stock", "below_min_tokens")
            )
            if w == "tier":
                _EXACT_LEVER = T.Lever(
                    TAG + ".smalln_exact",
                    "exact",
                    provider=T.by_word(weights_of, "exact", name="trimul:exact"),
                    min_tokens=MIN_TOKENS,
                    expected=("mode_stock", "below_min_tokens"),
                )
            STATE["word"], STATE["bind"], STATE["lever"] = w, f"tier:{word}", lever_name
        except Exception as e:  # noqa: BLE001  # Fall back to upstream if `opt_core` setup fails.
            STATE["word"] = f"aside:{type(e).__name__}:{_tok(e)[:80]}"
    if not _ATEXIT:
        try:
            import atexit

            atexit.register(_exit_line)
            _ATEXIT = True
        except Exception:  # noqa: BLE001
            pass
    try:
        LEV = sys.modules.get("ptx_trunk2_levers")
        if LEV is not None and isinstance(getattr(LEV, "_STATS", None), dict):
            LEV._STATS["trimul_routes"] = STATE
    except Exception:  # noqa: BLE001
        pass
    if STATE["word"].startswith("aside:") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _say(f"APPLIED word={STATE['word']} bind={STATE['bind']} min_tokens={MIN_TOKENS} opt_core={core_v}@{core_f}")
    return STATE


def report() -> dict:
    """Return the settings and counters as plain data."""
    out = {k: v for k, v in STATE.items()}
    out["census"] = _LEVER.census() if _LEVER is not None else None
    out["smalln_exact_census"] = _EXACT_LEVER.census() if _EXACT_LEVER is not None else None
    return out


if os.environ.get("PTX_TRIMUL_ROUTES_NO_AUTOAPPLY", "") != "1":
    apply()
