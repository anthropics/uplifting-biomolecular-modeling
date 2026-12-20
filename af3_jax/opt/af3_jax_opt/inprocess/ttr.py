"""Swap AlphaFold 3's TransitionBlock for opt_core Pallas kernels, enabled by AF3_JAX_TTR.

The fused kernels are not bit-identical to upstream.
"""

import os

ENV_SWITCH = "AF3_JAX_TTR"
REBINDS = ("alphafold3.model.network.modules:TransitionBlock",)
TIER_WORDS = ("fast", "exact", "big")  # Mirrors TIER_WORDS in opt_core.kernels.pallas.
DEFAULT_WORD = "fast"
FORM, ACTIVATION = "af3", "swiglu"
FACE = "transition"
STOCK_ROWS = ("xla", "tokamax_glu")
_STATE = {
    "installed": False,
    "stock": None,
    "cls": None,
    "word": None,
    "rows": {},
    "routed": 0,
    "fused": 0,
    "fallback": {},
    "uncovered": {},
}


def wanted(environ=os.environ) -> bool:
    return (environ.get(ENV_SWITCH, "") or "").strip() not in ("", "0")


def word(environ=os.environ) -> str:
    """Return the kernel mode named by AF3_JAX_TTR, where `1` means `fast`."""
    v = (environ.get(ENV_SWITCH, "") or "").strip()
    return DEFAULT_WORD if v in ("", "1") else v


def _word(text: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-@") else "_" for ch in str(text))[:60].strip("_") or "unknown"


def _fallback(shape, reason: str, dtype) -> None:
    key = "x".join(str(int(d)) for d in shape) + ":" + _word(reason) + ":" + str(dtype).rsplit(".", 1)[-1]
    _STATE["fallback"][key] = _STATE["fallback"].get(key, 0) + 1


def refusal_word(exc) -> str:
    row, kind = getattr(exc, "row", None), getattr(exc, "kind", None)
    if kind:
        return f"{row or 'none'}={kind}"
    return type(exc).__name__


def transition_row(act, params):
    """Run the transition through opt_core, or return None on fallback."""
    from opt_core.kernels.pallas import Refusal
    from opt_core.kernels.pallas import serve as PS

    w = _STATE["word"] or word()
    before = {k: v for k, v in PS.COUNTS.items() if k.startswith(f"served:{FACE}:")}
    try:
        out = PS.transition(act, params, activation=ACTIVATION, form=FORM, word=w, direction="fwd")
    except Refusal as e:
        _fallback(act.shape, refusal_word(e), act.dtype)
        return None
    except NotImplementedError as e:
        _fallback(act.shape, "trace_" + type(e).__name__, act.dtype)
        return None
    served = [
        k.split(":", 2)[2] for k, v in PS.COUNTS.items() if k.startswith(f"served:{FACE}:") and v > before.get(k, 0)
    ]
    arm = served[0] if served else w
    _STATE["rows"][arm] = _STATE["rows"].get(arm, 0) + 1
    if arm.split(":")[0].split("@")[0] in STOCK_ROWS:
        _STATE["routed"] += 1
    else:
        _STATE["fused"] += 1
    return out.astype(act.dtype)


def _make_class(stock_tb, modules):
    import haiku as hk
    import jax.numpy as jnp

    hm = modules.hm

    class ProviderTransitionBlock(stock_tb):
        __wrapped__ = stock_tb

        def __call__(self, act, broadcast_dim=0):
            if act.dtype != jnp.bfloat16:  # Check before fetching parameters, since the upstream class fetches its own.
                _fallback(act.shape, f"dtype={act.dtype}", act.dtype)
                return super().__call__(act, broadcast_dim=broadcast_dim)
            c = act.shape[-1]
            f = int(c * self.config.num_intermediate_factor)
            with hk.name_scope("input_layer_norm"):
                s = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
                o = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)
            # w1 is [C, 2F], with swish applied to columns [:F].
            w1, _ = hm.haiku_linear_get_params(act, num_output=2 * f, initializer="relu", name="transition1")
            with hk.name_scope("transition2"):
                w2 = hk.get_parameter("weights", (f, c), act.dtype, init=jnp.zeros)
            out = transition_row(act, dict(ln_scale=s, ln_offset=o, w1=w1, w2=w2))
            if out is None:  # Fall back to the reference implementation, reusing the parameters fetched above.
                from opt_core.kernels.pallas import serve as PS

                return PS.reference_transition(
                    act, dict(ln_scale=s, ln_offset=o, w1=w1, w2=w2), activation=ACTIVATION
                ).astype(act.dtype)
            return out

    ProviderTransitionBlock.__name__ = ProviderTransitionBlock.__qualname__ = "ProviderTransitionBlock"
    return ProviderTransitionBlock


def install() -> bool:
    """Swap in the opt_core-backed TransitionBlock."""
    if _STATE["installed"]:
        return True
    import alphafold3.model.network.modules as modules
    from opt_core.kernels.pallas import serve as PS  # noqa: F401

    _STATE["word"] = word()
    _STATE["stock"] = modules.TransitionBlock
    _STATE["cls"] = _make_class(modules.TransitionBlock, modules)
    modules.TransitionBlock = _STATE["cls"]
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        import alphafold3.model.network.modules as modules

        modules.TransitionBlock = _STATE["stock"]
        _STATE["installed"] = False


def uncovered() -> dict:
    out = {}
    try:
        from opt_core import cell_census as C

        for e in C.table():
            shape = str(e.get("shape", ""))
            if e.get("outcome") == "inherited" and shape.startswith("transition:"):
                fam = shape.split(":", 1)[1]
                out[fam] = out.get(fam, 0) + int(e.get("n", 1) or 1)
    except Exception:  # noqa: BLE001
        return dict(_STATE["uncovered"])
    return out


def report() -> dict:
    if not _STATE["installed"]:
        return {
            "installed": False,
            "word": _STATE["word"] or word(),
            "fused": 0,
            "routed": 0,
            "rows": {},
            "fallback": {},
            "uncovered": {},
        }
    return {
        "installed": True,
        "word": _STATE["word"] or word(),
        "fused": int(_STATE["fused"]),
        "routed": int(_STATE["routed"]),
        "rows": dict(_STATE["rows"]),
        "fallback": dict(_STATE["fallback"]),
        "uncovered": uncovered(),
    }
