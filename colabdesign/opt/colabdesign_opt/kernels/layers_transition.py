"""Replace ColabDesign's `modules.Transition` with fused kernels.

Parameter names are unchanged, so weights load as is. Unsupported calls fall back to upstream.
"""

from __future__ import annotations

import collections

try:  # jax may be missing. `_require()` raises an error in that case.
    import jax
    import jax.numpy as jnp
except Exception:  # noqa: BLE001  # pragma: no cover
    jax = jnp = None

from ..names import TAG
from ..outline import patches
from . import provider  # noqa: E402

NAME = "transition"
IMPL = provider.kernel_word(NAME)
ORIGIN = "core"
MARKER = "_colabdesign_opt_layers_transition"
NUMERICS = "precision"
PRECISION = "bf16"
FORMS = ("fused",)
EXPECTED_FALLBACKS = ("dtype_not_bf16", "channels", "intermediate_width", "rank", "patched")
SERVED_C = (64, 128, 256)
HIDDEN_CHUNK = 128  # Hidden width must be a multiple of this.
LN_EPS = 1e-5  # Must match the eps of upstream's Transition LayerNorm, the haiku default.

_CENSUS = {"served": collections.Counter(), "fallback": collections.Counter()}
_STATE = {"installed": False, "stock_cls": None, "K": None, "admit": "none"}


def form_of(K) -> str:
    """Return the kernel's form: `fused` (with LayerNorm)."""
    if K is not None and callable(getattr(K, "transition", None)):
        return "fused"
    raise Refusal(
        f"lever {NAME}: row module {getattr(K, '__name__', K)!r} exposes no transition(x, scale, "
        "offset, w1, b1, w2, b2, eps)"
    )


def _sm80_tiles(K) -> None:
    """Apply the dispatcher's sm80 tile settings to a fused kernel.

    The fused kernel has no sm80 tiles of its own, and this code bypasses the dispatcher that adds them.
    """
    try:
        from opt_core.kernels.pallas import serve as _serve  # noqa: WPS433

        fix = getattr(_serve, "_cd_transition_sm80_tiles", None)
        if fix is not None and hasattr(K, "_tiles"):
            fix(K)
    except Exception:  # noqa: BLE001
        pass


def reference_layer_norm(x, scale, offset, eps=LN_EPS):
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.var(xf, axis=-1, keepdims=True)
    return (scale * jax.lax.rsqrt(var + eps) * (xf - mu) + offset).astype(x.dtype)


def reference_transition(x, scale, offset, w1, b1, w2, b2, eps=LN_EPS):
    """Compute upstream's Transition in plain JAX."""
    xn = reference_layer_norm(x, scale, offset, eps)
    h = jax.nn.relu(jnp.dot(xn, w1, preferred_element_type=jnp.float32).astype(x.dtype) + b1)
    return jnp.dot(h, w2, preferred_element_type=jnp.float32).astype(x.dtype) + b2


def _eligibility(act, C, H):
    """Return why the kernels can't handle this call, or None."""
    if jax.default_backend() != "gpu":
        return "platform"
    if set(patches()) - {"residue_constants"}:  # The kernels would bypass a patched Linear or LayerNorm.
        return "patched"
    if act.dtype != jnp.bfloat16:
        return "dtype_not_bf16"
    if C not in SERVED_C:
        return "channels"
    if H < HIDDEN_CHUNK or H % HIDDEN_CHUNK:
        return "intermediate_width"
    if act.ndim < 2:
        return "rank"
    return None


def _resolve(act, C: int, H: int):
    """Return (kernel module or None, fallback reason) for this call's shape."""
    n = int(act.shape[-2])
    shape = dict(form="af2", activation="relu", c=int(C), factor=max(1, int(H) // int(C)))
    K, _cfg = provider.resolve(NAME, n, "bf16", **shape)
    return K, (None if K is not None else provider.fallback_word(NAME, n, "bf16", **shape))


def _name_scope(name):
    import haiku as hk

    ns = getattr(hk, "name_scope", None) or hk.experimental.name_scope
    return ns(name)


def _transition_call(self, act, mask, stock_call):
    """Run modules.Transition.__call__ through a kernel, keeping upstream's parameters."""
    import haiku as hk

    c, gc = self.config, self.global_config
    C = int(act.shape[-1])
    H = int(C * c.num_intermediate_factor)
    why = _eligibility(act, C, H)
    if why is not None:
        _CENSUS["fallback"][why] += 1
        return stock_call(self, act, mask)
    K, cell_word = _resolve(act, C, H)
    if K is None:
        _CENSUS["fallback"][cell_word] += 1
        return stock_call(self, act, mask)
    form = form_of(K)
    w_init1 = hk.initializers.TruncatedNormal(stddev=float((2.0 / C) ** 0.5))
    w_init2 = (
        hk.initializers.Constant(0.0)
        if gc.zero_init
        else hk.initializers.TruncatedNormal(stddev=float((1.0 / H) ** 0.5))
    )
    if form == "fused":
        with _name_scope("input_layer_norm"):
            scale = hk.get_parameter("scale", (C,), jnp.float32, init=jnp.ones)
            offset = hk.get_parameter("offset", (C,), jnp.float32, init=jnp.zeros)
    with _name_scope("transition1"):
        w1 = hk.get_parameter("weights", (C, H), act.dtype, init=w_init1)
        b1 = hk.get_parameter("bias", (H,), act.dtype, init=hk.initializers.Constant(0.0))
    with _name_scope("transition2"):
        w2 = hk.get_parameter("weights", (H, C), act.dtype, init=w_init2)
        b2 = hk.get_parameter("bias", (C,), act.dtype, init=hk.initializers.Constant(0.0))
    _CENSUS["served"][f"C{C}"] += 1
    if form == "fused":
        _sm80_tiles(K)
        return K.transition(
            act, scale.astype(jnp.float32), offset.astype(jnp.float32), w1.astype(act.dtype), b1.astype(act.dtype),
            w2.astype(act.dtype), b2.astype(act.dtype), LN_EPS,
        )


def install() -> dict:
    _require()
    b = provider.BINDINGS[NAME]
    try:
        _STATE["K"] = provider.admit(NAME)
        _STATE["admit"] = "main"
    except provider.ProviderRefusal as e:
        if getattr(e, "kind", None) != "row_unbindable":
            raise Refusal(f"lever {NAME}: {e}") from None
        # The main shape falls back, but other shapes may still use a kernel. Import all kernels now
        # so import errors surface at install.
        mods = []
        for row in b.rows:
            try:
                mods.append(provider.row_module(b, row))
            except provider.ProviderRefusal as e2:
                raise Refusal(f"lever {NAME}: {e2}") from None
        _STATE["K"] = mods[0] if mods else None
        _STATE["admit"] = "cells"
        b.notes["admit"] = str(e)[:300]
    form_of(_STATE["K"])  # Reject unsupported kernel forms at install, not at trace time.
    from colabdesign.af.alphafold.model import modules

    A = modules.Transition
    if not getattr(A, MARKER, False):
        stock_call = A.__call__

        class Transition(A):  # noqa: D101
            _stock_cls = A

            def __call__(self, act, mask, *args, **kwargs):
                return _transition_call(self, act, mask, lambda s_, a_, m_: stock_call(s_, a_, m_, *args, **kwargs))

        setattr(Transition, MARKER, True)
        Transition.__qualname__ = "Transition"
        Transition.__module__ = A.__module__
        _STATE["stock_cls"] = A
        modules.Transition = Transition
    _STATE["installed"] = True
    _register_exit_line()
    return {
        "lever": NAME,
        "impl": provider.kernel_word(NAME),
        "origin": ORIGIN,
        "numerics": NUMERICS,
        "precision": PRECISION,
        "variant": variant_word(),
        "row": provider.bound_row(NAME),
        "word": provider.BINDINGS[NAME].word,
        "provider": provider.provider_word(),
    }


def uninstall() -> None:
    import sys

    modules = sys.modules.get("colabdesign.af.alphafold.model.modules")
    A = getattr(modules, "Transition", None) if modules else None
    if A is not None and getattr(A, MARKER, False):
        modules.Transition = A._stock_cls
    _STATE["installed"] = False
    _STATE["K"] = None
    _STATE["admit"] = "none"


def installed() -> bool:
    return bool(_STATE["installed"])


def stock_class():
    from colabdesign.af.alphafold.model import modules

    A = modules.Transition
    return A._stock_cls if getattr(A, MARKER, False) else A


def variant_word() -> str:
    try:
        return form_of(_STATE["K"]) if _STATE.get("K") is not None else "none"
    except Refusal:
        return "unknown"


def reset_census() -> None:
    for c in _CENSUS.values():
        c.clear()


def census() -> dict:
    return {
        "served": int(sum(_CENSUS["served"].values())),
        "fallback": int(sum(_CENSUS["fallback"].values())),
        "shapes": dict(_CENSUS["served"]),
        "fallback_by": dict(_CENSUS["fallback"]),
    }


class Refusal(RuntimeError):
    """Raised by install() when this optimization can't run here."""


REFUSALS = (Refusal,)


def _require() -> None:
    """Require jax with the GPU backend."""
    if jax is None:
        raise Refusal(f"{NAME}: could not import jax")
    try:
        backend = jax.default_backend()
    except Exception as e:  # noqa: BLE001
        raise Refusal(f"lever {NAME}: backend: {e!r}") from None
    if backend != "gpu":
        raise Refusal(f"lever {NAME}: backend={backend} (gpu required)")


def evidence() -> dict:
    c = census()
    return {
        "lever": NAME,
        "line_name": NAME,
        "installed": bool(_STATE["installed"]),
        "impl": provider.kernel_word(NAME),
        "origin": ORIGIN,
        "numerics": NUMERICS,
        "precision": PRECISION,
        "variant": variant_word(),
        **c,
        "binding": provider.report(NAME),
    }


def off_line(reason: str) -> str:
    from opt_core import report as _r

    return _r.lever_line(TAG, NAME, "off", reason=reason, impl=provider.kernel_word(NAME), origin=ORIGIN)


def lever_line() -> str:
    """Return this optimization's status line with its counters."""
    from opt_core import report as _r

    if not _STATE["installed"]:
        return off_line("not_installed")
    c = census()
    shapes = ",".join(f"{k}:{v}" for k, v in sorted(c["shapes"].items())) or "none"
    fb = ",".join(f"{k}:{v}" for k, v in sorted(c["fallback_by"].items())) or "none"
    return _r.lever_line(
        TAG, NAME, "on", ("numerics", NUMERICS), ("precision", PRECISION), ("variant", variant_word()),
        ("served", c["served"]), ("fallback", c["fallback"]), ("fallback_by", fb), ("shapes", shapes),
        ("admit", _STATE.get("admit", "none")), *provider.facts(NAME).items(), ("source", "exit"),
        impl=provider.kernel_word(NAME),
        origin=ORIGIN,
    )


def _register_exit_line() -> None:
    try:
        from . import register_exit_line

        register_exit_line(NAME, lever_line)
    except (ImportError, ValueError):
        pass
