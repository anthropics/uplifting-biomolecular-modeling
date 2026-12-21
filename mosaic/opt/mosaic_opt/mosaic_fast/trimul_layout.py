"""Channel-major form of joltz's triangle multiplication, with no transposes to [C, N, N] and back.

`install()` rebinds `joltz.TriangleMultiplicationOutgoing.__call__` and
`joltz.TriangleMultiplicationIncoming.__call__`. The input projections write [2C, B, N, N], and the
triangle product is a matmul batched over the leading axes. `norm_out` normalizes the leading
channel axis with joltz's LayerNorm arithmetic — mean, variance of the centred values, rsqrt(var +
ε), weight·x̂ + bias — written along that axis. Results are close to upstream but not bit-identical.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

LEVER = "F6"
NAME = "trimul_cmajor"
MODULE = "mosaic.fast.trimul_layout"
SPECS = ("stock", "cmajor")
SETTING = "cmajor"
ENV_REQUIRED: Dict[str, str] = {}
KLASS = "fast"
EXPECTED_FALLBACKS = ()
TARGETS = (("TriangleMultiplicationOutgoing", "outgoing"), ("TriangleMultiplicationIncoming", "incoming"))

STATE: Dict[str, Any] = {"spec": None, "on": False, "ledger": None, "body": None, "body_word": "xla"}
_ORIG: Dict[str, Any] = {}


class Refusal(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


def parse(spec: Optional[str]) -> Dict[str, Any]:
    word = (spec or "").strip().lower() or SETTING
    if word in ("stock", "off"):
        return {"on": False, "spec": "stock"}
    if word == "cmajor":
        return {"on": True, "spec": "cmajor"}
    raise Refusal(
        "unknown_spec", f"{spec!r}: expected one of {', '.join(SPECS)}, or None for the default ({SETTING!r})"
    )


def _bcast(v, axis: int, ndim: int):
    shape = [1] * ndim
    shape[axis] = v.shape[0]
    return v.reshape(shape)


def _layer_norm(x, weight, bias, eps, axis: int):
    """Apply LayerNorm along `axis`.

    Uses joltz's LayerNorm arithmetic (backend.LayerNorm = eqx.nn.LayerNorm: mean, variance of the
    centred values clamped at 0, rsqrt(var + eps), `weight * x̂`, `+ bias`, statistics in x's dtype
    promoted to at least float32, the result cast back) written along `axis`.
    """
    import jax
    import jax.numpy as jnp

    orig = x.dtype
    dt = jnp.promote_types(x.dtype, jnp.float32)
    x = x.astype(dt)
    mean = jnp.mean(x, axis=axis, keepdims=True)
    var = jnp.maximum(0.0, jnp.var(x, axis=axis, keepdims=True))
    out = (x - mean) * jax.lax.rsqrt(var + eps)
    if weight is not None:
        out = _bcast(weight.astype(dt), axis, x.ndim) * out
    if bias is not None:
        out = out + _bcast(bias.astype(dt), axis, x.ndim)
    return out.astype(orig)


def _project_cmajor(linear, xs):
    """Apply a joltz Linear to xs [B, i, k, C], returning channel-major [E, B, i, k]."""
    import jax

    y = jax.lax.dot_general(linear.weight, xs, (((1,), (3,)), ((), ())))
    if linear.bias is not None:
        y = y + linear.bias[:, None, None, None]
    return y


def _project_from_cmajor(linear, t):
    """Apply a joltz Linear over the leading axis of t [D, B, i, j], returning [B, i, j, C']."""
    import jax

    y = jax.lax.dot_general(t, linear.weight, (((0,), (1,)), ((), ())))
    if linear.bias is not None:
        y = y + linear.bias
    return y


def trimul_cmajor(module, x, mask, direction: str):
    """Compute the triangle multiplication of `module` in channel-major layout.

    x is [..., N, N, C], mask is [..., N, N], `direction` is 'outgoing' or 'incoming'.
    """
    import jax
    import jax.numpy as jnp

    if direction not in ("outgoing", "incoming"):
        raise Refusal("unknown_direction", repr(direction))
    x = module.norm_in(x)
    x_in = x
    lead = x.shape[:-3]
    n1, n2, c = x.shape[-3:]
    xs = x.reshape((-1,) + (n1, n2, c))
    ms = jnp.reshape(mask, (-1, n1, n2)).astype(xs.dtype)
    v = _project_cmajor(module.p_in, xs) * jax.nn.sigmoid(_project_cmajor(module.g_in, xs))  # [2C, B, N, N]
    v = v * ms[None]
    a, b = jnp.split(v, 2, axis=0)
    if direction == "outgoing":  # Upstream einsum 'bikd,bjkd->bijd'.
        t = jax.lax.dot_general(a, b, (((3,), (3,)), ((0, 1), (0, 1))))
    else:  # Upstream einsum 'bkid,bkjd->bijd'.
        t = jax.lax.dot_general(a, b, (((2,), (2,)), ((0, 1), (0, 1))))
    # Normalize over channels, using joltz's arithmetic along axis 0.
    t = _layer_norm(t, module.norm_out.weight, module.norm_out.bias, module.norm_out.eps, 0)
    out = _project_from_cmajor(module.p_out, t)
    out = out * jax.nn.sigmoid(module.g_out(x_in)).reshape(out.shape)
    return out.reshape(lead + out.shape[1:])


def _clear_trace_caches():
    """Clear JAX and Equinox trace caches so later calls retrace."""
    import jax
    import equinox as eqx

    try:
        jax.clear_caches()
        eqx.clear_caches()
    except Exception as e:
        raise Refusal("cache_clear_failed", f"{type(e).__name__}: {e}") from None


def _ledger():
    from opt_core.counters import Ledger

    return Ledger(f"{LEVER}.{NAME}", impl=MODULE, origin="kit", expected=tuple(EXPECTED_FALLBACKS))


def _is_joltz_own(fn, cls_name: str) -> bool:
    return getattr(fn, "__module__", None) == "joltz" and getattr(fn, "__qualname__", "") == f"{cls_name}.__call__"


def install():
    """Patch both triangle multiplication `__call__`s, which defer to upstream until enabled.

    Install before any other wrapper of these methods, since the patch would bypass it.
    """
    import joltz

    if _ORIG:
        return
    found = {cls_name: getattr(joltz, cls_name).__call__ for cls_name, _ in TARGETS}
    foreign = [
        f"joltz.{c}.__call__ is "
        f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', '?'))}"
        for c, f in found.items()
        if not _is_joltz_own(f, c)
    ]
    if foreign:
        raise Refusal(
            "install_order",
            f"{LEVER} must be installed before anything else that wraps the triangle multiplications, "
            f"or it would bypass that code (found: {'; '.join(foreign)})",
        )
    for cls_name, direction in TARGETS:
        cls = getattr(joltz, cls_name)
        _ORIG[direction] = found[cls_name]
        cls.__call__ = _CALLS[direction]


def uninstall():
    import joltz

    for cls_name, direction in TARGETS:
        if direction in _ORIG:
            getattr(joltz, cls_name).__call__ = _ORIG.pop(direction)
    STATE.update(spec=None, on=False, ledger=None, body=None, body_word="xla")
    _clear_trace_caches()


def installed() -> bool:
    return all(direction in _ORIG for _, direction in TARGETS)


def set_body(body=None, word: str = "xla") -> None:
    """Use `body` in place of `trimul_cmajor`, or restore it when `body` is None.

    `body(module, x, mask, direction)` must match `trimul_cmajor`'s math, shapes and dtypes.
    """
    if not installed():
        raise Refusal("not_installed", "call install() before set_body()")
    if body is not None and not callable(body):
        raise Refusal("body_not_callable", repr(body))
    STATE["body"] = body
    STATE["body_word"] = ("_".join(str(word).split()) or "unnamed") if body is not None else "xla"
    _clear_trace_caches()


def configure(spec: Optional[str]) -> Dict[str, Any]:
    """Set the layout for later traces and reset the counters.

    Call before the loss is traced.
    """
    cfg = parse(spec)
    if cfg["on"] and not installed():
        raise Refusal("not_installed", f"call install() before configure({spec!r})")
    _clear_trace_caches()
    STATE.update(spec=cfg["spec"], on=cfg["on"], ledger=_ledger() if installed() else None)
    return describe()


def describe() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "lever": LEVER,
        "lever_name": NAME,
        "module": MODULE,
        "klass": KLASS,
        "on": int(bool(STATE["on"])),
        "spec": STATE["spec"] or "stock",
        "layout": "cmajor" if STATE["on"] else "stock",
        "installed": int(installed()),
        "impl": MODULE,
        "origin": "kit",
        "norm_out": "channel_axis0" if STATE["on"] else "joltz",
        "body": STATE["body_word"],
    }
    L = STATE["ledger"]
    if L is not None:
        f = L.fields()
        for k in ("served", "fallback", "fallback_by", "shapes", "calls"):
            out[k] = _token(f.get(k))
        out["expected_fallbacks"] = ",".join(L.expected) or "none"
    return {k: _token(v) for k, v in out.items()}


def _token(v):
    if isinstance(v, bool):
        return int(v)
    if v is None or isinstance(v, (int, float)):
        return v
    if isinstance(v, dict):
        return "+".join(f"{_token(k)}:{_token(v[k])}" for k in sorted(v, key=str)) or "none"
    if isinstance(v, (list, tuple, set, frozenset)):
        return (
            "+".join(str(_token(x)) for x in (sorted(v, key=str) if isinstance(v, (set, frozenset)) else v)) or "none"
        )
    return "_".join(str(v).split()) or "none"


def census() -> Dict[str, Any]:
    L = STATE["ledger"]
    return L.fields() if L is not None else {}


def emit_line(tag: str = "") -> str:
    from opt_core.report import emit, lever_line

    L = STATE["ledger"]
    if L is None or not STATE["on"]:
        return emit(
            lever_line(
                tag,
                f"{LEVER}.{NAME}",
                "off",
                reason="not_configured" if L is None else "mode_stock",
                impl=MODULE,
                origin="kit",
            )
        )
    return emit(L.line(tag, layout="cmajor", norm_out="channel_axis0", body=STATE["body_word"]))


def gate():
    """Raise if the installed patch was off, unused, or logged errors or unexpected fallbacks."""
    L = STATE["ledger"]
    if L is None or not STATE["on"]:
        if installed():
            raise Refusal("not_configured", f"{LEVER} is installed, but configure() never turned it on")
        return
    g = L.gate(f"{LEVER}.{NAME}")
    if not g.ok:
        raise Refusal("lever_gate", str(g.reason))
    if L.served == 0:
        raise Refusal("nothing_served", f"{LEVER} is on, but no triangle multiplication used it")


def _served_call(direction: str):
    def call(self, x, mask):
        if not STATE["on"]:
            return _ORIG[direction](self, x, mask)
        L = STATE["ledger"]
        if L is not None:
            lead = x.shape[:-3]
            batch = 1
            for d in lead:
                batch *= int(d)
            L.serve(f"{direction}:B{batch}xN{x.shape[-2]}xC{x.shape[-1]}")
        body = STATE["body"]
        return trimul_cmajor(self, x, mask, direction) if body is None else body(self, x, mask, direction)

    call.__name__ = f"trimul_{direction}_cmajor"
    call.__trimul_direction__ = direction
    return call


_CALLS = {direction: _served_call(direction) for _, direction in TARGETS}
