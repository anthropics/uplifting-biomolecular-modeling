"""Replace the attention core of joltz triangle attention with opt_core kernels.

The joltz LayerNorm and projections are still used. Outputs for fully masked (padding) rows differ
from upstream's until `expect_masks()` is called.
"""

import math
import os
from typing import Any, Dict, Optional, Tuple

from mosaic_opt.report import warn_slower

LEVER = "K1"
NAME = "triattn"
MODULE = "mosaic.fast.flashattn"
PROVIDER = "opt_core.kernels.pallas"
FACES = "opt_core.kernels.pallas.serve"
OP = "attn"
KIND = "tri"
DIRECTION = "fwdbwd"
LAYOUT = "BHSD"
TIER_WORDS = ("fast", "big", "exact")
RECORD = "fast"
SPECS = ("stock",) + TIER_WORDS + ("<row>", "<row>[:<f32 class>][@<setting>]")
MIN_TOKENS = 0
DESCRIBE_AT = 500
KLASS = "fast"
ENV_REQUIRED: Dict[str, str] = {}
EXPECTED_FALLBACKS = ()

STATE: Dict[str, Any] = {
    "spec": None,
    "impl": None,
    "word": None,
    "kind": None,
    "cc": None,
    "jax_line": None,
    "op": None,
    "ledger": None,
    "override": False,
    "selections": {},
    "sel": {},
}
_ORIG: Dict[str, Any] = {}


class Refusal(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


def provider():
    """Import opt_core's Pallas attention modules, or raise if missing or too old."""
    import importlib

    try:
        P = importlib.import_module(PROVIDER)
        PS = importlib.import_module(FACES)
    except ImportError as e:
        raise Refusal("core_too_old", f"{LEVER} needs {PROVIDER}, which could not be imported: {e}") from None
    missing = [w for w in TIER_WORDS if w not in getattr(P, "TIER_WORDS", ())]
    if missing or not callable(getattr(PS, "attention", None)) or "selection" not in PS.attention.__code__.co_varnames:
        raise Refusal("core_too_old", f"opt_core {_core_version()} is too old for {LEVER}. Run `bash run.sh install`.")
    return P, PS


def _core_version() -> str:
    try:
        import opt_core

        return str(getattr(opt_core, "__version__", "unknown"))
    except ImportError:
        return "absent"


def rows() -> Tuple[str, ...]:
    P, _ = provider()
    return tuple(r for r, d in P.ROWS.items() if any(o.split(" ")[0] == OP for o in d.get("ops", ())))


def parse(spec: Optional[str]) -> Dict[str, Any]:
    """Parse a spec: `stock`, `off`, a mode name, or a kernel variant name."""
    word = (spec or "").strip() or RECORD
    if word in ("stock", "off"):
        return {"on": False, "spec": "stock", "word": None, "kind": None}
    P, _ = provider()
    if word in TIER_WORDS:
        return {"on": True, "spec": word, "word": word, "kind": "tier"}
    served = rows()
    try:
        row, ip, setting = P.parse_arm(word)
    except P.Refusal as r:
        raise Refusal(
            "unknown_spec",
            f"{spec!r}: {r}. Expected stock, {', '.join(TIER_WORDS)}, or one of the kernels {', '.join(served)}.",
        ) from None
    if row not in served:
        raise Refusal(
            "unknown_spec", f"{spec!r}: kernel {row!r} does not support {OP!r}. Choose from {', '.join(served)}"
        )
    return {"on": True, "spec": word, "word": word, "kind": "row" if (ip is None and setting is None) else "arm"}


def _clear_trace_caches():
    """Clear JAX and Equinox caches so jitted code retraces with the new setting."""
    import jax
    import equinox as eqx

    try:
        jax.clear_caches()
        eqx.clear_caches()
    except Exception as e:  # Stale traced functions would keep the old configuration.
        raise Refusal("cache_clear_failed", f"{type(e).__name__}: {e}") from None


def install():
    import joltz

    if "triatt" in _ORIG:
        return
    _ORIG["triatt"] = joltz.TriangleAttention.__call__
    joltz.TriangleAttention.__call__ = _triangle_attention_call


def _cleared() -> Dict[str, Any]:
    return dict(
        spec=None,
        impl=None,
        word=None,
        kind=None,
        cc=None,
        jax_line=None,
        op=None,
        ledger=None,
        override=False,
        selections={},
        sel={},
    )


def uninstall():
    import joltz

    if "triatt" in _ORIG:
        joltz.TriangleAttention.__call__ = _ORIG.pop("triatt")
    STATE.update(_cleared())
    _clear_trace_caches()


def configure(
    spec: Optional[str], *, min_tokens: Optional[int] = None, op=None, cc: Optional[str] = None
) -> Dict[str, Any]:
    """Configure the kernel from `spec` for later traces and return `describe()`.

    `op`, if given, replaces the attention op.
    """
    cfg = parse(spec)
    _clear_trace_caches()
    if not cfg["on"]:
        STATE.update(_cleared(), spec="stock")
        return describe()
    P, PS = provider()
    gate_n = int(MIN_TOKENS if min_tokens is None else min_tokens)
    override = op is not None
    cc = cc or os.environ.get(getattr(P, "ENV_CC", "OPT_CORE_PALLAS_CC")) or None
    if cc is None:
        try:
            cc = PS.running_cc()
        except P.Refusal as r:
            if not override:
                raise Refusal("provider_refused", f"{r.kind}: {r}") from None
    line = PS.running_jax_line()
    STATE.update(
        spec=cfg["spec"],
        impl="provider",
        word=cfg["word"],
        kind=cfg["kind"],
        cc=cc,
        jax_line=line,
        selections={},
        sel={},
        override=override,
    )
    if op is None:
        op = _provider_op(P, PS, cfg["word"], cc, line)
    expected = tuple(EXPECTED_FALLBACKS) + (("below_size_rule",) if gate_n > 0 else ())
    from opt_core.counters import Ledger

    STATE.update(
        op=op,
        ledger=Ledger(
            f"{LEVER}.{NAME}", impl=f"{FACES}@{_core_version()}", origin="core", min_tokens=gate_n, expected=expected
        ),
    )
    for dt in ("bf16", "f32"):
        STATE["sel"][dt] = _selection_words(P, cfg["word"], cc, line, dt, DESCRIBE_AT)
    return describe()


def current_op():
    return STATE["op"]


def _selection_words(P, word: str, cc: Optional[str], line: str, dt: str, n: int) -> Dict[str, str]:
    try:
        fam = P.family(op=OP, kind=KIND, heads=4, head_dim=32)
        s = P.select(line, str(cc), dt, OP, fam, int(n), DIRECTION, word=word, key_masked=True)
        return {"arm": s.arm, "cell": s.cell_key or "none", "order": "+".join(s.candidates)}
    except Exception as r:  # noqa: BLE001
        return {"arm": "refused:" + str(getattr(r, "kind", type(r).__name__)), "cell": "none", "order": "none"}


def _provider_op(P, PS, word: str, cc: Optional[str], line: str):
    """Build the attention op and check that it compiles with gradients.

    The op takes q, k, v [rows, H, S, D], bias [H, S, S] and a key mask [rows, S].
    """
    import jax
    import jax.numpy as jnp

    def select(dtype, H: int, D: int, S: int):
        key = (jnp.dtype(dtype).name, int(H), int(D), int(S))
        sel = STATE["selections"].get(key)
        if sel is None:
            fam = P.family(op=OP, kind=KIND, heads=int(H), head_dim=int(D))
            sel = PS.resolve(
                OP, fam, dtype, int(S), word=word, direction=DIRECTION, cc=cc, jax_line=line, key_masked=True
            )
            STATE["selections"][key] = sel
        return sel

    def op(q, k, v, bias, kmask, scale):
        H, S, D = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        sel = select(q.dtype, H, D, S)
        before = dict(PS.COUNTS)
        out = PS.attention(
            q,
            k,
            v,
            bias,
            key_mask=kmask,
            scale=scale,
            word=word,
            kind=KIND,
            direction=DIRECTION,
            layout=LAYOUT,
            selection=sel,
            strict=False,
            cc=cc,
            jax_line=line,
        )
        _census(before, PS.COUNTS, q.dtype)
        return out.astype(q.dtype)

    try:
        for dt in (jnp.bfloat16, jnp.float32):
            z = jnp.zeros((2, 4, 32, 32), dt)
            m = jnp.ones((2, 32), bool).at[:, -1].set(False)
            jax.grad(lambda qq, bb: op(qq, z, z, bb, m, 0.25).astype(jnp.float32).sum(), argnums=(0, 1))(
                z, jnp.zeros((4, 32, 32), dt)
            )
    except P.Refusal as r:
        raise Refusal("provider_refused", f"{r.kind}: {str(r)[:400]}") from None
    except Exception as e:  # noqa: BLE001
        raise Refusal("provider_refused", f"{type(e).__name__}: {str(e)[:400]}") from None
    finally:
        L = STATE.get("ledger")
        if L is not None:
            L.clear()
    STATE["selections"].clear()  # Drop kernel selections cached while checking at a small test shape.
    op.layout = "kernel"
    return op


def _census(before: Dict[str, int], after: Dict[str, int], dtype) -> None:
    L = STATE.get("ledger")
    if L is None:
        return
    import jax.numpy as jnp

    dt = (
        "bf16"
        if jnp.dtype(dtype) == jnp.bfloat16
        else ("f32" if jnp.dtype(dtype) == jnp.float32 else jnp.dtype(dtype).name)
    )
    for key, n in after.items():
        d = int(n) - int(before.get(key, 0))
        if d <= 0:
            continue
        parts = key.split(":")
        if parts[0] == "served" and len(parts) >= 3 and parts[1] == "attention":
            # Replace colons because describe() formats counters as name:value.
            L.count(f"{dt}.{':'.join(parts[2:])}".replace(":", "~"), d)
            if parts[2] == "xla":
                warn_slower(LEVER)
        elif parts[0] == "refused" and len(parts) >= 3:
            L.count(f"aside.{parts[1]}.{parts[2]}", d)


def describe() -> Dict[str, Any]:
    on = STATE["op"] is not None
    out: Dict[str, Any] = {
        "lever": LEVER,
        "lever_name": NAME,
        "module": MODULE,
        "klass": KLASS,
        "on": int(on),
        "spec": STATE["spec"] or "stock",
        "installed": int("triatt" in _ORIG),
    }
    if not on:
        return out
    L = STATE["ledger"]
    out.update(
        impl=L.impl,
        origin=L.origin,
        word=STATE["word"],
        kind=STATE["kind"],
        cc=STATE["cc"] or "none",
        jax_line=STATE["jax_line"] or "none",
        direction=DIRECTION,
        layout=LAYOUT,
        describe_at=DESCRIBE_AT,
        override=int(STATE["override"]),
        expected_fallbacks=",".join(L.expected) or "none",
    )
    for dt, s in STATE["sel"].items():
        out[f"sel_{dt}"] = s.get("arm")
        out[f"cell_{dt}"] = s.get("cell")
    f = L.fields()
    for k, v in f.items():
        if k not in ("name", "state", "tag", "reason", "impl", "origin"):
            out[k] = _token(v)
    out["calls"] = int(f.get("served", 0) or 0) + int(f.get("fallback", 0) or 0)
    return {k: _token(v) for k, v in out.items()}  # Values must be single tokens with no spaces.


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
    if L is None:
        return emit(lever_line(tag, f"{LEVER}.{NAME}", "off", reason="not_configured", impl=MODULE, origin="kit"))
    ev = dict(
        word=STATE["word"],
        kind=STATE["kind"],
        cc=STATE["cc"] or "none",
        jax_line=STATE["jax_line"] or "none",
        direction=DIRECTION,
        layout=LAYOUT,
        describe_at=DESCRIBE_AT,
    )
    for dt, s in STATE["sel"].items():
        ev[f"sel_{dt}"] = s.get("arm")
        ev[f"cell_{dt}"] = s.get("cell")
    if STATE["override"]:
        ev["override"] = 1
    return emit(L.line(tag, **ev))


def gate():
    """Raise if the kernel is installed but unused, or on a recorded error or unexpected fallback."""
    L = STATE["ledger"]
    if L is None:
        if "triatt" in _ORIG:
            raise Refusal("not_configured", "K1 is installed, but configure() never turned it on")
        return
    g = L.gate(f"{LEVER}.{NAME}")
    if not g.ok:
        raise Refusal("lever_gate", str(g.reason))
    if L.served == 0:
        raise Refusal("nothing_served", f"{LEVER} is on, but no triangle attention call used it")


def _unserved(exc) -> Optional[str]:
    """Return a fallback reason if opt_core rejected the call, else None."""
    kind = getattr(exc, "kind", None)
    if kind is None or not type(exc).__name__ == "Refusal":
        return None
    return "unserved_" + "_".join(str(kind).split())[:40]


def expect_masks() -> None:
    """Match upstream's outputs for masked rows from now on."""
    if not STATE.get("masks"):
        import jax

        STATE["masks"] = True
        jax.clear_caches()


def _masked_rows(q, k, v, bias, scale):
    """Compute upstream's outputs for fully masked rows.

    Their logits vanish in rounding, so the output is the mean of v, but the logits' gradient still flows.
    """
    import jax
    import jax.numpy as jnp

    mean = v.mean(-2, keepdims=True)
    spread = jax.lax.stop_gradient(v - mean) / v.shape[-2]
    linear = scale * q @ (k.swapaxes(-1, -2) @ spread) + jnp.einsum("lhqk,lihkd->lihqd", bias, spread)
    return mean + (linear - jax.lax.stop_gradient(linear))


def _triangle_attention_call(self, x, mask):
    """Run `joltz.TriangleAttention.__call__` with its attention computed by an opt_core kernel."""
    if STATE["op"] is None:
        return _ORIG["triatt"](self, x, mask)
    L = STATE["ledger"]
    x0, mask0 = x, mask
    n = x.shape[-2] if self.starting else x.shape[-3]
    if L.min_tokens and int(n) < int(L.min_tokens):
        L.fallback("below_size_rule")
        return _ORIG["triatt"](self, x, mask)
    import einops
    import jax
    import jax.numpy as jnp

    if not self.starting:
        x = einops.rearrange(x, "... I J C_in -> ... J I C_in")
        mask = einops.rearrange(mask, "... I J -> ... J I")
    x = self.layer_norm(x)
    mha = self.mha
    H, D = int(mha.no_heads), int(mha.c_hidden)
    lead = x.shape[:-3]
    I, J = x.shape[-3], x.shape[-2]
    xs = x.reshape((-1, I, J, x.shape[-1]))  # [L, I, J, C], leading dims flattened into L.
    ms = mask.reshape((-1, I, J))
    op = STATE["op"]
    lay = "l i j (h d) -> l i h j d"
    q = einops.rearrange(mha.linear_q(xs), lay, h=H)
    k = einops.rearrange(mha.linear_k(xs), lay, h=H)
    v = einops.rearrange(mha.linear_v(xs), lay, h=H)
    bias = einops.rearrange(self.linear(xs), "l q k h -> l h q k").astype(q.dtype)
    kmask = ms > 0.5
    col = kmask.any(axis=-2, keepdims=True)
    col = col | ~col.any(axis=-1, keepdims=True)  # If everything is masked, attend to all keys.
    # Let fully masked rows attend to non-padding keys so their outputs stay finite.
    kmask = jnp.where(kmask.any(axis=-1, keepdims=True), kmask, col)
    scale = 1.0 / math.sqrt(D)
    try:
        o = jnp.stack([op(q[l], k[l], v[l], bias[l], kmask[l], scale) for l in range(xs.shape[0])])  # [L, I, H, J, D]
    except Exception as e:  # noqa: BLE001
        why = _unserved(e)
        if why is None:
            raise
        L.fallback(why)
        warn_slower(LEVER, f"can't run one of the model's layers ({why})")
        return _ORIG["triatt"](self, x0, mask0)
    L.serve(f"B{I}xH{H}xS{J}xD{D}" + (f"x{xs.shape[0]}" if xs.shape[0] > 1 else ""))
    if STATE.get("masks"):
        o = jnp.where(ms.any(-1)[:, :, None, None, None], o, _masked_rows(q, k, v, bias, scale))
    o = einops.rearrange(o, "l i h j d -> l i j h d")
    if mha.linear_g is not None:
        g = einops.rearrange(jax.nn.sigmoid(mha.linear_g(xs)), "l i j (h d) -> l i j h d", h=H)
        o = o * g
    out = mha.linear_o(einops.rearrange(o, "l i j h d -> l i j (h d)")).reshape(lead + (I, J, -1))
    if not self.starting:
        out = einops.rearrange(out, "... J I C_in -> ... I J C_in")
    return out
