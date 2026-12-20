"""Runs AlphaFold 3's triangle attention core on opt_core kernels.

Outputs are not bit-identical to upstream. Mode `exact` keeps upstream attention.
"""

import os

ENV_SWITCH = "AF3_JAX_TRIATT_XLA"
DEFAULT_WORD = "fast"
TIER_WORDS = ("fast", "exact", "big")  # Mirrors TIER_WORDS in opt_core.kernels.pallas.
BRIDGE_ROW = "triattn_xla"
FACE = "attention"
REBINDS = ("alphafold3.model.network.modules:GridSelfAttention",)
LAYOUT = "BNSHD"
_STATE = {
    "installed": False,
    "traced": 0,
    "rows": {},
    "sites": {},
    "aside": {},
    "stock": None,
    "cls": None,
    "word": None,
}


def wanted(environ=os.environ) -> bool:
    return environ.get(ENV_SWITCH, "") not in ("", "0")


def word(environ=os.environ) -> str:
    v = (environ.get(ENV_SWITCH, "") or "").strip()
    return DEFAULT_WORD if v in ("", "1") else v


def _word(text: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-@") else "_" for ch in str(text))[:60].strip("_") or "unknown"


def _aside(reason: str) -> None:
    key = _word(reason)
    _STATE["aside"][key] = _STATE["aside"].get(key, 0) + 1


def refusal_word(exc) -> str:
    row, kind = getattr(exc, "row", None), getattr(exc, "kind", None)
    if kind:
        return f"{row or 'none'}:{kind}"
    reasons = getattr(exc, "reasons", None) or {}
    if reasons:
        row, why = next(iter(reasons.items()))
        return f"{row}:{_word(str(why).split('(')[0].strip())[:40]}"
    return type(exc).__name__


def attention_core(q, k, v, bias, mask, *, site: str):
    """Return softmax(q k^T / sqrt(D) + bias) v, or None to fall back.

    q, k, v: [N, S, H, D] bf16. bias: [H, S, S] or [1, H, S, S]. mask: [N, S] bool, True = attend.
    """
    import jax.numpy as jnp
    from opt_core.kernels import pallas as P
    from opt_core.kernels.pallas import Refusal
    from opt_core.kernels.pallas import serve as PS

    if q.dtype != jnp.bfloat16:
        _aside(f"dtype:{q.dtype}")
        return None
    if q.ndim != 4 or bias.ndim not in (3, 4) or mask is None or mask.ndim != 2:
        _aside(f"rank:q{q.ndim}b{bias.ndim}")
        return None
    N, S, H, D = (int(x) for x in q.shape)
    w = _STATE["word"] or word()
    kind = "tmpl" if H * D <= 64 else "tri"  # The template stack has 64 channels and the pair stack has 128.
    bias3 = bias if bias.ndim == 3 else bias.reshape(bias.shape[-3:])
    keys = mask > 0 if mask.dtype != jnp.bool_ else mask
    try:
        sel = PS.resolve(
            "attn",
            P.family("attn", kind=kind, heads=H, head_dim=D),
            q.dtype,
            S,
            word=w,
            direction="fwd",
            key_masked=True,
        )
    except Refusal as e:
        _aside(refusal_word(e))
        return None
    arm = None
    out = None
    # Call triattn_xla directly in BNSHD layout, avoiding transposes.
    if sel.row == BRIDGE_ROW and not (sel.config or {}).get("vjp"):
        from opt_core.kernels import triattn_xla as TX

        try:
            out, row = TX.triangle_attention(
                q, k.astype(q.dtype), v.astype(q.dtype), bias3, keys.astype(jnp.uint8), layout=LAYOUT, return_row=True
            )
            arm = f"{BRIDGE_ROW}.{row}"
            PS.COUNTS[f"served:{FACE}:{BRIDGE_ROW}"] = PS.COUNTS.get(f"served:{FACE}:{BRIDGE_ROW}", 0) + 1
        except TX.Refused:
            out = None
        except NotImplementedError as e:
            _aside("trace:" + type(e).__name__)
            return None
    if out is None:
        before = {k_: v_ for k_, v_ in PS.COUNTS.items() if k_.startswith(f"served:{FACE}:")}
        try:
            out = PS.attention(
                q, k, v, bias3, keys, None, word=w, kind=kind, direction="fwd", layout="BSHD", selection=sel
            )
        except Refusal as e:
            _aside(refusal_word(e))
            return None
        except NotImplementedError as e:
            _aside("trace:" + type(e).__name__)
            return None
        served = [
            k_.split(":", 2)[2]
            for k_, v_ in PS.COUNTS.items()
            if k_.startswith(f"served:{FACE}:") and v_ > before.get(k_, 0)
        ]
        arm = served[0] if served else (sel.arm or w)
    _STATE["traced"] += 1
    _STATE["rows"][arm] = _STATE["rows"].get(arm, 0) + 1
    _STATE["sites"][site] = _STATE["sites"].get(site, 0) + 1
    return out.astype(q.dtype)


def _make_class(stock_ga, modules):
    """Return a GridSelfAttention subclass whose attention core calls opt_core.

    Apart from the attention call, every other line is upstream's (alphafold3/model/network/modules.py).
    """
    import haiku as hk
    import jax
    import jax.numpy as jnp

    hm = modules.hm

    class XlaGridSelfAttention(stock_ga):
        __wrapped__ = stock_ga

        def triatt_xla_core(self, q, k, v, bias, mask, site="fused"):
            """Run the attention core for FlashPairformer's fused block, which calls this method by name."""
            return attention_core(q, k, v, bias, mask, site=site)

        @hk.transparent
        def _attention(self, act, mask, bias):
            num_channels = act.shape[-1]
            assert num_channels % self.config.num_head == 0
            # Triton requires a minimum dimension of 16 for doing matmul
            qkv_dim = max(num_channels // self.config.num_head, 16)
            qkv_shape = (self.config.num_head, qkv_dim)
            q = hm.Linear(qkv_shape, use_bias=False, name="q_projection", transpose_weights=True)(act)
            k = hm.Linear(qkv_shape, use_bias=False, name="k_projection", transpose_weights=True)(act)
            v = hm.Linear(qkv_shape, use_bias=False, name="v_projection")(act)
            weighted_avg = None
            if q.ndim == 4 and mask is not None and mask.ndim == 4:
                weighted_avg = attention_core(
                    q, k, v, bias, jnp.reshape(mask, (mask.shape[0], mask.shape[-1])) > 0, site="module"
                )
            else:
                _aside(f"rank:q{q.ndim}")
            if weighted_avg is None:  # Fall back to upstream attention.
                weighted_avg = modules.tokamax.dot_product_attention(
                    q,
                    k,
                    v,
                    mask=mask,
                    bias=jnp.expand_dims(bias, 0),
                    implementation=self.global_config.flash_attention_implementation,
                )
            weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))
            gate_values = hm.Linear(
                self.config.num_head * qkv_dim,
                bias_init=1.0,
                initializer="zeros",
                transpose_weights=True,
                name="gating_query",
            )(act)
            weighted_avg *= jax.nn.sigmoid(gate_values)
            return hm.Linear(num_channels, initializer=self.global_config.final_init, name="output_projection")(
                weighted_avg
            )

    XlaGridSelfAttention.__name__ = XlaGridSelfAttention.__qualname__ = "XlaGridSelfAttention"
    return XlaGridSelfAttention


def install() -> bool:
    """Replace GridSelfAttention with a subclass that calls opt_core.

    Call this before importing FlashPairformer, which subclasses GridSelfAttention at import time.
    """
    if _STATE["installed"]:
        return True
    import alphafold3.model.network.modules as modules
    from opt_core.kernels.pallas import serve as PS  # noqa: F401
    from opt_core.kernels import triattn_xla as TX  # noqa: F401

    _STATE["word"] = word()
    _STATE["stock"] = modules.GridSelfAttention
    _STATE["cls"] = _make_class(modules.GridSelfAttention, modules)
    modules.GridSelfAttention = _STATE["cls"]
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        import alphafold3.model.network.modules as modules

        modules.GridSelfAttention = _STATE["stock"]
        _STATE["installed"] = False


def report() -> dict:
    core = {}
    try:
        from opt_core.kernels import triattn_xla as TX
        from opt_core.kernels.pallas import serve as PS

        r = TX.report()
        pr = PS.report()
        core = {
            "version": r.get("version"),
            "counts": r.get("counts"),
            "levers_off": r.get("levers_off"),
            "last_refusal": r.get("last_refusal"),
            "launcher": (r.get("launcher") or {}).get("api")
            if isinstance(r.get("launcher"), dict)
            else r.get("launcher"),
            "provider_counts": {
                k: v for k, v in (pr.get("counts") or {}).items() if f":{FACE}:" in k or k.startswith("refused:")
            },
        }
    except Exception as e:  # noqa: BLE001
        core = {"error": f"{type(e).__name__}: {e}"}
    return {
        "installed": _STATE["installed"],
        "word": _STATE["word"] or word(),
        "traced": _STATE["traced"],
        "rows": dict(_STATE["rows"]),
        "sites": dict(_STATE["sites"]),
        "aside": dict(_STATE["aside"]),
        "core": core,
    }
