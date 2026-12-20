"""Run Boltz-2's pair track in bfloat16 inside joltz's float32 pairformer blocks.

The `configure()` spec selects sub-layers: `tm` (triangle multiplication), `ta` (triangle attention)
and `tz` (transition). `carry` keeps the pair activation in bfloat16 between blocks, and `msa` also
covers the MSA and template pair blocks. Residuals are summed in float32.

Upstream runs its trunk in bf16 autocast, as in `boltz/main.py predict:
Trainer(precision="bf16-mixed")`. The sequence attention bias reads the float32 pair activation, as
in upstream's `z.float()`. Without the flashattn kernel, triangle attention computes its softmax in
the logits' dtype, as in upstream's `softmax_no_cast`.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, Optional

LEVER = "P7"
NAME = "halfpair"
MODULE = "mosaic.fast.halfpair"
TOKENS = ("tm", "ta", "tz", "carry", "msa")
ALIASES = {"pf": ("tm", "ta", "tz")}
SETTING = "pf"
SPEC_WORDS = "'stock' | 'pf' | any '+'-joined subset of tm ta tz carry msa (pf = tm+ta+tz), e.g. 'pf+carry'"
ENV_REQUIRED: Dict[str, str] = {}
KLASS = "fast"
DTYPE = "bf16"
LAYOUT_MODULE = "mosaic.fast.trimul_layout"
FUSED_MODULE = "mosaic.fast.trimul_fused"
ATTN_MODULE = "mosaic.fast.flashattn"

STATE: Dict[str, Any] = {
    "installed": False,
    "on": False,
    "spec": None,
    "regions": (),
    "ta_path": "none",
    "trimul": "none",
    "route": None,
}
CENSUS: "collections.Counter[str]" = collections.Counter()
_ORIG: Dict[str, Any] = {}


class Refusal(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


def parse(spec: Optional[str]) -> Dict[str, Any]:
    """Parse a spec such as 'pf+carry' or 'off'."""
    word = (spec or "").strip().lower() or SETTING
    if word in ("stock", "off"):
        return {"on": False, "spec": "stock", "regions": ()}
    got = set()
    for tok in word.split("+"):
        tok = tok.strip()
        if tok in ALIASES:
            got.update(ALIASES[tok])
        elif tok in TOKENS:
            got.add(tok)
        else:
            raise Refusal("unknown_spec", f"{spec!r}: token {tok!r}; words: {SPEC_WORDS}")
    regions = tuple(t for t in TOKENS if t in got)
    if not any(t in regions for t in ("tm", "ta", "tz")):
        raise Refusal("unknown_spec", f"{spec!r} must include at least one of tm, ta, tz or pf")
    return {"on": True, "spec": canonical(regions), "regions": regions}


def canonical(regions) -> str:
    r = tuple(t for t in TOKENS if t in set(regions))
    if not r:
        return "stock"
    head = ["pf"] if all(t in r for t in ALIASES["pf"]) else [t for t in ("tm", "ta", "tz") if t in r]
    return "+".join(head + [t for t in ("carry", "msa") if t in r])


def _half():
    import jax.numpy as jnp

    return jnp.bfloat16


def _cast_module(mod, dtype):
    import equinox as eqx
    import jax

    params, static = eqx.partition(mod, eqx.is_inexact_array)
    return eqx.combine(jax.tree_util.tree_map(lambda a: a.astype(dtype), params), static)


def _cast_arg(a, dtype):
    import jax.numpy as jnp

    if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating):
        return a.astype(dtype)
    return a


def _sub(mod, on: bool, z32, *args, **kwargs):
    """Apply one pair sub-layer, in bfloat16 if `on`, and return float32."""
    import jax.numpy as jnp

    if not on:
        return mod(z32, *args, **kwargs)
    h = _half()
    out = _cast_module(mod, h)(
        z32.astype(h), *[_cast_arg(a, h) for a in args], **{k: _cast_arg(v, h) for k, v in kwargs.items()}
    )
    return out.astype(jnp.float32)


TZ_SLOT: Dict[str, Any] = {"fn": None, "word": "none"}


def set_tz_body(fn, word: Optional[str] = None):
    TZ_SLOT["fn"] = fn
    TZ_SLOT["word"] = (word or getattr(fn, "__module__", "set")) if fn is not None else "none"


def _tz_line(mod, on: bool, z32):
    """Return `z + transition_z(z)`, trying the `set_tz_body` hook first if `on` is true."""
    fn = TZ_SLOT["fn"]
    if on and fn is not None:
        out = fn(_cast_module(mod, _half()), z32)
        if out is not NotImplemented:
            CENSUS["tz_body"] += 1
            return out
    return z32 + _sub(mod, on, z32)


def _regions():
    r = STATE["regions"]
    ta_on = "ta" in r and not str(STATE["ta_path"]).startswith("aside")
    return "tm" in r, ta_on, "tz" in r, "carry" in r, "msa" in r


def _pairformer_layer2_call(self, s, z, mask, pair_mask, *, deterministic: bool = False, key):
    """Run `PairformerLayer2` with the selected pair sub-layers in bfloat16.

    The sequence track is joltz's own lines.
    """
    if not STATE["on"]:
        return _ORIG["pf2_layer"](self, s, z, mask, pair_mask, deterministic=deterministic, key=key)
    import jax.numpy as jnp
    import joltz

    tm, ta, tz, carry, _ = _regions()
    zin = z.dtype
    if carry and zin != _half():
        raise Refusal(
            "carry_bypassed",
            f"`carry` is on, but the block received {zin} pair activations because joltz.Pairformer2.__call__ was "
            f"replaced after {LEVER} was installed. Install {LEVER} after P5.",
        )
    CENSUS[f"pf2:N{z.shape[-2]}:{jnp.dtype(zin).name}"] += 1
    z = z.astype(jnp.float32)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_mul_out, tm, z, pair_mask)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_mul_in, tm, z, pair_mask)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_att_start, ta, z, pair_mask)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key, columnwise=True)
    z = z + dropout * _sub(self.tri_att_end, ta, z, pair_mask)
    z = _tz_line(self.transition_z, tz, z)
    s_normed = self.pre_norm_s(s)
    s = s + self.attention(s=s_normed, z=z, mask=mask, k_in=s_normed)
    s = s + self.transition_s(s)
    s = self.s_post_norm(s)
    return s, z.astype(zin), key


def _noseq_layer_call(self, z, pair_mask, *, key, deterministic=False):
    tm, ta, tz, _, msa = _regions()
    if not (STATE["on"] and msa):
        return _ORIG["noseq_layer"](self, z, pair_mask, key=key, deterministic=deterministic)
    import jax.numpy as jnp
    import joltz

    zin = z.dtype
    CENSUS[f"noseq:N{z.shape[-2]}:{jnp.dtype(zin).name}"] += 1
    z = z.astype(jnp.float32)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_mul_out, tm, z, mask=pair_mask)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_mul_in, tm, z, mask=pair_mask)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_att_start, ta, z, mask=pair_mask)
    dropout, key = joltz.get_dropout_mask(self.dropout, z, not deterministic, key=key)
    z = z + dropout * _sub(self.tri_att_end, ta, z, mask=pair_mask)
    z = _tz_line(self.transition_z, tz, z)
    return z.astype(zin)


def _pairformer2_call(self, s, z, mask, pair_mask, *, key, deterministic=False, **more):
    """Run `Pairformer2`, keeping `z` in bfloat16 between blocks if `carry` is enabled."""
    inner = _ORIG["pf2"]
    _, _, _, carry, _ = _regions()
    if not (STATE["on"] and carry):
        return inner(self, s, z, mask, pair_mask, key=key, deterministic=deterministic, **more)
    zin = z.dtype
    CENSUS[f"carry:N{z.shape[-2]}"] += 1
    s, z = inner(self, s, z.astype(_half()), mask, pair_mask, key=key, deterministic=deterministic, **more)
    return s, z.astype(zin)


def _module(name):
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _engage_trimul_route():
    """Send bfloat16 triangle multiplications to XLA if the current kernel supports only float32."""
    TL = _module(LAYOUT_MODULE)
    if TL is None or not TL.installed() or not TL.STATE.get("on"):
        return "stock_body"
    prev_body, prev_word = TL.STATE.get("body"), TL.STATE.get("body_word", "xla")
    if prev_body is None:
        return "f6_xla"
    if "bfloat16" in tuple(getattr(prev_body, "__serves_dtypes__", ("float32",))):
        return f"f8_{prev_word}"
    import jax.numpy as jnp

    def routed(module, x, mask, direction):
        if x.dtype != jnp.float32:
            CENSUS["trimul_bf16_xla"] += 1
            return TL.trimul_cmajor(module, x, mask, direction)
        return prev_body(module, x, mask, direction)

    routed.__halfpair_route__ = True
    STATE["route"] = (prev_body, prev_word)
    TL.set_body(routed, word=f"p7route:{prev_word}")
    return f"route_{prev_word}"


def _release_trimul_route():
    r = STATE.get("route")
    if not r:
        return
    TL = _module(LAYOUT_MODULE)
    STATE["route"] = None
    if TL is None or not TL.installed():
        return
    cur = TL.STATE.get("body")
    # Restore the saved implementation only if our wrapper is still installed, since the fused
    # trimul may have replaced it.
    if getattr(cur, "__halfpair_route__", False):
        TL.set_body(r[0], word=r[1])


def _resolve_ta_path(regions) -> str:
    """Choose the bf16 triangle attention path, probing the flashattn op once."""
    if "ta" not in regions:
        return "off"
    FA = _module(ATTN_MODULE)
    if FA is None or not FA._ORIG or FA.STATE.get("op") is None:
        return "stock_body"
    try:
        import jax
        import jax.numpy as jnp

        op = FA.STATE["op"]
        native = getattr(op, "layout", "kernel") == "native"
        B, H, S, D = 2, 4, 32, 32
        shp = (B, S, H, D) if native else (B, H, S, D)
        q = jnp.ones(shp, jnp.bfloat16)
        bias = jnp.zeros((H, S, S), jnp.bfloat16)
        km = jnp.ones((B, S), bool)
        jax.grad(lambda q_: op(q_, q, q, bias, km, 0.1).astype(jnp.float32).sum())(q).block_until_ready()
        return "k1_pallas"
    except Exception as e:  # noqa: BLE001
        why = getattr(e, "reason", None) or getattr(e, "kind", None) or type(e).__name__
        return "aside:k1_pallas_" + "_".join(str(why).split())[:40]


def _check_msa_vs_f8(regions):
    if "msa" not in regions:
        return
    TF = _module(FUSED_MODULE)
    # With `msa`, a float32-only fused trimul may never run, so its gate() would raise.
    if (
        TF is not None
        and TF.STATE.get("installed")
        and TF.STATE.get("on")
        and "bfloat16" not in (TF.serves_dtypes() if callable(getattr(TF, "serves_dtypes", None)) else ())
    ):
        raise Refusal("msa_starves_f8", "with `msa` on, F8 would have nothing to run. Set F8=stock, or drop `msa`.")


def _clear_trace_caches():
    try:
        import jax

        jax.clear_caches()
    except Exception:  # noqa: BLE001
        pass
    try:
        import equinox as eqx

        eqx.clear_caches()
    except Exception:  # noqa: BLE001
        pass


def install():
    """Patch joltz's pairformer calls.

    If `memlevers` is also used, install it first.
    """
    if _ORIG:
        raise RuntimeError(f"{NAME}.install() was already called. Call uninstall() first.")
    import joltz

    _ORIG["pf2_layer"] = joltz.PairformerLayer2.__call__
    _ORIG["noseq_layer"] = joltz.PairformerNoSeqLayer.__call__
    _ORIG["pf2"] = joltz.Pairformer2.__call__
    joltz.PairformerLayer2.__call__ = _pairformer_layer2_call
    joltz.PairformerNoSeqLayer.__call__ = _noseq_layer_call
    joltz.Pairformer2.__call__ = _pairformer2_call
    STATE["installed"] = True
    return sorted(_ORIG)


def installed() -> bool:
    return bool(_ORIG)


def uninstall():
    _release_trimul_route()
    if _ORIG:
        import joltz

        joltz.PairformerLayer2.__call__ = _ORIG.pop("pf2_layer")
        joltz.PairformerNoSeqLayer.__call__ = _ORIG.pop("noseq_layer")
        joltz.Pairformer2.__call__ = _ORIG.pop("pf2")
    STATE.update(installed=False, on=False, spec=None, regions=(), ta_path="none", trimul="none", route=None)
    CENSUS.clear()
    _clear_trace_caches()


def configure(spec: Optional[str] = None) -> Dict[str, Any]:
    """Apply a spec and return `describe()`.

    Call before the loss is traced. Clears the JAX and equinox trace caches so jitted functions retrace.
    """
    cfg = parse(spec)
    if not installed():
        if cfg["on"]:
            raise Refusal("not_installed", f"configure({spec!r}) before install()")
        STATE.update(on=False, spec="stock", regions=())
        return describe()
    _release_trimul_route()
    CENSUS.clear()
    if not cfg["on"]:
        STATE.update(on=False, spec="stock", regions=(), ta_path="none", trimul="none")
        _clear_trace_caches()
        return describe()
    _check_msa_vs_f8(cfg["regions"])
    ta_path = _resolve_ta_path(cfg["regions"])
    trimul = _engage_trimul_route() if "tm" in cfg["regions"] else "off"
    STATE.update(on=True, spec=cfg["spec"], regions=cfg["regions"], ta_path=ta_path, trimul=trimul)
    _clear_trace_caches()
    return describe()


def _token(v) -> str:
    s = "_".join(str(v).split())
    return s if s else "none"


def describe() -> Dict[str, Any]:
    r = set(STATE["regions"]) if STATE["on"] else set()
    ta_word = (
        "off"
        if "ta" not in r
        else ("on" if not str(STATE["ta_path"]).startswith("aside") else _token(STATE["ta_path"]))
    )
    return {
        "spec": STATE["spec"] if STATE["spec"] else ("stock" if installed() else "none"),
        "on": bool(STATE["on"]),
        "tm": "on" if "tm" in r else "off",
        "ta": ta_word,
        "tz": "on" if "tz" in r else "off",
        "carry": DTYPE if "carry" in r else "f32",
        "msa": "on" if "msa" in r else "off",
        "dtype": DTYPE if r else "f32",
        "accumulate": "f32",
        "residual": "f32",
        "seq_track": "f32",
        "layernorm_stats": "f32",
        "ta_path": _token(STATE["ta_path"]),
        "trimul": _token(STATE["trimul"]),
        "blocks_traced": int(sum(v for k, v in CENSUS.items() if k.startswith(("pf2:", "noseq:")))),
        "trimul_bf16_xla": int(CENSUS.get("trimul_bf16_xla", 0)),
        "tz_body": _token(TZ_SLOT["word"]),
        "tz_body_calls": int(CENSUS.get("tz_body", 0)),
        "upstream": "boltz2_bf16-mixed_trunk",
        "impl": MODULE,
        "origin": "kit",
    }


def census() -> Dict[str, int]:
    return dict(CENSUS)


def emit_line(tag: str = "") -> str:
    blocks = (
        "+".join(f"{k}={v}" for k, v in sorted(CENSUS.items()) if k.startswith(("pf2:", "noseq:", "carry:"))) or "none"
    )
    line = (
        f"[mosaic-opt] HALFPAIR tag={_token(tag) if tag else 'none'} lever={LEVER} spec={STATE['spec'] or 'stock'} "
        f"blocks={blocks} trimul_bf16_xla={CENSUS.get('trimul_bf16_xla', 0)} ta_path={_token(STATE['ta_path'])} "
        f"trimul={_token(STATE['trimul'])} tz_body={_token(TZ_SLOT['word'])}:{CENSUS.get('tz_body', 0)}"
    )
    print(line, flush=True)
    return line


def gate():
    """Raise if enabled but no pairformer block was traced."""
    if not STATE["on"]:
        return
    if describe()["blocks_traced"] == 0:
        raise Refusal("nothing_served", f"{LEVER} is on ({STATE['spec']}), but no pairformer block used it")


PATCHED = ("joltz.PairformerLayer2.__call__", "joltz.PairformerNoSeqLayer.__call__", "joltz.Pairformer2.__call__")
