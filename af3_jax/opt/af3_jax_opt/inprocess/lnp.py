"""Run AlphaFold 3's LayerNorm modules through opt_core's LayerNorm dispatcher.

Outputs differ slightly from upstream. Unsupported calls fall back to the upstream LayerNorm.
"""

import os
import re

ENV_SWITCH = "AF3_JAX_LNP"
REBINDS = ("alphafold3.model.components.haiku_modules:LayerNorm",)
DEFAULT_WORD = "fast"
TIER_WORDS = ("fast", "exact", "big")
FACE = "layer_norm"
UNITS = ("pair", "tmpl", "msa")
UNIT_CHANNELS = {128: "pair", 64: "tmpl_or_msa"}
MIN_C, MAX_C = 32, 1024  # Channel range of the Pallas kernel.
EPS = 1e-5  # Modules with another epsilon keep the upstream LayerNorm.
PREFIX = "[af3-jax-opt]"
_STATE = {
    "installed": False,
    "word": None,
    "stock": None,
    "traced": 0,
    "rows": {},
    "units": {},
    "routed": {},
    "aside": {},
    "uncovered": {},
    "families": None,
}


def wanted(environ=os.environ) -> bool:
    return (environ.get(ENV_SWITCH, "") or "").strip() not in ("", "0")


def word(environ=os.environ) -> str:
    """Return the dispatcher mode or kernel named by AF3_JAX_LNP."""
    v = (environ.get(ENV_SWITCH, "") or "").strip()
    return DEFAULT_WORD if v in ("", "1") else v


def _word(text) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-@") else "_" for ch in str(text))[:60].strip("_") or "unknown"


def _count(table: str, key: str) -> None:
    _STATE[table][key] = _STATE[table].get(key, 0) + 1


def classify(
    *,
    shape,
    create_scale: bool,
    create_offset: bool,
    axis,
    param_axis,
    eps: float,
    upcast: bool,
    is_16bit: bool,
    scope: str = "",
    measured=None,
):
    """Decide whether a call can use the kernel.

    Returns (unit, serve.layer_norm kwargs, None) or (None, None, reason).
    """
    shape = tuple(int(s) for s in shape)
    nd = len(shape)
    if not (create_scale and create_offset):
        return None, None, "adaptive"
    ax = tuple(sorted((a % nd) if nd else a for a in (axis if isinstance(axis, (tuple, list)) else (axis,))))
    if nd and ax != (nd - 1,):
        return None, None, "axis"
    if param_axis:
        pa = tuple(
            (a % nd) if nd else a for a in (param_axis if isinstance(param_axis, (tuple, list)) else (param_axis,))
        )
        if pa != (nd - 1,):
            return None, None, "axis"
    if abs(float(eps) - EPS) > 1e-12:
        return None, None, "eps"
    if is_16bit and not upcast:
        return None, None, "no_upcast"
    if nd < 3:
        return None, None, "rank"
    C = shape[-1]
    if C < MIN_C or C > MAX_C or (C & (C - 1)) or C not in UNIT_CHANNELS:
        return None, None, "channels"
    square = shape[-2] == shape[-3]
    scope_l = (scope or "").lower()
    is_msa_scope = ("msa" in scope_l) and ("pair" not in scope_l.rsplit("/", 1)[-1])
    if C == 128:
        if not square:
            return None, None, "rows"
        return "pair", {"unit": "pair", "n_tokens": shape[-2]}, None
    if square and not is_msa_scope:
        kw = {"unit": "tmpl", "n_tokens": shape[-2]}
        if nd >= 4 and measured is not None and ("tmpl_c%d_t%d" % (C, shape[-4])) in measured:
            kw["t"] = shape[-4]
        return "tmpl", kw, None
    if not square and not is_msa_scope and "template" in scope_l:
        return None, None, "rows"
    S = shape[-3]
    return "msa", {"unit": "msa", "n_tokens": shape[-2], "n_seq": msa_depth(C, S, measured)}, None


def msa_depth(C: int, S: int, measured=None) -> int:
    """Round S up to an MSA depth in the tuning table, capped at the largest, or keep S if none."""
    depths = []
    for f in measured or ():
        m = re.match(r"^msa_c%d_s(\d+)$" % int(C), f)
        if m:
            depths.append(int(m.group(1)))
    if not depths:
        return int(S)
    at_or_above = sorted(d for d in depths if d >= int(S))
    return at_or_above[0] if at_or_above else max(depths)


def refusal_word(exc) -> str:
    row, kind = getattr(exc, "row", None), getattr(exc, "kind", None)
    return f"{row or 'none'}:{kind}" if kind else type(exc).__name__


def _families():
    if _STATE["families"] is None:
        try:
            from opt_core.kernels import pallas as P

            _STATE["families"] = tuple(P.families("ln"))
        except Exception:  # noqa: BLE001
            _STATE["families"] = ()
    return _STATE["families"]


def _platform_ok() -> bool:
    try:
        import jax

        return jax.default_backend() == "gpu"
    except Exception:  # noqa: BLE001
        return False


def _stock_formula(self, x, scale, offset):
    """Apply haiku's LayerNorm formula using parameters already fetched."""
    import jax
    import jax.numpy as jnp

    dtype = x.dtype
    xf = x.astype(jnp.float32) if dtype in (jnp.bfloat16, jnp.float16) else x
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    if bool(getattr(self, "use_fast_variance", True)):
        var = jnp.maximum(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) - jnp.square(mean), 0.0)
    else:
        var = jnp.var(xf, axis=-1, keepdims=True)
    y = (xf - mean) * jax.lax.rsqrt(var + float(getattr(self, "eps", EPS))) * scale.astype(xf.dtype) + offset.astype(
        xf.dtype
    )
    return y.astype(dtype)


def _lnp_call(self, x, stock_call):
    """Run one LayerNorm call through opt_core, or fall back if unsupported."""
    import haiku as hk
    import jax.numpy as jnp

    dtype = x.dtype
    is16 = dtype in (jnp.bfloat16, jnp.float16)
    unit, kw, why = classify(
        shape=x.shape,
        create_scale=bool(getattr(self, "_temp_create_scale", False)),
        create_offset=bool(getattr(self, "_temp_create_offset", False)),
        axis=getattr(self, "axis", -1),
        param_axis=getattr(self, "param_axis", None),
        eps=getattr(self, "eps", EPS),
        upcast=bool(getattr(self, "upcast", True)),
        is_16bit=is16,
        scope=str(getattr(self, "module_name", "") or ""),
        measured=_families(),
    )
    if why is None and dtype not in (jnp.bfloat16, jnp.float32):
        why = "dtype_" + jnp.dtype(dtype).name
    if why is None and not _platform_ok():
        why = "platform"
    if why is not None:
        _count("routed", _word(why))
        return stock_call(self, x)
    from opt_core.kernels import pallas as P
    from opt_core.kernels.pallas import Refusal
    from opt_core.kernels.pallas import serve as PS

    C = int(x.shape[-1])
    pdtype = jnp.float32 if is16 else dtype  # Match upstream parameter dtype: f32 for upcast 16-bit inputs.
    scale = hk.get_parameter("scale", (C,), pdtype, init=self.scale_init)
    offset = hk.get_parameter("offset", (C,), pdtype, init=self.offset_init)
    w = _STATE["word"] or word()
    fam, sel = None, None
    try:
        fam = P.family("ln", unit=kw["unit"], c=C, n_seq=kw.get("n_seq"), t=kw.get("t"))
        if w in TIER_WORDS:
            sel = PS.resolve("ln", fam, x.dtype, int(kw["n_tokens"]), word=w, direction="fwd")
    except Refusal as e:
        _count("aside", _word(refusal_word(e)))
        return _stock_formula(self, x, scale, offset)
    if sel is not None and getattr(sel, "cell_key", None) is None:
        _count("uncovered", _word(fam))
    before = {k: v for k, v in PS.COUNTS.items() if k.startswith(f"served:{FACE}:")}
    try:
        out = PS.layer_norm(
            x, scale.astype(jnp.float32), offset.astype(jnp.float32), word=w, direction="fwd", selection=sel, **kw
        )
    except Refusal as e:
        _count("aside", _word(refusal_word(e)))
        return _stock_formula(self, x, scale, offset)
    except NotImplementedError as e:
        _count("aside", "trace_" + type(e).__name__)
        return _stock_formula(self, x, scale, offset)
    served = [
        k.split(":", 2)[2] for k, v in PS.COUNTS.items() if k.startswith(f"served:{FACE}:") and v > before.get(k, 0)
    ]
    _STATE["traced"] += 1
    _count("rows", _word(served[0] if served else w))
    _count("units", unit)
    return out.astype(dtype)


def _make_class(A):
    """Return a kernel-backed subclass of `A` with the same Haiku parameter names."""
    stock_call = A.__call__

    class LayerNorm(A):  # noqa: D101
        __wrapped__ = A
        _stock_cls = A

        def __call__(self, x):
            return _lnp_call(self, x, stock_call)

    LayerNorm.__qualname__ = "LayerNorm"
    LayerNorm.__module__ = A.__module__
    return LayerNorm


def install() -> bool:
    """Replace haiku_modules.LayerNorm with the kernel-backed subclass."""
    if _STATE["installed"]:
        return True
    from alphafold3.model.components import haiku_modules as HM
    from opt_core.kernels.pallas import serve as PS  # noqa: F401

    _STATE["word"] = word()
    _STATE["stock"] = HM.LayerNorm
    HM.LayerNorm = _make_class(HM.LayerNorm)
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        from alphafold3.model.components import haiku_modules as HM

        HM.LayerNorm = _STATE["stock"]
        _STATE["installed"] = False


def report() -> dict:
    return {
        "installed": _STATE["installed"],
        "word": _STATE["word"] or word(),
        "traced": _STATE["traced"],
        "rows": dict(_STATE["rows"]),
        "units": dict(_STATE["units"]),
        "routed": dict(_STATE["routed"]),
        "aside": dict(_STATE["aside"]),
        "uncovered": dict(_STATE["uncovered"]),
    }


def line(rep=None) -> str:
    r = report() if rep is None else rep
    j = lambda d: ",".join(f"{k}:{v}" for k, v in sorted((d or {}).items())) or "none"  # noqa: E731
    served = str(r["traced"]) if r.get("installed") else "off"
    return (
        f"{PREFIX} LNP served={served} word={r.get('word') or 'none'} rows={j(r.get('rows'))} "
        f"units={j(r.get('units'))} routed={j(r.get('routed'))} aside={j(r.get('aside'))} "
        f"uncovered={j(r.get('uncovered'))}"
    )
