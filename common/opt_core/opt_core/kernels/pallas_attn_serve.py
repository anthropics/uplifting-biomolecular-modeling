"""Pallas flash attention with per-head pair bias and key mask for haiku models.

The kernel is in package `opt_core/kernels/pallas_attn/`: `af2_flash_pallas.py` + NOTICE.
Inputs are heads-major: q, k, v [B, H, S, D], pair bias [H, S_q, S_k] and key mask [B, S_k].

The replacement `Attention` class uses upstream's parameters and einsums for the projections, gating
and output projection.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..counters import Ledger
from ..report import emit

NAME = "pallas_attn"
FAMILY = "F1"
LEVER = "F1.pallas_attn"
CLASS_OF_RECORD = "fast"  # Summation order differs from upstream, so results can differ slightly.
KERNEL_FILE = "af2_flash_pallas"
JAX_FLOOR: Tuple[int, int, int] = (0, 5, 0)  # Older jax lacks the Pallas Triton lowering the kernel uses.
JAX_TESTED: Tuple[str, ...] = ("0.5.3", "0.6.0")
MIN_HEAD_DIM = 16  # Triton dot operands need a dimension of at least 16.
MASKED_BIAS_THRESHOLD = -1e8  # Upstream mask bias is 1e9 * (mask - 1).

BACKEND_NOT_GPU = "backend_not_gpu"
NO_PAIR_BIAS = "no_pair_bias"
KEY_DIM_NE_VALUE_DIM = "key_dim_ne_value_dim"
HEAD_DIM_LT_16 = "head_dim_lt_16"
PALLAS_API_REMOVED = "pallas_api_removed"
PALLAS_API = ("pallas_call", "BlockSpec")
PALLAS_IO_API = ("load", "store")
BELOW_KEYS_RULE = "below_keys_rule"
PADDED_HEAD_DIM_SUFFIX = "p16"
BIAS_FORM = "bias_form"
BELOW_SIZE_RULE = "below_size_rule"
KERNEL_UNAVAILABLE = "kernel_unavailable"


class Refusal(RuntimeError):
    def __init__(self, kind: str, detail: str = ""):
        self.kind = kind
        self.detail = detail
        super().__init__(f"{NAME}: {kind}" + (f" — {detail}" if detail else ""))


def _vtuple(v: str) -> Tuple[int, ...]:
    out = []
    for part in str(v).split("+", 1)[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out) or (0,)


_PROBE: Optional[Dict[str, Any]] = None
_KMOD = None
_LOCK = threading.Lock()


def probe(refresh: bool = False, require_gpu: bool = True) -> Dict[str, Any]:
    global _PROBE
    if _PROBE is not None and not refresh and _PROBE.get("require_gpu") == require_gpu:
        return dict(_PROBE)
    out: Dict[str, Any] = {
        "ok": False,
        "kind": None,
        "detail": "",
        "jax": None,
        "jaxlib": None,
        "backend": None,
        "tested": False,
        "require_gpu": require_gpu,
    }

    def done() -> Dict[str, Any]:
        global _PROBE
        _PROBE = out
        return dict(out)

    try:
        import jax  # noqa: WPS433

        out["jax"] = getattr(jax, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        out.update(kind="jax_missing", detail=repr(e)[:200])
        return done()
    try:
        import jaxlib  # noqa: WPS433

        out["jaxlib"] = getattr(jaxlib, "__version__", None) or getattr(
            getattr(jaxlib, "version", None), "__version__", "?"
        )
    except Exception:  # noqa: BLE001
        out["jaxlib"] = None
    if _vtuple(out["jax"]) < JAX_FLOOR:
        out.update(
            kind="jax_older_than_floor",
            detail=f"jax {out['jax']} is too old, expected jax >= {'.'.join(map(str, JAX_FLOOR))}",
        )
        return done()
    out["tested"] = out["jax"] in JAX_TESTED
    try:
        from jax.experimental import pallas as _pl  # noqa: F401
        from jax.experimental.pallas import triton as _plgpu  # noqa: F401
    except Exception as e:  # noqa: BLE001
        out.update(kind="pallas_missing", detail=repr(e)[:200])
        return done()
    missing = [n for n in PALLAS_API if not hasattr(_pl, n)] + [
        n for n in PALLAS_IO_API if not (hasattr(_pl, n) or hasattr(_plgpu, n))
    ]
    if missing:
        out.update(
            kind=PALLAS_API_REMOVED,
            detail=f"jax {out['jax']}: jax.experimental.pallas is missing {missing} (tested on {sorted(JAX_TESTED)})",
        )
        return done()
    try:
        out["backend"] = jax.default_backend()
    except Exception as e:  # noqa: BLE001
        out["backend"] = f"unknown:{e!r}"[:60]
    if require_gpu and out["backend"] != "gpu":
        out.update(
            kind=BACKEND_NOT_GPU, detail=f"jax backend is {out['backend']!r}, but the Pallas kernel requires a GPU"
        )
        return done()
    try:
        _load_kernel()
    except Refusal as r:
        out.update(kind=r.kind, detail=r.detail)
        return done()
    out["ok"] = True
    return done()


def require(require_gpu: bool = True) -> Dict[str, Any]:
    """Return the probe result, or raise if the kernel can't run."""
    p = probe(require_gpu=require_gpu)
    if not p["ok"]:
        raise Refusal(p["kind"] or "kernel_import_failed", p["detail"])
    return p


def _core_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), NAME)


def _routed_names() -> List[str]:
    from . import routed

    return list(routed())


def _load_kernel():
    """Import the bundled kernel module once per process.

    Raises if a top-level `af2_flash_pallas` from another directory is already imported.
    """
    global _KMOD
    if _KMOD is not None:
        return _KMOD
    with _LOCK:
        if _KMOD is not None:
            return _KMOD
        loose = sys.modules.get(KERNEL_FILE)
        if loose is not None:
            where = os.path.dirname(os.path.abspath(getattr(loose, "__file__", "") or ""))
            if where != os.path.abspath(_core_dir()):
                raise Refusal(
                    "twin_loaded",
                    f"a module named {KERNEL_FILE} is already imported from {where} (import or route {NAME} instead)",
                )
        try:
            pkg_name = NAME if (NAME in sys.modules or NAME in _routed_names()) else __package__ + "." + NAME
            mod = importlib.import_module(pkg_name + "." + KERNEL_FILE)
        except Refusal:
            raise
        except Exception as e:  # noqa: BLE001
            raise Refusal("kernel_import_failed", repr(e)[:300])
        for fn in ("make_flash_attention", "flash_attention", "attention_af2", "reference_attention"):
            if not hasattr(mod, fn):
                raise Refusal("kernel_import_failed", f"{getattr(mod, '__file__', '?')} is missing {fn}")
        _KMOD = mod
        return mod


def kernel_module(require_gpu: bool = False):
    require(require_gpu=require_gpu)
    return _load_kernel()


def kernel_origin() -> str:
    try:
        mod = kernel_module(require_gpu=False)
    except Refusal as r:
        return f"unavailable:{r.kind}"
    here = os.path.dirname(os.path.abspath(getattr(mod, "__file__", "") or ""))
    return "core" if here == os.path.abspath(_core_dir()) else "kit"


def kernel_impl() -> str:
    try:
        with open(getattr(kernel_module(require_gpu=False), "__file__"), "rb") as fh:
            return f"{NAME}@{hashlib.sha256(fh.read()).hexdigest()[:8]}"
    except Exception:  # noqa: BLE001
        return f"{NAME}@unavailable"


def dq_modes() -> tuple:
    K = kernel_module(require_gpu=False)
    d = K.DQ_MODE_DEFAULT
    return (d,) + tuple(w for w in K.DQ_MODES if w != d)


def dbias_modes() -> tuple:
    K = kernel_module(require_gpu=False)
    d = K.DBIAS_MODE_DEFAULT
    return (d,) + tuple(w for w in K.DBIAS_MODES if w != d)


def bwd_f32_precisions() -> tuple:
    K = kernel_module(require_gpu=False)
    d = K.F32_PRECISION_DEFAULT
    return (d,) + tuple(w for w in K.BWD_F32_PRECISIONS if w != d)


def f32_precisions() -> tuple:
    K = kernel_module(require_gpu=False)
    d = K.F32_PRECISION_DEFAULT
    return (d,) + tuple(p for p in K.F32_PRECISIONS if p != d)


def __getattr__(name):
    if name == "F32_PRECISIONS":
        return kernel_module(require_gpu=False).F32_PRECISIONS
    raise AttributeError(name)


def describe_op(op) -> dict:
    return kernel_module(require_gpu=False).describe_op(op)


def make_flash_attention(**knobs):
    return kernel_module().make_flash_attention(**knobs)


def flash_attention(q, k, v, pair_bias, key_mask, scale):
    return kernel_module().flash_attention(q, k, v, pair_bias, key_mask, float(scale))


def pad_head_dim(q, k, v):
    """Zero-pad the head dim to MIN_HEAD_DIM and return (q, k, v, original value dim).

    Callers must compute the softmax scale from the original key dim.
    """
    import jax.numpy as jnp  # noqa: WPS433

    dq, dv = int(q.shape[-1]), int(v.shape[-1])
    if dq >= MIN_HEAD_DIM and dv >= MIN_HEAD_DIM:
        return q, k, v, dv

    def pad(x):
        p = MIN_HEAD_DIM - int(x.shape[-1])
        return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, p)]) if p > 0 else x

    return pad(q), pad(k), pad(v), dv


def attention_core(q, k, v, mask_bias, nonbatched_bias, scale, impl=None, pad_head_dim_below_min: bool = False):
    """Compute attention with the kernel instead of upstream's einsum and softmax.

    q, k, v are [B, H, S, D].
    """
    mod = kernel_module()
    dv = int(v.shape[-1])
    if pad_head_dim_below_min:
        q, k, v, dv = pad_head_dim(q, k, v)
    mask_bias = mod.jnp.broadcast_to(mask_bias, (len(q), 1, 1, k.shape[2]))
    out = mod.attention_af2(
        q, k, v, mask_bias, nonbatched_bias, scale, impl=impl if impl is not None else mod.flash_attention
    )
    return out if int(out.shape[-1]) == dv else out[..., :dv]


def reference_attention(q, k, v, pair_bias, key_mask, scale, precision=None):
    return kernel_module(require_gpu=False).reference_attention(
        q, k, v, pair_bias, key_mask, scale, precision=precision
    )


def ineligible(
    head_dim_q: int,
    head_dim_v: int,
    has_pair_bias: bool,
    mask_bias_shape: Optional[Sequence[int]] = None,
    all_calls: bool = True,
    n_queries: Optional[int] = None,
    min_tokens: int = 0,
    backend: Optional[str] = None,
    n_keys: Optional[int] = None,
    min_keys: int = 0,
    pad_head_dim: bool = False,
) -> Optional[str]:
    """Return why a call can't use the kernel, or None if it can."""
    p = probe()
    if not p["ok"] and p["kind"] not in (None, BACKEND_NOT_GPU):
        return str(p["kind"])
    if backend is None:
        backend = p.get("backend")
    if backend != "gpu":
        return BACKEND_NOT_GPU
    if not has_pair_bias and not all_calls:
        return NO_PAIR_BIAS
    if int(head_dim_q) != int(head_dim_v):
        return KEY_DIM_NE_VALUE_DIM
    if int(head_dim_q) < MIN_HEAD_DIM and not pad_head_dim:
        return HEAD_DIM_LT_16
    if min_keys and n_keys is not None and int(n_keys) < int(min_keys):
        return BELOW_KEYS_RULE
    if mask_bias_shape is not None:
        s = tuple(int(x) for x in mask_bias_shape)
        if len(s) != 4 or s[1] != 1 or s[2] != 1:
            return BIAS_FORM
    if min_tokens and n_queries is not None and int(n_queries) < int(min_tokens):
        return BELOW_SIZE_RULE
    return None


def shape_key(q) -> str:
    s = tuple(int(x) for x in getattr(q, "shape", ()))
    s = (1,) * (4 - len(s)) + s if len(s) < 4 else s[-4:]
    return f"B{s[0]}xH{s[1]}xS{s[2]}xD{s[3]}"


def ledger(
    min_tokens: int = 0,
    *,
    expected: Tuple[str, ...] = (BELOW_SIZE_RULE, NO_PAIR_BIAS),
    impl: Optional[str] = None,
    origin: Optional[str] = None,
    **kw,
) -> Ledger:
    return Ledger(
        LEVER,
        impl=impl if impl is not None else NAME,
        origin=origin,
        min_tokens=int(min_tokens),
        expected=expected,
        **kw,
    )


def emit_line(ledger: Ledger, tag: str, **evidence) -> str:
    if ledger.origin is None:
        ledger.origin = kernel_origin()
    if ledger.impl in (None, NAME):
        ledger.impl = kernel_impl()
    for key, field in (("precision", "f32_precision"), ("bwd_precision", "bwd_f32_precision"), ("dq", "dq"), ("dbias", "dbias")):
        if key not in evidence:
            evidence[key] = served_word(field, ledger)
    return emit(ledger.line(tag, **evidence))


def served_word(field: str, ledger: Optional[Ledger] = None, op: Optional[Callable] = None) -> str:
    try:
        K = kernel_module(require_gpu=False)
    except Refusal as r:
        return f"unavailable:{r.kind}"
    defaults = {
        "f32_precision": K.F32_PRECISION_DEFAULT,
        "bwd_f32_precision": K.F32_PRECISION_DEFAULT,
        "dq": K.DQ_MODE_DEFAULT,
        "dbias": K.DBIAS_MODE_DEFAULT,
    }
    ops = (
        [op]
        if op is not None
        else [e.get("op") for e in _ENABLED.values() if ledger is None or e.get("ledger") is ledger]
    )
    words = []
    for o in ops or [None]:
        o = K.flash_attention if o is None else o
        words.append(str(K.describe_op(o).get(field, defaults[field])))
    return "+".join(sorted(set(words))) if words else str(defaults[field])


def served_precision(ledger: Optional[Ledger] = None, op: Optional[Callable] = None) -> str:
    return served_word("f32_precision", ledger, op)


_ENABLED: Dict[int, Dict[str, Any]] = {}


def served_attention_call(
    self,
    q_data,
    m_data,
    bias,
    nonbatched_bias=None,
    *,
    all_calls: bool = True,
    ledger: Optional[Ledger] = None,
    min_tokens: int = 0,
    op: Optional[Callable] = None,
    min_keys: int = 0,
    pad_head_dim_below_min: bool = False,
):
    """Run attention with the kernel, or return None if ineligible.

    Call it from inside the module's `__call__` so parameters resolve in its haiku name scope.
    """
    import jax  # noqa: WPS433  # Import lazily so this module loads without jax or haiku.
    import jax.numpy as jnp  # noqa: WPS433

    try:
        import haiku as hk  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        raise Refusal("haiku_missing", repr(e)[:200])
    num_head = self.config.num_head
    key_dim = self.config.get("key_dim", int(q_data.shape[-1])) // num_head
    value_dim = self.config.get("value_dim", int(m_data.shape[-1])) // num_head
    why = ineligible(
        key_dim,
        value_dim,
        nonbatched_bias is not None,
        getattr(bias, "shape", None),
        all_calls=all_calls,
        n_queries=int(q_data.shape[-2]),
        min_tokens=min_tokens,
        n_keys=int(m_data.shape[-2]),
        min_keys=min_keys,
        pad_head_dim=pad_head_dim_below_min,
    )
    if why is not None:
        if ledger is not None:
            ledger.fallback(why)
        return None
    mod = kernel_module()
    flash = op if op is not None else mod.flash_attention
    glorot_uniform = lambda: hk.initializers.VarianceScaling(scale=1.0, mode="fan_avg", distribution="uniform")  # noqa: E731
    q_weights = hk.get_parameter(
        "query_w", shape=(q_data.shape[-1], num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform()
    )
    k_weights = hk.get_parameter(
        "key_w", shape=(m_data.shape[-1], num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform()
    )
    v_weights = hk.get_parameter(
        "value_w", shape=(m_data.shape[-1], num_head, value_dim), dtype=q_data.dtype, init=glorot_uniform()
    )
    # Heads-major projections. The kernel applies the 1/sqrt(d) scale.
    q = jnp.einsum("bqa,ahc->bhqc", q_data, q_weights)
    k = jnp.einsum("bka,ahc->bhkc", m_data, k_weights)
    v = jnp.einsum("bka,ahc->bhkc", m_data, v_weights)
    # Broadcast because the kernel reads one mask row per batch row.
    kmask = jnp.broadcast_to(bias[:, 0, 0, :] > MASKED_BIAS_THRESHOLD, m_data.shape[:2])
    sq, sk = q.shape[2], k.shape[2]
    nb = jnp.zeros((num_head, sq, sk), q.dtype) if nonbatched_bias is None else nonbatched_bias.astype(q.dtype)
    census = shape_key(q)
    if key_dim < MIN_HEAD_DIM:
        q, k, v, _ = pad_head_dim(q, k, v)
        census += PADDED_HEAD_DIM_SUFFIX
    # Scale uses the original key dim, not the padded one.
    weighted_avg = flash(q, k, v, nb, kmask, float(key_dim ** (-0.5)))
    if int(weighted_avg.shape[-1]) != value_dim:
        weighted_avg = weighted_avg[..., :value_dim]
    weighted_avg = jnp.swapaxes(weighted_avg, 1, 2)  # [b, q, h, c]
    init = hk.initializers.Constant(0.0) if self.global_config.zero_init else glorot_uniform()
    if self.config.gating:
        gating_weights = hk.get_parameter(
            "gating_w",
            shape=(q_data.shape[-1], num_head, value_dim),
            dtype=q_data.dtype,
            init=hk.initializers.Constant(0.0),
        )
        gating_bias = hk.get_parameter(
            "gating_b", shape=(num_head, value_dim), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
        )
        gate_values = jnp.einsum("bqc, chv->bqhv", q_data, gating_weights) + gating_bias
        weighted_avg *= jax.nn.sigmoid(gate_values)
    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, value_dim, self.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(self.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    if ledger is not None:
        ledger.serve(census)
    return jnp.einsum("bqhc,hco->bqo", weighted_avg, o_weights) + o_bias


def enable(
    modules_list: Sequence[Any],
    *,
    ledger: Optional[Ledger] = None,
    all_calls: bool = False,
    min_tokens: Optional[int] = None,
    op: Optional[Callable] = None,
    min_keys: int = 0,
    pad_head_dim_below_min: bool = False,
) -> List[Any]:
    """Rebind `Attention` in each module so eligible calls use the kernel.

    Call before the model is traced or jitted. Returns the patched modules.
    """
    require()
    gate = int(min_tokens if min_tokens is not None else ((ledger.min_tokens or 0) if ledger is not None else 0))
    out = []
    for m in list(modules_list):
        A = getattr(m, "Attention", None)
        if A is None or not isinstance(A, type):
            raise Refusal("not_an_attention_module", f"{getattr(m, '__name__', m)!r} has no Attention class")
        if not getattr(A, "_opt_core_pallas_attn", False):
            m.Attention = _rebound_class(
                A,
                all_calls=all_calls,
                ledger=ledger,
                min_tokens=gate,
                op=op,
                min_keys=int(min_keys),
                pad_head_dim_below_min=bool(pad_head_dim_below_min),
            )
            _ENABLED[id(m)] = {"module": m, "stock_cls": A, "ledger": ledger, "op": op}
        out.append(m)
    return out


def _rebound_class(
    A: type,
    *,
    all_calls: bool,
    ledger: Optional[Ledger],
    min_tokens: int,
    op: Optional[Callable],
    min_keys: int = 0,
    pad_head_dim_below_min: bool = False,
) -> type:
    """Return a subclass of `A` that uses the kernel for eligible calls.

    Kept as a function so each closure captures its own `A`, not the last value in the caller's loop.
    """
    stock_call = A.__call__

    def _served(self, q_data, m_data, bias, nonbatched_bias=None):
        res = served_attention_call(
            self,
            q_data,
            m_data,
            bias,
            nonbatched_bias,
            all_calls=all_calls,
            ledger=ledger,
            min_tokens=min_tokens,
            op=op,
            min_keys=min_keys,
            pad_head_dim_below_min=pad_head_dim_below_min,
        )
        return stock_call(self, q_data, m_data, bias, nonbatched_bias) if res is None else res

    class Attention(A):  # noqa: D101  # __call__ is defined in the class body so haiku's metaclass wraps it.
        _opt_core_pallas_attn = True
        _stock_cls = A

        def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
            return _served(self, q_data, m_data, bias, nonbatched_bias)

    Attention.__qualname__ = "Attention"
    Attention.__module__ = A.__module__
    return Attention


def disable(modules_list: Optional[Sequence[Any]] = None) -> List[Any]:
    """Restore upstream's `Attention` class.

    Re-trace or re-jit afterward.
    """
    mods = list(modules_list) if modules_list is not None else [rec["module"] for rec in _ENABLED.values()]
    out = []
    for m in mods:
        A = getattr(m, "Attention", None)
        if A is not None and getattr(A, "_opt_core_pallas_attn", False):
            m.Attention = A._stock_cls
            out.append(m)
        _ENABLED.pop(id(m), None)
    return out


def enabled() -> List[Any]:
    return [rec["module"] for rec in _ENABLED.values()]
