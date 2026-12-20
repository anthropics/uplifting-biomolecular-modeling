"""Dispatch JAX ops such as attention, triangle updates and LayerNorm to kernels.

The `word` argument names a kernel, variant or mode. Each entry point tries its candidate kernels in
order and records rejections in `COUNTS` and `LAST_REFUSAL`.
"""

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import census_stepaside
from . import (
    Refusal,
    Selection,
    select,
    family,
    families,
    attn_family_facts,
    jax_line_of,
    cc_of,
    dtype_word,
    parse_arm,
    has_backward,
    CC_ENV,
    PAD_HEAD_DIM_TO,
    NO_BACKWARD,
    NEEDS_TOKAMAX,
    NEEDS_JAX_FFI,
    NEEDS_HAIKU,
    N_NOT_TILE_MULTIPLE,
    PRECISION_REQUIRED,
    ROW_ERROR,
    STOCK_ROWS,
    setting_config,
)

COUNTS: Dict[str, int] = {}
LAST_REFUSAL: Dict[str, Any] = {}
LN_EPS = 1e-5
MANY_LOGITS = 2**29  # Logit count above which reference attention runs in batch chunks to save memory.


def running_jax_line() -> str:
    import jax  # noqa: WPS433

    return jax_line_of(jax.__version__)


def running_cc() -> str:
    env = os.environ.get(CC_ENV)
    if env:
        return cc_of(env)
    import jax  # noqa: WPS433

    d = jax.devices()[0]
    cc = getattr(d, "compute_capability", None)
    if cc is None:
        raise Refusal(
            "no GPU on the default backend (platform %s). The Pallas kernels need one" % d.platform,
            kind="backend_not_gpu",
            row=None,
            fallback="xla",
        )
    return cc_of(cc)


def _record(ref: Refusal, face: str) -> None:
    COUNTS["refused:%s:%s" % (ref.row, ref.kind)] = COUNTS.get("refused:%s:%s" % (ref.row, ref.kind), 0) + 1
    LAST_REFUSAL.clear()
    LAST_REFUSAL.update(face=face, row=ref.row, kind=ref.kind, fallback=ref.fallback, message=str(ref))


def _served(arm: str, face: str) -> None:
    COUNTS["served:%s:%s" % (face, arm)] = COUNTS.get("served:%s:%s" % (face, arm), 0) + 1


def kinds_with_depth() -> List[str]:
    """Return the attention kinds whose tuning results are keyed by `n_seq`."""
    out = set()
    for f in families("attn"):
        fx = attn_family_facts(f)
        if fx["n_seq"] is not None:
            out.add(fx["kind"])
    return sorted(out)


def resolve(
    op: str,
    fam: str,
    dtype: Any,
    n_tokens: int,
    *,
    word: str,
    direction: str = "fwd",
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    key_masked: bool = True,
) -> Selection:
    line = jax_line if jax_line is not None else running_jax_line()
    ccw = cc if cc is not None else running_cc()
    return select(line, ccw, dtype, op, fam, n_tokens, direction, word=word, prefer=prefer, key_masked=key_masked)


# (entry point, variant, cc) -> error kind, for variants tuned on another GPU that failed.
DEAD_ARMS: Dict[tuple, str] = {}
PROBED_ARMS: set = set()  # (entry point, variant, cc) already probed in this process.
LAUNCH_ERROR = "launch_error"


def _is_oom(e: BaseException) -> bool:
    from opt_core.oom import is_oom  # noqa: WPS433

    return is_oom(e)


def _inherited(sel: Selection) -> bool:
    from . import INHERITED_CC_TOKEN  # noqa: WPS433

    return INHERITED_CC_TOKEN in str(getattr(sel, "note", "") or "")


def _concrete_zeros(tree):
    """Return concrete zeros shaped like the array leaves of `tree`, even under a trace."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    def z(v):
        return jnp.zeros(tuple(v.shape), v.dtype) if hasattr(v, "shape") and hasattr(v, "dtype") else v

    with jax.ensure_compile_time_eval():
        return jax.tree_util.tree_map(z, tree)


def _walk(sel: Selection, face: str, serve_one, strict: bool, probe=None):
    """Return the result of the first candidate kernel that succeeds.

    If the tuning results come from another GPU, custom kernels are probed before use and skipped if
    they fail.
    """
    last = first = None
    passed = []
    inherited = _inherited(sel)
    cands = list(sel.candidates)
    for i, arm in enumerate(cands):
        row, ip, setting = parse_arm(arm)
        dk = (face, arm, sel.cc)
        if inherited and dk in DEAD_ARMS:
            ref = Refusal(
                "%s: %s on compute capability %s earlier in this process; skipping this kernel"
                % (arm, DEAD_ARMS[dk], sel.cc),
                kind=DEAD_ARMS[dk],
                row=row,
                fallback=cands[i + 1] if i + 1 < len(cands) else "xla",
            )
            _record(ref, face)
            last = ref
            first = ref if first is None else first
            passed.append(arm)
            if strict or len(cands) == 1:
                raise ref
            continue
        try:
            if inherited and probe is not None and row not in STOCK_ROWS and dk not in PROBED_ARMS:
                PROBED_ARMS.add(dk)
                try:
                    import jax  # noqa: WPS433

                    with jax.ensure_compile_time_eval():
                        jax.block_until_ready(probe(arm))
                except Refusal:
                    raise
                except Exception as e:  # noqa: BLE001
                    if _is_oom(e) and (strict or i + 1 >= len(cands)):
                        raise
                    e.__traceback__ = None  # Drop the traceback so the probe's arrays can be freed.
                    DEAD_ARMS[dk] = "error:%s" % type(e).__name__
                    raise Refusal(
                        "%s: failed to build or launch on compute capability %s (%s: %s); skipping this kernel"
                        % (arm, sel.cc, type(e).__name__, str(e)[:200]),
                        kind=DEAD_ARMS[dk],
                        row=row,
                        fallback=cands[i + 1] if i + 1 < len(cands) else "xla",
                    )
            out = serve_one(arm, row, ip, setting)
            _served(arm, face)
            if passed:
                census_stepaside(sel, arm, first.row, first.kind, passed)
            return out
        except Refusal as ref:
            _record(ref, face)
            last = ref
            first = ref if first is None else first
            passed.append(arm)
            if strict or len(cands) == 1:
                raise
            continue
        except Exception as e:  # noqa: BLE001
            if not inherited or row in STOCK_ROWS or _is_oom(e):
                raise
            DEAD_ARMS[dk] = "error:%s" % type(e).__name__
            ref = Refusal(
                "%s: failed on compute capability %s (%s: %s); skipping this kernel"
                % (arm, sel.cc, type(e).__name__, str(e)[:200]),
                kind=DEAD_ARMS[dk],
                row=row,
                fallback=cands[i + 1] if i + 1 < len(cands) else "xla",
            )
            _record(ref, face)
            last = ref
            first = ref if first is None else first
            passed.append(arm)
            if strict or len(cands) == 1:
                raise ref
            continue
    raise last if last is not None else Refusal("%s: no candidate kernel could run" % face, kind=ROW_ERROR)


def forward_only(fn, row: str, fallback: Optional[str]):
    """Wrap a forward-only kernel so that differentiating it raises a `NO_BACKWARD` error."""
    import jax  # noqa: WPS433

    @jax.custom_vjp
    def f(*args):
        return fn(*args)

    def f_fwd(*args):
        raise Refusal(
            "%s: forward only (no VJP), differentiation is not supported. See select(direction='fwdbwd') for "
            "kernels with a backward pass" % row,
            kind=NO_BACKWARD,
            row=row,
            fallback=fallback,
        )

    def f_bwd(res, ct):  # pragma: no cover
        raise Refusal("%s: forward only" % row, kind=NO_BACKWARD, row=row, fallback=fallback)

    f.defvjp(f_fwd, f_bwd)
    return f


def _split_static(d: Dict[str, Any]):
    """Split a dict into (arrays, static values)."""
    arrays = {k: v for k, v in d.items() if hasattr(v, "dtype") and hasattr(v, "shape")}
    return arrays, {k: v for k, v in d.items() if k not in arrays}


def _tokamax():
    try:
        import tokamax  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        raise Refusal(
            "tokamax cannot be imported in this environment (%s: %s)" % (type(e).__name__, e),
            kind=NEEDS_TOKAMAX,
            row="tokamax",
            fallback="xla",
        )
    return tokamax


def reference_attention(q, k, v, bias=None, key_mask=None, scale=None, *, layout="BSHD", precision=None):
    """Compute reference attention in XLA, adding -1e9 to masked keys' logits."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    dt = q.dtype
    D = int(q.shape[-1])
    if len(q) > 1 and (count := q.size // D * k.shape[layout.index("S")]) > MANY_LOGITS:
        n = max(1, len(q) * MANY_LOGITS // count)
        rows = q, k, v, None if key_mask is None else jnp.broadcast_to(key_mask, (len(q), key_mask.shape[1]))
        parts = [jax.tree.map(lambda x: x[i : i + n], rows) for i in range(0, len(q), n)]
        return jnp.concatenate(
            [reference_attention(*a[:3], bias, a[3], scale, layout=layout, precision=precision) for a in parts]
        )
    sc = (D**-0.5) if scale is None else scale
    qs = (q * sc).astype(dt)
    eq_s, eq_o = ("bqhc,bkhc->bhqk", "bhqk,bkhc->bqhc") if layout == "BSHD" else ("bhqc,bhkc->bhqk", "bhqk,bhkc->bhqc")
    logits = jnp.einsum(eq_s, qs, k, precision=precision)
    if bias is not None:
        b = bias if bias.ndim == 4 else bias[None]
        logits = logits + b.astype(logits.dtype)
    if key_mask is not None:
        logits = logits + (1e9 * (key_mask.astype(jnp.float32) - 1.0)).astype(logits.dtype)[:, None, None, :]
    w = jax.nn.softmax(logits, axis=-1).astype(dt)
    return jnp.einsum(eq_o, w, v, precision=precision)


def cudnn_lengths_attention(q, k, v, key_mask, scale):
    """Run cuDNN attention without bias, passing key lengths instead of a mask.

    q, k, v are [B,S,H,D] and key_mask is [B,Sk] bool. Each row's attended keys are moved to the
    front if needed.
    """
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    B, Sq, Sk = int(q.shape[0]), int(q.shape[1]), int(k.shape[1])
    km = key_mask.astype(bool)
    lens = jnp.sum(km, axis=-1).astype(jnp.int32)  # [B] attended keys per row
    empty = lens == 0
    # Rows with no attended key get uniform weights over all keys.
    qz = jnp.where(empty[:, None, None, None], jnp.zeros((), q.dtype), q)
    kv_len = jnp.where(empty, jnp.int32(Sk), lens)
    q_len = jnp.full((B,), Sq, dtype=jnp.int32)
    holes = jnp.any(km[:, 1:] & ~km[:, :-1])  # True if some row's attended keys are not a prefix.

    def run(kk, vv):
        return jax.nn.dot_product_attention(
            qz, kk, vv, scale=scale, query_seq_lengths=q_len, key_value_seq_lengths=kv_len, implementation="cudnn"
        )

    def permuted():
        order = jnp.argsort(~km, axis=-1, stable=True)
        idx = order[:, :, None, None]
        return run(jnp.take_along_axis(k, idx, axis=1), jnp.take_along_axis(v, idx, axis=1))

    return jax.lax.cond(holes, permuted, lambda: run(k, v))


def pad_head_dim(q, k, v, to: int = PAD_HEAD_DIM_TO):
    import jax.numpy as jnp  # noqa: WPS433

    D = int(q.shape[-1])
    if D >= to:
        return q, k, v, D
    w = [(0, 0)] * (q.ndim - 1) + [(0, to - D)]
    return jnp.pad(q, w), jnp.pad(k, w), jnp.pad(v, w), D


def attention(
    q,
    k,
    v,
    bias=None,
    key_mask=None,
    scale=None,
    *,
    word: str,
    kind: str = "tri",
    n_seq: Optional[int] = None,
    direction: str = "fwd",
    layout: str = "BSHD",
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    strict: bool = False,
    config: Optional[Dict[str, Any]] = None,
    selection: Optional[Selection] = None,
):
    """Compute attention with an optional pair bias and key mask.

    q, k, v are [B,S,H,D] for layout "BSHD" or [B,H,S,D] for "BHSD". bias is [H,Sq,Sk] and key_mask
    is [B,Sk] bool, True to attend. The output has q's layout.
    """
    if layout not in ("BSHD", "BHSD"):
        raise ValueError("invalid layout %r, expected BSHD or BHSD" % (layout,))
    B, S, H, D = (
        (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
        if layout == "BSHD"
        else (int(q.shape[0]), int(q.shape[2]), int(q.shape[1]), int(q.shape[3]))
    )
    if selection is None:
        with_depth = kind in kinds_with_depth()
        fam = family(
            "attn", kind=kind, heads=H, head_dim=D, n_seq=((n_seq if n_seq is not None else B) if with_depth else None)
        )
        selection = resolve(
            "attn",
            fam,
            q.dtype,
            S,
            word=word,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            prefer=prefer,
            key_masked=key_mask is not None,
        )
    sel = selection

    def one(arm, row, ip, setting):
        cfg = dict(sel.config if arm == sel.arm else setting_config(setting))
        cfg.update(config or {})
        return _attention_row(
            row, ip, cfg, q, k, v, bias, key_mask, scale,
            layout=layout,
            direction=direction,
            pad_to=sel.pad_head_dim_to or (PAD_HEAD_DIM_TO if D < PAD_HEAD_DIM_TO else None),
        )

    return _walk(
        sel,
        "attention",
        one,
        strict,
        probe=lambda arm: attention(
            *_concrete_zeros((q, k, v, bias, key_mask)),
            scale=scale,
            word=arm,
            kind=kind,
            n_seq=n_seq,
            direction=direction,
            layout=layout,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


def _attention_row(row, ip, cfg, q, k, v, bias, key_mask, scale, *, layout, direction, pad_to):
    """Run one attention kernel, zero-padding a head dim smaller than `pad_to`.

    The default scale uses the unpadded head dim, so padding does not change the result.
    """
    D = int(q.shape[-1])
    sc = (D**-0.5) if scale is None else scale
    if row == "xla" or not pad_to or D >= pad_to:
        return _attention_row_at(row, ip, cfg, q, k, v, bias, key_mask, sc, layout=layout, direction=direction)
    qp, kp, vp, D0 = pad_head_dim(q, k, v, pad_to)
    return _attention_row_at(row, ip, cfg, qp, kp, vp, bias, key_mask, sc, layout=layout, direction=direction)[..., :D0]


def _attention_row_at(row, ip, cfg, q, k, v, bias, key_mask, sc, *, layout, direction):
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    dt = q.dtype
    D = int(q.shape[-1])
    scale = sc
    f32 = dtype_word(dt) == "f32"
    if row == "xla":
        return reference_attention(q, k, v, bias, key_mask, scale, layout=layout)
    if row in ("xla_sdpa", "cudnn"):
        qs, kk, vv = (
            (q, k, v) if layout == "BSHD" else (jnp.swapaxes(q, 1, 2), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2))
        )
        b = None if bias is None else (bias if bias.ndim == 4 else bias[None]).astype(dt)
        m = None if key_mask is None else key_mask[:, None, None, :]
        try:
            if row == "cudnn" and b is None and key_mask is not None:
                o = cudnn_lengths_attention(qs, kk, vv, key_mask, sc)
            else:
                o = jax.nn.dot_product_attention(
                    qs, kk, vv, bias=b, mask=m, scale=sc, implementation=("cudnn" if row == "cudnn" else "xla")
                )
        except Refusal:
            raise
        except Exception as e:  # noqa: BLE001
            raise Refusal(
                "%s: jax.nn.dot_product_attention does not support this call: %s: %s"
                % (row, type(e).__name__, str(e)[:200]),
                kind=ROW_ERROR,
                row=row,
                fallback="xla",
            )
        return o if layout == "BSHD" else jnp.swapaxes(o, 1, 2)
    if row == "tokamax":
        tk = _tokamax()
        qs, kk, vv = (
            (q, k, v) if layout == "BSHD" else (jnp.swapaxes(q, 1, 2), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2))
        )
        b = None if bias is None else (bias if bias.ndim == 4 else bias[None])
        m = None if key_mask is None else key_mask[:, None, None, :]
        try:
            o = tk.dot_product_attention(qs, kk, vv, bias=b, mask=m, scale=sc, implementation=cfg.get("implementation"))
        except Refusal:
            raise
        except Exception as e:  # noqa: BLE001
            from opt_core.oom import is_oom  # noqa: WPS433

            if is_oom(e):
                raise
            raise Refusal(
                "tokamax (implementation %s): dot_product_attention does not support this call: %s: %s"
                % (cfg.get("implementation") or "default", type(e).__name__, str(e)[:200]),
                kind=ROW_ERROR,
                row=row,
                fallback="xla",
            )
        return o if layout == "BSHD" else jnp.swapaxes(o, 1, 2)
    if row == "triattn_xla":
        try:
            from .. import triattn_xla as X  # noqa: WPS433
        except Exception as e:  # noqa: BLE001
            raise Refusal(
                "triattn_xla cannot be imported (%s: %s)" % (type(e).__name__, e),
                kind=NEEDS_JAX_FFI,
                row=row,
                fallback="pallas_attn",
            )
        qh = q if layout == "BHSD" else jnp.swapaxes(q, 1, 2)
        kh = k if layout == "BHSD" else jnp.swapaxes(k, 1, 2)
        vh = v if layout == "BHSD" else jnp.swapaxes(v, 1, 2)
        b = bias if bias.ndim == 3 else bias[0]
        vjp = cfg.get("vjp")
        try:
            o = X.triangle_attention(
                qh[None],
                kh[None],
                vh[None],
                b[None],
                mask=(None if key_mask is None else key_mask[None]),
                scale=sc,
                layout="BNHSD",
                **({"vjp": vjp} if vjp else {}),
            )[0]
        except X.Refused as e:
            raise Refusal(
                "triattn_xla is unavailable: %s" % e,
                kind=getattr(e, "kind", NEEDS_JAX_FFI),
                row=row,
                fallback=("cd_triatt" if vjp else "pallas_attn"),
            )
        return o if layout == "BHSD" else jnp.swapaxes(o, 1, 2)
    if row == "fpf_core":
        from .. import fpf_pallas_serve as S  # noqa: WPS433

        qb, kb, vb = (
            (q, k, v) if layout == "BSHD" else (jnp.swapaxes(q, 1, 2), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2))
        )
        if abs(sc - D**-0.5) > 1e-12:
            qb = (qb.astype(jnp.float32) * (sc * math.sqrt(D))).astype(dt)  # The kernel scales by D**-0.5 itself.
        S_ = int(qb.shape[1])
        mult = 128
        Sp = ((S_ + mult - 1) // mult) * mult
        if bias is None:
            bias = jnp.zeros((1, int(qb.shape[2]), S_, int(kb.shape[1])), dt)
        b = bias if bias.ndim == 4 else bias[None]
        km = key_mask if key_mask is not None else jnp.ones((qb.shape[0], S_), dtype=bool)
        if Sp != S_:  # Pad queries and keys to a multiple of 128 and mask the padded keys.
            pw = [(0, 0), (0, Sp - S_), (0, 0), (0, 0)]
            qb, kb, vb = jnp.pad(qb, pw), jnp.pad(kb, pw), jnp.pad(vb, pw)
            b = jnp.pad(b, [(0, 0), (0, 0), (0, Sp - S_), (0, Sp - S_)])
            km = jnp.pad(km, [(0, 0), (0, Sp - S_)])
        fn = lambda a, b_, c_, d_, e_: S.attention_core(a, b_, c_, d_, e_)
        fn = forward_only(fn, "fpf_core", "pallas_attn")
        o = fn(qb, kb, vb, b.astype(dt), km)
        o = o[:, :S_]
        return o if layout == "BSHD" else jnp.swapaxes(o, 1, 2)
    # The remaining kernels take q, k, v as [B, H, S, D] and bias as [H, Sq, Sk].
    qh, kh, vh = (
        (q, k, v) if layout == "BHSD" else (jnp.swapaxes(q, 1, 2), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2))
    )
    if bias is None:
        bias = jnp.zeros((int(qh.shape[1]), int(qh.shape[2]), int(kh.shape[2])), dt)
    b = bias if bias.ndim == 3 else bias[0]
    km = key_mask if key_mask is not None else jnp.ones((qh.shape[0], kh.shape[2]), dtype=bool)
    if row == "pallas_attn":
        from .. import pallas_attn_serve as PS  # noqa: WPS433

        M = PS.kernel_module(require_gpu=False)
        kw = {
            k_: v_
            for k_, v_ in cfg.items()
            if k_
            in (
                "bq", "bk", "num_warps", "num_stages", "dbias_dtype", "bq_bwd", "bk_bwd", "batch_chunk", "precise_bwd",
                "bwd_f32_precision", "dq", "dbias",
            )
        }
        if f32 and ip is not None:
            kw["f32_precision"] = ip
        op = M.make_flash_attention(**kw) if kw else M.make_flash_attention()
        o = op(qh, kh, vh, b.astype(dt), km, sc)
    elif row == "cd_triatt":
        from ..pallas_triatt import triatt_attn as CT  # noqa: WPS433

        kw = {k_: v_ for k_, v_ in cfg.items() if k_ in ("bq", "bk", "num_warps", "num_stages")}
        if f32 and ip is not None:
            kw["f32_precision"] = ip
        op = CT.make_attention(**kw) if kw else CT.attention
        o = op(qh, kh, vh, b.astype(dt), km, sc)
    elif row == "rowshared":
        from . import rowshared_flash_pallas as RS  # noqa: WPS433

        kw = dict(rows=int(cfg.get("rows", 2)), order=cfg.get("order", "grouped"))
        if f32:
            kw["f32_precision"] = ip or "tf32"
        try:
            op = RS.make_rowshared_attention(**kw)
            o = op(qh, kh, vh, b.astype(dt), km, sc)
        except RS.RowAttnRefusal as e:
            raise Refusal(
                "rowshared is unavailable: %s" % e, kind=getattr(e, "kind", ROW_ERROR), row=row, fallback="pallas_attn"
            )
    else:
        raise Refusal("kernel %r does not support the attention core" % row, kind=ROW_ERROR, row=row, fallback="xla")
    return o if layout == "BHSD" else jnp.swapaxes(o, 1, 2)


def _ln(x, scale, offset, eps=LN_EPS):
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    f32 = jnp.float32
    xf = x.astype(f32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mean), axis=-1, keepdims=True)
    y = (xf - mean) * jax.lax.rsqrt(var + eps)
    if scale is not None:
        y = y * scale.astype(f32)
    if offset is not None:
        y = y + offset.astype(f32)
    return y


def reference_triangle_attention(
    act, pair_mask, params: Dict[str, Any], *, orientation: str, core=None, precision=None
):
    """Compute triangle attention, optionally using `core` as the attention kernel.

    The AF2-family TriangleAttention module statement is followed here.
    """
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    dt = act.dtype
    T = {"starting": False, "ending": True, "per_row": False, "per_column": True}[orientation]
    C, H, D = (int(s) for s in params["q_w"].shape)
    c = lambda w: w.astype(dt)  # noqa: E731
    x = _ln(act, params["ln_scale"], params["ln_offset"]).astype(dt)
    m = pair_mask
    if T:
        x = jnp.swapaxes(x, 0, 1)
        m = jnp.swapaxes(m, 0, 1)
    kmask = m > 0
    nb = jnp.einsum("qkc,ch->hqk", x, c(params["bias_w"]), precision=precision)  # [H, S, S] pair bias.
    q = jnp.einsum("bsc,chd->bshd", x, c(params["q_w"]), precision=precision) * (D**-0.5)
    k = jnp.einsum("bsc,chd->bshd", x, c(params["k_w"]), precision=precision)
    v = jnp.einsum("bsc,chd->bshd", x, c(params["v_w"]), precision=precision)
    q = q.astype(dt)
    if core is None:
        o = reference_attention(q, k, v, nb, kmask, 1.0, layout="BSHD", precision=precision)
    else:
        o = core(q, k, v, nb, kmask, 1.0)
    g = jnp.einsum("bsc,chd->bshd", x, c(params["gate_w"]), precision=precision)
    if params.get("gate_b") is not None:
        g = g + c(params["gate_b"])[None, None]
    o = o * jax.nn.sigmoid(g)
    out = jnp.einsum("bshd,hdc->bsc", o.astype(dt), c(params["out_w"]), precision=precision)
    if params.get("out_b") is not None:
        out = out + c(params["out_b"])[None, None]
    if T:
        out = jnp.swapaxes(out, 0, 1)
    return out.astype(dt)


def triangle_attention_block(
    act,
    pair_mask,
    params: Dict[str, Any],
    *,
    orientation: str,
    form: str = "af2",
    unit: Optional[str] = None,
    word: str,
    direction: str = "fwd",
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    strict: bool = False,
    input_precision: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    selection: Optional[Selection] = None,
    **fpf_kw,
):
    """Run the triangle attention module, including projections and gating."""
    N, C = int(act.shape[0]), int(act.shape[-1])
    Cw, H, D = (int(s) for s in params["q_w"].shape)
    unit = unit or ("tmpl" if C <= 64 else "pair")
    if selection is None:
        fam = family(
            "triattn",
            form=form,
            unit=unit,
            c=C,
            heads=H,
            head_dim=D,
            orientation={"per_row": "starting", "per_column": "ending"}.get(orientation, orientation),
        )
        selection = resolve(
            "triattn", fam, act.dtype, N, word=word, direction=direction, jax_line=jax_line, cc=cc, prefer=prefer
        )
    sel = selection

    def one(arm, row, ip, setting):
        ip_ = ip or input_precision
        cfg = dict(sel.config if arm == sel.arm else setting_config(setting))
        cfg.update(config or {})
        if row == "xla":
            return reference_triangle_attention(act, pair_mask, params, orientation=orientation)
        if row == "fpf_block":
            from .. import fpf_pallas_serve as S  # noqa: WPS433

            f32 = dtype_word(act.dtype) == "f32"
            if f32 and ip_ is None:
                raise Refusal(
                    "fpf_block: f32 activations require an input precision (tf32, tf32x3 or ieee), set with "
                    "word='fpf_block:tf32' or input_precision=",
                    kind=PRECISION_REQUIRED,
                    row=row,
                    fallback="xla",
                )
            kp = S.attn_params(
                weights_dtype=(act.dtype if f32 else None),
                **{
                    k_: params[k_] for k_ in ("ln_scale", "ln_offset", "q_w", "k_w", "v_w", "bias_w", "gate_w", "out_w")
                },
                **({"gate_b": params["gate_b"], "out_b": params["out_b"]} if params.get("gate_b") is not None else {}),
            )
            kw = {"key_mask": "by_line", **fpf_kw}  # Use the same key-mask convention as the other kernels.
            if cfg:
                kw["cfg"] = dict(
                    kw.get("cfg") or {},
                    **{k_: v_ for k_, v_ in cfg.items() if k_ in ("t1", "w1", "t2", "w2", "bq", "bk", "wa", "sa")},
                )
            kpa, kps = _split_static(kp)
            try:
                fn = lambda a, m_, p_: S.tri_attn_block(
                    a,
                    m_,
                    dict(p_, **kps),
                    orientation=orientation,
                    precision=(ip_ if f32 else cfg.get("precision", "std")),
                    **kw,
                )  # noqa: E731
                return forward_only(fn, "fpf_block", "proj+pallas_attn")(act, pair_mask, kpa)
            except S.Refusal as e:
                raise Refusal(
                    "fpf_block is unavailable: %s" % e, kind=getattr(e, "kind", ROW_ERROR), row=row, fallback="xla"
                )
        if row.startswith("proj+"):
            core_row = row.split("+", 1)[1]

            def core(q, k, v, nb, kmask, scale):
                return _attention_row(
                    core_row, ip_, cfg, q, k, v, nb, kmask, scale,
                    layout="BSHD",
                    direction=direction,
                    pad_to=(PAD_HEAD_DIM_TO if D < PAD_HEAD_DIM_TO else None),
                )

            return reference_triangle_attention(act, pair_mask, params, orientation=orientation, core=core)
        raise Refusal(
            "kernel %r does not support the triangle-attention module" % row, kind=ROW_ERROR, row=row, fallback="xla"
        )

    return _walk(
        sel,
        "triangle_attention_block",
        one,
        strict,
        probe=lambda arm: triangle_attention_block(
            *_concrete_zeros((act, pair_mask, params)),
            orientation=orientation,
            form=form,
            unit=unit,
            word=arm,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


TRIMUL_KEYS = (
    "ln_in_scale", "ln_in_offset", "left_w", "right_w", "left_gate_w", "right_gate_w", "ln_c_scale",
    "ln_c_offset", "out_w", "gate_w",
)
TRIMUL_BIAS_KEYS = ("left_b", "right_b", "left_gate_b", "right_gate_b", "out_b", "gate_b")
EQUATIONS = {
    "outgoing": "ikc,jkc->ijc",
    "incoming": "kjc,kic->ijc",
    "ikc,jkc->ijc": "ikc,jkc->ijc",
    "kjc,kic->ijc": "kjc,kic->ijc",
}


def _fpf_trimul_params(params, act_dtype):
    from .. import fpf_pallas_serve as S  # noqa: WPS433

    kw = {k_: params[k_] for k_ in TRIMUL_KEYS}
    if params.get("left_b") is not None:
        kw.update({k_: params[k_] for k_ in TRIMUL_BIAS_KEYS})
    return S.trimul_params(**kw)


def cd_trimul_tree(params: Dict[str, Any], dt):
    """Convert a flat parameter dict to the nested, fused-projection layout cd_trimul expects."""
    import jax.numpy as jnp  # noqa: WPS433

    c = lambda w: w.astype(dt)  # noqa: E731
    cat = lambda a, b: jnp.concatenate([a, b], axis=-1)  # noqa: E731
    T = {
        "left_norm_input": {"scale": params["ln_in_scale"], "offset": params["ln_in_offset"]},
        "projection": {"weights": c(cat(params["left_w"], params["right_w"]))},
        "gate": {"weights": c(cat(params["left_gate_w"], params["right_gate_w"]))},
        "center_norm": {"scale": params["ln_c_scale"], "offset": params["ln_c_offset"]},
        "output_projection": {"weights": c(params["out_w"])},
        "gating_linear": {"weights": c(params["gate_w"])},
    }
    Ch, C = int(params["left_w"].shape[1]), int(params["gate_w"].shape[0])
    if params.get("left_b") is not None:
        T["projection"]["bias"] = c(cat(params["left_b"], params["right_b"]))
        T["gate"]["bias"] = c(cat(params["left_gate_b"], params["right_gate_b"]))
        T["output_projection"]["bias"] = c(params["out_b"])
        T["gating_linear"]["bias"] = c(params["gate_b"])
    else:
        T["projection"]["bias"] = jnp.zeros((2 * Ch,), dt)
        T["gate"]["bias"] = jnp.zeros((2 * Ch,), dt)
        T["output_projection"]["bias"] = jnp.zeros((C,), dt)
        T["gating_linear"]["bias"] = jnp.zeros((C,), dt)
    return T


def reference_triangle_multiplication(
    act, mask, params: Dict[str, Any], *, equation: str, precision=None, compute_dtype="act"
):
    """Compute triangle multiplication at act.dtype, or f32 if `compute_dtype` is None.

    Follows upstream's TriangleMultiplication statement.
    """
    from .. import fpf_pallas_serve as S  # noqa: WPS433

    p = _fpf_trimul_params(params, act.dtype)
    cd = act.dtype if compute_dtype == "act" else compute_dtype
    return S.trimul_reference(act, mask, p, equation=EQUATIONS[equation], compute_dtype=cd, precision=precision)


def triangle_multiplication(
    act,
    mask,
    params: Dict[str, Any],
    *,
    equation: str,
    form: str = "af2",
    unit: Optional[str] = None,
    word: str,
    direction: str = "fwd",
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    strict: bool = False,
    input_precision: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    selection: Optional[Selection] = None,
    **fpf_kw,
):
    """Run the triangle multiplication module for an "outgoing" or "incoming" `equation`."""
    import jax  # noqa: WPS433

    N, C = int(act.shape[0]), int(act.shape[-1])
    Ch = int(params["left_w"].shape[1])
    unit = unit or ("tmpl" if C <= 64 else "pair")
    if selection is None:
        fam = family("trimul", form=form, unit=unit, c=C, c_hidden=Ch, equation=equation)
        selection = resolve(
            "trimul", fam, act.dtype, N, word=word, direction=direction, jax_line=jax_line, cc=cc, prefer=prefer
        )
    sel = selection
    f32 = dtype_word(act.dtype) == "f32"

    def one(arm, row, ip, setting):
        ip_ = ip or input_precision
        cfg = dict(sel.config if arm == sel.arm else setting_config(setting))
        cfg.update(config or {})
        if row == "xla":
            return reference_triangle_multiplication(act, mask, params, equation=equation)
        if row in ("fpf_trimul", "fpf_trimul_xlabwd"):
            from .. import fpf_pallas_serve as S  # noqa: WPS433

            if f32 and ip_ is None:
                raise Refusal(
                    "%s: f32 activations require an input precision (tf32, tf32x3 or ieee)" % row,
                    kind=PRECISION_REQUIRED,
                    row=row,
                    fallback="xla",
                )
            p_all = _fpf_trimul_params(params, act.dtype)
            p, p_static = _split_static(p_all)
            prec = ip_ if f32 else cfg.get("precision", "std")
            kw = dict(fpf_kw)
            lc = {k_: v_ for k_, v_ in cfg.items() if k_ in ("t1", "w1", "s1", "t2", "w2", "s2", "ein")}
            if lc:
                kw["cfg"] = dict(kw.get("cfg") or {}, **lc)

            def fwd_fn(a, m_, p_):
                try:
                    return S.trimul_block(
                        a, m_, dict(p_, **p_static), equation=EQUATIONS[equation], precision=prec, **kw
                    )
                except S.Refusal as e:
                    raise Refusal(
                        "%s is unavailable: %s" % (row, e), kind=getattr(e, "kind", ROW_ERROR), row=row, fallback="xla"
                    )

            if row == "fpf_trimul":
                return forward_only(fwd_fn, "fpf_trimul", "cd_trimul")(act, mask, p)

            @jax.custom_vjp
            def op(a, p_):
                return fwd_fn(a, mask, p_)

            def op_fwd(a, p_):
                return fwd_fn(a, mask, p_), (a, p_)

            def op_bwd(res, ct):
                a, p_ = res
                _, vjp = jax.vjp(
                    lambda a2, p2: S.trimul_reference(
                        a2, mask, dict(p2, **p_static), equation=EQUATIONS[equation], compute_dtype=None, precision=None
                    ).astype(a2.dtype),
                    a,
                    p_,
                )
                return vjp(ct)

            op.defvjp(op_fwd, op_bwd)
            return op(act, p)
        if row == "native_xla":
            from .. import trimul_xla as TX  # noqa: WPS433

            eq = EQUATIONS[equation]
            direction_word = (
                "outgoing" if eq == EQUATIONS["outgoing"] else ("incoming" if eq == EQUATIONS["incoming"] else None)
            )
            if direction_word is None:
                raise Refusal(
                    "native_xla: equation %r is neither the outgoing nor the incoming update" % (equation,),
                    kind=ROW_ERROR,
                    row=row,
                    fallback="cd_trimul",
                )
            try:
                w = TX.weights_from_math_layout(params, direction_word)
                return TX.triangle_multiplication(
                    act, mask, weights=w, direction=direction_word, cc=(str(cc) if cc is not None else None)
                )
            except TX.Refused as e:
                raise Refusal(
                    "native_xla is unavailable: %s" % e,
                    kind=getattr(e, "kind", ROW_ERROR),
                    row=row,
                    fallback="cd_trimul",
                )
        if row == "cd_trimul":
            from .cd_trimul import trimul_pallas as CM  # noqa: WPS433

            tree = cd_trimul_tree(params, act.dtype)
            lc = {k_: v_ for k_, v_ in cfg.items() if k_ in CM.DEFAULT_CFG}
            return CM.triangle_multiplication(act, mask, tree, equation=EQUATIONS[equation], cfg=(lc or None))
        raise Refusal(
            "kernel %r does not support the triangle-multiplication module" % row,
            kind=ROW_ERROR,
            row=row,
            fallback="xla",
        )

    return _walk(
        sel,
        "triangle_multiplication",
        one,
        strict,
        probe=lambda arm: triangle_multiplication(
            *_concrete_zeros((act, mask, params)),
            equation=equation,
            form=form,
            unit=unit,
            word=arm,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


def glu_transposed_masked(
    x,
    weight,
    mask_t,
    *,
    activation=None,
    word: str = "glut",
    form: str = "af3",
    jax_line: Any = None,
    cc: Any = None,
    strict: bool = False,
    config: Optional[Dict[str, Any]] = None,
    selection: Optional[Selection] = None,
):
    """Apply a GLU with weight [C,2,F] to x [N,N,C], transpose to [F,N,N] and multiply by mask_t."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    N, C = int(x.shape[0]), int(x.shape[-1])
    F = int(weight.shape[-1])
    act_fn = activation if activation is not None else jax.nn.swish
    if selection is None:
        selection = resolve(
            "glut", family("glut", form=form, c=C, out=F), x.dtype, N, word=word, jax_line=jax_line, cc=cc
        )
    sel = selection

    def one(arm, row, ip, setting):
        if row == "glut":
            from .. import fpf_pallas_serve as S  # noqa: WPS433

            try:
                return forward_only(
                    lambda a, w_, m_: S.glu_transposed_masked(a, w_, m_, activation=act_fn, config=config),
                    "glut",
                    "tokamax_glu_T",
                )(x, weight, mask_t)
            except S.Refusal as e:
                raise Refusal(
                    "glut is unavailable: %s" % e, kind=getattr(e, "kind", ROW_ERROR), row=row, fallback="tokamax_glu_T"
                )
        w3 = weight if weight.ndim == 3 else weight.reshape(C, 2, F)
        if row == "tokamax_glu_T":
            tk = _tokamax()
            y = tk.gated_linear_unit(x, w3, activation=act_fn, implementation=None)
        elif row == "xla":
            ab = jnp.einsum("ijc,ckf->ijkf", x, w3.astype(x.dtype))
            y = act_fn(ab[..., 0, :]) * ab[..., 1, :]
        else:
            raise Refusal("kernel %r does not support the GLU prologue" % row, kind=ROW_ERROR, row=row, fallback="xla")
        return jnp.transpose(y, (2, 0, 1)) * mask_t

    return _walk(
        sel,
        "glu_transposed_masked",
        one,
        strict,
        probe=lambda arm: glu_transposed_masked(
            *_concrete_zeros((x, weight, mask_t)),
            activation=activation,
            word=arm,
            form=form,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


# (rows per program, num_warps) for C >= 128 on compute capability 8.x, where default tiles fail to launch.
SM80_TRANSITION_TILE = (32, 4)


def _cd_transition_sm80_tiles(LT) -> None:
    """Patch cd_transition's tile selection to use SM80_TRANSITION_TILE for C >= 128 on cc 8.x."""
    if getattr(LT, "_tiles_sm80_installed", False):
        return
    try:
        major = running_cc().split(".")[0]
    except Refusal:
        return
    if major != "8":
        LT._tiles_sm80_installed = True
        return
    own = LT._tiles

    def _tiles(C, H, _own=own):
        bm, bh, nw = _own(C, H)
        if C >= 128:
            return SM80_TRANSITION_TILE[0], bh, SM80_TRANSITION_TILE[1]
        return bm, bh, nw

    LT._tiles = _tiles
    LT._tiles_sm80_installed = True


def reference_transition(x, params: Dict[str, Any], *, activation: str, precision=None):
    """Compute upstream's Transition statement at x.dtype."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    dt = x.dtype
    c = lambda w: w.astype(dt)  # noqa: E731
    xn = _ln(x, params.get("ln_scale"), params.get("ln_offset")).astype(dt)
    if activation == "relu":
        h = jnp.einsum("...c,cf->...f", xn, c(params["w1"]), precision=precision)
        if params.get("b1") is not None:
            h = h + c(params["b1"])
        h = jax.nn.relu(h)
    else:
        F = int(params["w2"].shape[0])
        w1 = params["w1"] if params["w1"].ndim == 2 else params["w1"].reshape(params["w1"].shape[0], -1)
        ab = jnp.einsum("...c,cf->...f", xn, c(w1), precision=precision)
        h = jax.nn.swish(ab[..., :F]) * ab[..., F:]
    out = jnp.einsum("...f,fc->...c", h.astype(dt), c(params["w2"]), precision=precision)
    if params.get("b2") is not None:
        out = out + c(params["b2"])
    return out.astype(dt)


def transition(
    x,
    params: Dict[str, Any],
    *,
    activation: str,
    form: str = "af2",
    word: str,
    direction: str = "fwd",
    n_tokens: Optional[int] = None,
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    strict: bool = False,
    input_precision: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    selection: Optional[Selection] = None,
):
    """Run a Transition block with `activation` "relu" or "swiglu"."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    C = int(x.shape[-1])
    F = int(params["w2"].shape[0])
    n = int(n_tokens if n_tokens is not None else (x.shape[-2] if x.ndim >= 2 else x.shape[0]))
    if selection is None:
        selection = resolve(
            "transition",
            family("transition", form=form, activation=activation, c=C, factor=max(1, F // C)),
            x.dtype,
            n,
            word=word,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            prefer=prefer,
        )
    sel = selection
    f32 = dtype_word(x.dtype) == "f32"

    def one(arm, row, ip, setting):
        ip_ = ip or input_precision
        cfg = dict(sel.config if arm == sel.arm else setting_config(setting))
        cfg.update(config or {})
        if row == "xla":
            return reference_transition(x, params, activation=activation)
        if row == "fpf_transition":
            from ..fpf_pallas import transition_pallas as FT  # noqa: WPS433

            try:
                fn = lambda a, s_, o_, w1, w2, b2: FT.fused_transition(a, s_, o_, w1, w2, b2)  # noqa: E731
                return forward_only(fn, "fpf_transition", "xla")(
                    x, params.get("ln_scale"), params.get("ln_offset"), params["w1"], params["w2"], params.get("b2")
                )
            except ValueError as e:
                raise Refusal("fpf_transition: %s" % e, kind="not_supported", row=row, fallback="xla")
        if row == "mlp_transition":
            from .mlp_transition import mlp_transition_pallas as MT  # noqa: WPS433

            kw = dict(activation=activation)
            if f32:
                kw["f32_precision"] = ip_ or "tf32"
            try:
                if cfg.get("bwd") == "reference" and sel.direction == "fwdbwd":
                    op = MT.make_transition_op(bwd="reference", **kw)
                    return op(
                        x,
                        params.get("ln_scale"),
                        params.get("ln_offset"),
                        params["w1"],
                        params["w2"],
                        params.get("b1"),
                        params.get("b2"),
                    )
                fn = lambda a, s_, o_, w1, w2, b1, b2: MT.fused_transition(a, s_, o_, w1, w2, b1, b2, **kw)  # noqa: E731
                return forward_only(fn, "mlp_transition", "xla")(
                    x,
                    params.get("ln_scale"),
                    params.get("ln_offset"),
                    params["w1"],
                    params["w2"],
                    params.get("b1"),
                    params.get("b2"),
                )
            except MT.NotServed as e:
                raise Refusal(
                    "mlp_transition is unavailable: %s" % e,
                    kind=getattr(e, "kind", "not_supported"),
                    row=row,
                    fallback="xla",
                )
        if row == "cd_transition":
            from .cd_layers import layers_transition as LT  # noqa: WPS433

            if x.dtype != jnp.bfloat16:
                raise Refusal(
                    "cd_transition: only bf16 activations are supported, got %s. Use mlp_transition (f32 requires a "
                    "precision option) or the original implementation" % dtype_word(x.dtype),
                    kind="not_supported",
                    row=row,
                    fallback="xla",
                )
            _cd_transition_sm80_tiles(LT)
            wd = x.dtype  # Cast weights and biases to the activation dtype, bf16.
            b1 = params.get("b1").astype(wd) if params.get("b1") is not None else jnp.zeros((F,), wd)
            b2 = params.get("b2").astype(wd) if params.get("b2") is not None else jnp.zeros((C,), wd)
            sc = params.get("ln_scale") if params.get("ln_scale") is not None else jnp.ones((C,), jnp.float32)
            of = params.get("ln_offset") if params.get("ln_offset") is not None else jnp.zeros((C,), jnp.float32)
            return LT.transition(x, sc, of, params["w1"].astype(wd), b1, params["w2"].astype(wd), b2)
        if row == "tokamax_glu":
            tk = _tokamax()
            xn = _ln(x, params.get("ln_scale"), params.get("ln_offset")).astype(x.dtype)
            w1 = params["w1"]
            w3 = w1 if w1.ndim == 3 else w1.reshape(C, 2, F)
            h = tk.gated_linear_unit(
                xn, w3.astype(x.dtype), activation=jax.nn.swish, implementation=cfg.get("implementation")
            )
            out = jnp.einsum("...f,fc->...c", h.astype(x.dtype), params["w2"].astype(x.dtype))
            if params.get("b2") is not None:
                out = out + params["b2"].astype(x.dtype)
            return out.astype(x.dtype)
        raise Refusal("kernel %r does not support the transition" % row, kind=ROW_ERROR, row=row, fallback="xla")

    return _walk(
        sel,
        "transition",
        one,
        strict,
        probe=lambda arm: transition(
            *_concrete_zeros((x, params)),
            activation=activation,
            form=form,
            word=arm,
            direction=direction,
            n_tokens=n_tokens,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


def reference_layer_norm(x, scale, offset, *, eps: float = LN_EPS):
    return _ln(x, scale, offset, eps).astype(x.dtype)


def layer_norm(
    x,
    scale,
    offset,
    *,
    unit: str = "pair",
    word: str,
    direction: str = "fwd",
    n_tokens: Optional[int] = None,
    n_seq: Optional[int] = None,
    t: Optional[int] = None,
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    strict: bool = False,
    selection: Optional[Selection] = None,
):
    """Apply LayerNorm over the last axis with eps 1e-5 and f32 statistics."""
    C = int(x.shape[-1])
    n = int(n_tokens if n_tokens is not None else (x.shape[-2] if x.ndim >= 2 else x.shape[0]))
    if selection is None:
        selection = resolve(
            "ln",
            family("ln", unit=unit, c=C, n_seq=n_seq, t=t),
            x.dtype,
            n,
            word=word,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            prefer=prefer,
        )
    sel = selection

    def one(arm, row, ip, setting):
        if row == "xla":
            return reference_layer_norm(x, scale, offset)
        if row == "cd_ln":
            from .cd_layers import layers_ln as L  # noqa: WPS433

            if getattr(L, "jax", None) is None:
                raise Refusal(
                    "cd_ln: module imports could not be resolved in this environment",
                    kind=NEEDS_HAIKU,
                    row=row,
                    fallback="xla",
                )
            return L.layer_norm(x, scale, offset)
        raise Refusal("kernel %r does not support LayerNorm" % row, kind=ROW_ERROR, row=row, fallback="xla")

    return _walk(
        sel,
        "layer_norm",
        one,
        strict,
        probe=lambda arm: layer_norm(
            *_concrete_zeros((x, scale, offset)),
            unit=unit,
            word=arm,
            direction=direction,
            n_tokens=n_tokens,
            n_seq=n_seq,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


def _opm_project(act, mask, params, dt, precision=None):
    import jax.numpy as jnp  # noqa: WPS433

    c = lambda w: w.astype(dt)  # noqa: E731
    a = act
    if params.get("ln_scale") is not None:
        a = _ln(act, params["ln_scale"], params["ln_offset"]).astype(dt)
    m = mask.astype(dt)[..., None]
    left = m * (jnp.einsum("sna,ac->snc", a.astype(dt), c(params["left_w"]), precision=precision) + c(params["left_b"]))
    right = m * (
        jnp.einsum("sna,ac->snc", a.astype(dt), c(params["right_w"]), precision=precision) + c(params["right_b"])
    )
    return left, right


def reference_outer_product_mean(act, mask, params: Dict[str, Any], *, chunk: int = 128, precision=None):
    """Compute upstream's OuterProductMean statement at act.dtype."""
    import jax.numpy as jnp  # noqa: WPS433

    dt = act.dtype
    left, right = _opm_project(act, mask, params, dt, precision)
    S_, N, cc_ = (int(s) for s in left.shape)
    Fo = int(params["out_w"].shape[-1])
    ow = params["out_w"].astype(dt).reshape(cc_ * cc_, Fo)
    outs = []
    for i in range(0, N, chunk):
        lc = left[:, i : i + chunk]
        o4 = jnp.einsum("sic,sje->ijce", lc, right, precision=precision)
        outs.append(
            jnp.einsum("ijk,kf->ijf", o4.reshape(o4.shape[0], N, cc_ * cc_), ow, precision=precision)
            + params["out_b"].astype(dt)
        )
    out = jnp.concatenate(outs, 0)
    m = mask.astype(dt)
    norm = jnp.einsum("si,sj->ij", m, m, precision=precision)[..., None]
    return (out / (1e-3 + norm)).astype(dt)


def outer_product_mean(
    act,
    mask,
    params: Dict[str, Any],
    *,
    form: str = "af2",
    word: str,
    direction: str = "fwd",
    jax_line: Any = None,
    cc: Any = None,
    prefer: Optional[Sequence[str]] = None,
    strict: bool = False,
    input_precision: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    selection: Optional[Selection] = None,
):
    """Compute the outer-product mean of act [S,N,C_m] with mask [S,N]."""
    import jax.numpy as jnp  # noqa: WPS433

    S_, N, Cm = (int(s) for s in act.shape)
    c_ = int(params["left_w"].shape[-1])
    Fo = int(params["out_w"].shape[-1])
    if selection is None:
        depths = []
        for f in families("opm"):
            mm = f.split("_S")
            if f.startswith("%s_opm_cm%d_c%d_f%d_S" % (form, Cm, c_, Fo)):
                depths.append(int(mm[-1]))
        pick = (sorted(d for d in depths if d >= S_) or [max(depths)])[0] if depths else S_
        selection = resolve(
            "opm",
            family("opm", form=form, c_m=Cm, c=c_, f=Fo, n_seq=pick),
            act.dtype,
            N,
            word=word,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            prefer=prefer,
        )
    sel = selection
    f32 = dtype_word(act.dtype) == "f32"

    def one(arm, row, ip, setting):
        ip_ = ip or input_precision
        cfg = dict(sel.config if arm == sel.arm else setting_config(setting))
        cfg.update(config or {})
        dt = act.dtype
        if row == "xla":
            return reference_outer_product_mean(act, mask, params)
        if row in ("opm_two_launch", "opm_reassoc", "opm_stockbody"):
            from .opm_pallas import opm_pallas as OP  # noqa: WPS433

            left, right = _opm_project(act, mask, params, dt)
            w, b = params["out_w"].astype(dt), params["out_b"].astype(dt)
            if row == "opm_stockbody":
                return OP.opm_stock(left, right, mask.astype(dt), w, b)
            m = mask.astype(jnp.float32)
            norm = jnp.einsum("si,sj->ij", m, m)
            if row == "opm_reassoc":
                return OP.opm_reassoc(left, right, norm, w, b, precision=(ip_ if f32 else None) and None)
            kw = {}
            if f32 and ip_:
                kw["precision"] = ip_
            fn = lambda l_, r_, n_, w_, b_: OP.opm_two_launch(l_, r_, n_, w_, b_, **kw)  # noqa: E731
            return forward_only(fn, "opm_two_launch", "opm_reassoc")(left, right, norm, w, b)
        if row == "cd_opm":
            from .cd_layers import layers_opm as LO  # noqa: WPS433

            if getattr(LO, "jax", None) is None:
                raise Refusal("cd_opm: requires haiku to be importable", kind=NEEDS_HAIKU, row=row, fallback="xla")
            a = (
                _ln(act, params["ln_scale"], params["ln_offset"]).astype(dt)
                if params.get("ln_scale") is not None
                else act
            )
            lw, lb, rw, rb = (
                params["left_w"].astype(dt),
                params["left_b"].astype(dt),
                params["right_w"].astype(dt),
                params["right_b"].astype(dt),
            )
            left_lin = lambda x: jnp.einsum("sna,ac->snc", x, lw) + lb  # noqa: E731
            right_lin = lambda x: jnp.einsum("sna,ac->snc", x, rw) + rb  # noqa: E731
            return LO.outer_product_mean(
                a, mask, left_lin, right_lin, params["out_w"].astype(dt), params["out_b"].astype(dt)
            )
        raise Refusal(
            "kernel %r does not support the outer-product mean" % row, kind=ROW_ERROR, row=row, fallback="xla"
        )

    return _walk(
        sel,
        "outer_product_mean",
        one,
        strict,
        probe=lambda arm: outer_product_mean(
            *_concrete_zeros((act, mask, params)),
            form=form,
            word=arm,
            direction=direction,
            jax_line=jax_line,
            cc=cc,
            strict=True,
        ),
    )


def report() -> Dict[str, Any]:
    """Return counts of successful and rejected calls, and the last rejection."""
    return {"counts": dict(COUNTS), "last_refusal": dict(LAST_REFUSAL)}
