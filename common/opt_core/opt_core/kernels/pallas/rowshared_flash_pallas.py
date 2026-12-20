"""Pallas flash attention forward pass with a pair bias shared by all batch rows.

Each program loads a bias tile once and reuses it for `rows` batch rows. q is [B, H, Sq, D], k and v
are [B, H, Sk, D], bias is [H, Sq, Sk] and kmask is [B, Sk].
"""

import functools, math, os, sys
import jax, jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

_CP = getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams")
LOG2E = math.log2(math.e)
NEG = -1e30  # Mask value for fp32 logits, as in af2_flash_pallas._fwd_kernel.
I32_LIMIT = 2**31  # Element limit for one pallas_call operand.
ORDERS = ("legacy", "grouped")
F32_PRECISIONS = ("tf32", "ieee", "bf16")
_F32_PREC = {"ieee": jax.lax.Precision.HIGHEST, "tf32": jax.lax.Precision.DEFAULT}
_PL_LOAD, _PL_STORE = getattr(pl, "load", None), getattr(pl, "store", None)


class RowAttnRefusal(RuntimeError):
    def __init__(self, kind, detail=""):
        self.kind, self.detail = kind, detail
        super().__init__(f"rowattn: {kind}" + (f" — {detail}" if detail else ""))


def _load(ref, idx, mask=None, other=None):
    if _PL_LOAD is not None:
        try:
            return _PL_LOAD(ref, idx, mask=mask, other=other)
        except TypeError:
            pass
    return plgpu.load(ref.at[idx], mask=mask, other=other)


def _store(ref, idx, val, mask=None):
    if _PL_STORE is not None:
        try:
            return _PL_STORE(ref, idx, val, mask=mask)
        except TypeError:
            pass
    return plgpu.store(ref.at[idx], val, mask=mask)


def _dot(a, b, f32p="ieee"):
    if a.dtype == jnp.float32:
        if f32p == "bf16":
            return jnp.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return jnp.dot(a, b, preferred_element_type=jnp.float32, precision=_F32_PREC[f32p])
    return jnp.dot(a, b, preferred_element_type=jnp.float32, precision=None)


def _fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    b_ref,
    m_ref,
    o_ref,
    lse_ref,
    *,
    sm_scale,
    bq,
    bk,
    sq,
    sk,
    rows,
    nb,
    nrb,
    order,
    gb,
    ngroups,
    f32p,
):
    """Compute attention for `rows` batch rows of one query block and head.

    Shapes: q_ref/o_ref [rows, bq, D], k_ref/v_ref [rows, sk, D], b_ref [bq, sk], m_ref [rows, sk],
    lse_ref [rows, bq].
    """
    D = q_ref.shape[-1]
    if order == "legacy":
        iq = pl.program_id(0)
        rb = pl.program_id(2)
        live = None
    else:
        iq = pl.program_id(1)
        rb_raw = (pl.program_id(2) % ngroups) * gb + pl.program_id(0)
        live = rb_raw < nrb  # The last group may be short, so extra programs do nothing.
        rb = jnp.minimum(rb_raw, nrb - 1)
    q_valid = (iq * bq + jnp.arange(bq)) < sq
    partial_rows = (nb % rows) != 0
    rv = [((rb * rows + r) < nb) if partial_rows else None for r in range(rows)]

    def _and(mask, r):
        return mask if rv[r] is None else (mask & rv[r])

    # Use int32 row indices because JAX 0.5.3 interpret-mode loads reject Python ints.
    ri = [jnp.asarray(r, jnp.int32) for r in range(rows)]

    def run():
        qs = [
            _load(q_ref, (ri[r], slice(None), slice(None)), mask=_and(q_valid[:, None], r), other=0.0)
            for r in range(rows)
        ]
        init = tuple(
            (jnp.zeros((bq, D), jnp.float32), jnp.full((bq,), -jnp.inf, jnp.float32), jnp.zeros((bq,), jnp.float32))
            for _ in range(rows)
        )

        def body(j, carry):
            kidx = j * bk + jnp.arange(bk)
            kv = kidx < sk
            ks = pl.dslice(j * bk, bk)
            # Bias tile [bq, bk], loaded once for all rows.
            b = _load(b_ref, (slice(None), ks), mask=q_valid[:, None] & kv[None, :], other=0.0).astype(jnp.float32)
            out = []
            for r in range(rows):
                acc, m_i, l_i = carry[r]
                k = _load(k_ref, (ri[r], ks, slice(None)), mask=_and(kv[:, None], r), other=0.0)
                v = _load(v_ref, (ri[r], ks, slice(None)), mask=_and(kv[:, None], r), other=0.0)
                km = _load(m_ref, (ri[r], ks), mask=_and(kv, r), other=False)
                s = _dot(qs[r], k.T, f32p) * sm_scale + b
                s = jnp.where(km[None, :], s, NEG)
                m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
                alpha = jnp.exp2((m_i - m_new) * LOG2E)
                p = jnp.exp2((s - m_new[:, None]) * LOG2E)
                l_new = alpha * l_i + p.sum(axis=1)
                acc = acc * alpha[:, None] + _dot(p.astype(v.dtype), v, f32p)
                out.append((acc, m_new, l_new))
            return tuple(out)

        fin = jax.lax.fori_loop(0, pl.cdiv(sk, bk), body, init)
        for r in range(rows):
            acc, m_i, l_i = fin[r]
            o = acc / l_i[:, None]
            _store(o_ref, (ri[r], slice(None), slice(None)), o.astype(o_ref.dtype), mask=_and(q_valid[:, None], r))
            _store(lse_ref, (ri[r], slice(None)), m_i + jnp.log(l_i), mask=_and(q_valid, r))

    if live is None:
        run()
    else:
        pl.when(live)(run)


def _fwd_call(
    q, k, v, bias, kmask, *, sm_scale, bq, bk, num_warps, num_stages, rows, order, group_rows, f32p, interpret
):
    B, H, Sq, D = q.shape
    Sk = k.shape[2]
    R = int(rows)
    nrb = -(-B // R)
    nq = pl.cdiv(Sq, bq)
    if order == "legacy":
        gb, ngroups = nrb, 1
        grid = (nq, H, nrb)
        rowmap = lambda i, h, b: (b, h, i)
    else:
        gb = max(1, min(nrb, int(group_rows) // R))
        ngroups = -(-nrb // gb)
        grid = (gb, nq, H * ngroups)
        rowmap = lambda r0, i, hg: (jnp.minimum((hg % ngroups) * gb + r0, nrb - 1), hg // ngroups, i)
    if grid[1] > 65535 or grid[2] > 65535:
        raise RowAttnRefusal("bad_tiles", f"launch grid {grid} exceeds the CUDA y/z limit 65535")

    def spec_q(*g):
        rb, h, i = rowmap(*g)
        return (rb, h, i, 0)

    def spec_kv(*g):
        rb, h, i = rowmap(*g)
        return (rb, h, 0, 0)

    def spec_bias(*g):
        rb, h, i = rowmap(*g)
        return (h, i, 0)

    def spec_mask(*g):
        rb, h, i = rowmap(*g)
        return (rb, 0)

    def spec_lse(*g):
        rb, h, i = rowmap(*g)
        return (rb, h, i)

    kern = functools.partial(
        _fwd_kernel,
        sm_scale=sm_scale,
        bq=bq,
        bk=bk,
        sq=Sq,
        sk=Sk,
        rows=R,
        nb=B,
        nrb=nrb,
        order=order,
        gb=gb,
        ngroups=ngroups,
        f32p=f32p,
    )
    kw = dict(interpret=True) if interpret else dict(compiler_params=_CP(num_warps=num_warps, num_stages=num_stages))
    o, lse = pl.pallas_call(
        kern,
        grid=grid,
        in_specs=[
            pl.BlockSpec((R, None, bq, D), spec_q),
            pl.BlockSpec((R, None, Sk, D), spec_kv),
            pl.BlockSpec((R, None, Sk, D), spec_kv),
            pl.BlockSpec((None, bq, Sk), spec_bias),
            pl.BlockSpec((R, Sk), spec_mask),
        ],
        out_specs=[pl.BlockSpec((R, None, bq, D), spec_q), pl.BlockSpec((R, None, bq), spec_lse)],
        out_shape=[jax.ShapeDtypeStruct((B, H, Sq, D), q.dtype), jax.ShapeDtypeStruct((B, H, Sq), jnp.float32)],
        name=f"rowattn_fwd_r{R}_{order}",
        **kw,
    )(q, k, v, bias, kmask)
    return o, lse


def max_rows_i32(H, Sq, Sk, D):
    """Return the most batch rows per call that keep q, k, v and the output below 2**31 elements."""
    per_row = H * max(Sq, Sk) * D
    return (I32_LIMIT - 1) // per_row


def check_index_space(B, H, Sq, Sk, D):
    """Return a batch chunk size that keeps int32 offsets valid, or raise."""
    if H * Sq * Sk >= I32_LIMIT:
        raise RowAttnRefusal(
            "index_ge_2p31",
            f"pair bias [H={H},Sq={Sq},Sk={Sk}] has {H * Sq * Sk} elements >= 2**31 (int32 element offsets)",
        )
    mr = max_rows_i32(H, Sq, Sk, D)
    if mr < 1:
        raise RowAttnRefusal("index_ge_2p31", f"one batch row [H={H},S={max(Sq, Sk)},D={D}] has >= 2**31 elements")
    return min(B, mr)


def _fwd(q, k, v, bias, kmask, **kw):
    B, H, Sq, D = q.shape
    Sk = k.shape[2]
    chunk = check_index_space(B, H, Sq, Sk, D)
    R = int(kw["rows"])
    if chunk < B:
        chunk = max(R, (chunk // R) * R)
    if chunk >= B:
        return _fwd_call(q, k, v, bias, kmask, **kw)
    outs = [
        _fwd_call(q[s : s + chunk], k[s : s + chunk], v[s : s + chunk], bias, kmask[s : s + chunk], **kw)
        for s in range(0, B, chunk)
    ]
    return jnp.concatenate([o for o, _ in outs], axis=0), jnp.concatenate([l for _, l in outs], axis=0)


def _carried_kernel():
    """Return the af2_flash_pallas module, preferring one already imported."""
    m = sys.modules.get("af2_flash_pallas")
    if m is not None:
        return m
    try:
        from ..pallas_attn import af2_flash_pallas as m  # noqa: WPS433

        return m
    except Exception:  # noqa: BLE001
        import importlib

        return importlib.import_module("af2_flash_pallas")


_BUILT = {}


def make_rowshared_attention(
    bq=64,
    bk=64,
    num_warps=4,
    num_stages=2,
    rows=1,
    order="legacy",
    group_rows=32,
    f32_precision=None,
    differentiable=True,
    interpret=None,
):
    """Build the attention op `f(q, k, v, bias, kmask, sm_scale) -> o`.

    `f.with_lse` returns `(o, lse)`. `rows` must be 1, 2, 4 or 8. With order `grouped`, `group_rows`
    must be a multiple of `rows`.
    """
    if int(rows) not in (1, 2, 4, 8):
        raise RowAttnRefusal("bad_rows", f"rows={rows!r} not in (1, 2, 4, 8)")
    if order not in ORDERS:
        raise RowAttnRefusal("bad_order", f"order={order!r} not in {ORDERS}")
    if order == "grouped" and (int(group_rows) < int(rows) or int(group_rows) % int(rows)):
        raise RowAttnRefusal("bad_order", f"group_rows={group_rows} must be a positive multiple of rows={rows}")
    for name, t in (("bq", bq), ("bk", bk)):
        if int(t) < 16 or (int(t) & (int(t) - 1)):
            raise RowAttnRefusal("bad_tiles", f"{name}={t} must be a power of two >= 16")
    f32p = (
        f32_precision if f32_precision is not None else (os.environ.get("AF_PALLAS_ATTN_F32_PRECISION", "") or "ieee")
    )
    f32p = {"highest": "ieee"}.get(f32p, f32p)
    if f32p not in F32_PRECISIONS:
        raise ValueError(f"f32_precision={f32p!r} not in {F32_PRECISIONS}")
    interp = bool(interpret)
    kw = dict(
        bq=int(bq),
        bk=int(bk),
        num_warps=int(num_warps),
        num_stages=int(num_stages),
        rows=int(rows),
        order=order,
        group_rows=int(group_rows),
        f32p=f32p,
        interpret=interp,
    )

    def _check(q):
        if q.shape[-1] < 16:
            raise RowAttnRefusal(
                "head_dim_lt_16",
                f"D={q.shape[-1]} must be >= 16 for Triton dot operands (zero-pad it, as "
                "pallas_attn_serve.pad_head_dim does)",
            )

    @functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
    def rowshared_attn(q, k, v, bias, kmask, sm_scale):
        _check(q)
        return _fwd(q, k, v, bias, kmask, sm_scale=sm_scale, **kw)[0]

    def f_fwd(q, k, v, bias, kmask, sm_scale):
        _check(q)
        o, lse = _fwd(q, k, v, bias, kmask, sm_scale=sm_scale, **kw)
        return o, (q, k, v, bias, kmask, o, lse)

    def f_bwd(sm_scale, res, do):
        if not differentiable:
            raise RowAttnRefusal(
                "backward_not_built", "built with differentiable=False, so gradients are not supported"
            )
        K0 = _carried_kernel()
        q, k, v, bias, kmask, o, lse = res
        dq, dk, dv, dbias = K0._bwd(
            q, k, v, bias, kmask, o, lse, do,
            sm_scale=sm_scale,
            bq=64,
            bk=64,
            num_warps=4,
            num_stages=2,
            dbias_dtype=bias.dtype,
            precise=False,
            f32p="ieee",
            dq_mode="kernel",
            dbias_mode="xla",
        )
        return dq, dk, dv, dbias, None

    rowshared_attn.defvjp(f_fwd, f_bwd)

    def with_lse(q, k, v, bias, kmask, sm_scale):
        _check(q)
        return _fwd(q, k, v, bias, kmask, sm_scale=sm_scale, **kw)

    meta = dict(kw, differentiable=bool(differentiable))
    _BUILT[id(rowshared_attn)] = meta
    try:
        rowshared_attn.with_lse = with_lse
        rowshared_attn.tiles = dict(meta)
    except Exception:  # noqa: BLE001
        pass
    return rowshared_attn


def describe_op(op):
    return dict(_BUILT.get(id(op), {}))


def finite_sentinel(o):
    return jnp.all(jnp.isfinite(o.astype(jnp.float32)))


def reference_attention_f64(q, k, v, bias, kmask, sm_scale):
    import numpy as np

    q64, k64, v64, b64 = (np.asarray(x.astype(jnp.float32)).astype(np.float64) for x in (q, k, v, bias))
    m = np.asarray(kmask)
    s = np.einsum("bhqd,bhkd->bhqk", q64, k64) * float(sm_scale) + b64[None]
    s = np.where(m[:, None, None, :], s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=-1, keepdims=True)
    return np.einsum("bhqk,bhkd->bhqd", p, v64)
