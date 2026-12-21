"""Compute OuterProductMean without the transposed [N, N, C1*C2] intermediate.

Implements AlphaFold 2 / AlphaFold-Multimer Evoformer, Suppl. Alg. 10, following
alphafold/model/modules.py::OuterProductMean. `opm_two_launch` (forward only) computes the outer
product in XLA, then a Pallas kernel applies the projection, bias and normalization. `opm_reassoc`
contracts `left` with the weights first, which is cheaper for shallow MSAs. Neither is bit-identical
to upstream. `opm_stock` reproduces upstream's body op for op (chunked scan, same einsum strings,
same rounding points).
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

_CP = getattr(plgpu, "CompilerParams", None) or getattr(plgpu, "TritonCompilerParams")
F32, BF16 = jnp.float32, jnp.bfloat16
EPS = 1e-3  # Matches the epsilon in upstream OuterProductMean.
STOCK_CHUNK = 128  # Matches config.model.embeddings_and_evoformer.evoformer.outer_product_mean.chunk_size.
INT32_MAX = 2**31 - 1
INDEX_OVER_INT32 = "index_over_int32"
DEFAULT_CHUNK_BYTES = 512 * 2**20  # Maximum bytes of one chunk's intermediate.
DEFAULT_CFG = dict(bi=2, bj=64, cc=1, warps=4, stages=3)
PRECISIONS = ("tf32", "tf32x3", "ieee")


class IndexWidthError(ValueError):
    """Raised when one launch could index more than 2^31 - 1 elements."""

    kind = INDEX_OVER_INT32


def check_index_width(**elements) -> None:
    for name, n in elements.items():
        if int(n) > INT32_MAX:
            raise IndexWidthError(
                f"{INDEX_OVER_INT32}: {name} has {int(n)} elements > 2^31-1 in one launch; lower chunk_bytes"
            )


def _dot_precision(dtype, precision):
    if jnp.dtype(dtype) != jnp.dtype(F32):
        return None
    if precision == "tf32":
        return lax.Precision.DEFAULT
    if precision == "ieee":
        return lax.Precision.HIGHEST
    if precision == "tf32x3":
        preset = getattr(getattr(lax, "DotAlgorithmPreset", None), "TF32_TF32_F32_X3", None)
        if preset is None:
            raise ValueError(
                "precision 'tf32x3' requires lax.DotAlgorithmPreset.TF32_TF32_F32_X3, which this jax "
                "version does not provide"
            )
        return preset
    raise ValueError(f"f32 operands require a precision, expected one of {PRECISIONS}, got {precision!r}")


def _proj_kernel(o_ref, w_ref, b_ref, n_ref, out_ref, *, bi, bj, c1, c2, f, cc, precision):
    steps = c1 // cc

    def body(t, acc):
        cs = pl.ds(t * cc, cc)
        x = o_ref[:, cs, :, :]
        w = w_ref[cs, :, :]
        if cc == 1:
            x = x.reshape(bi * bj, c2)
            w = w.reshape(c2, f)
        else:
            x = jnp.transpose(x, (0, 2, 1, 3)).reshape(bi * bj, cc * c2)
            w = w.reshape(cc * c2, f)
        return acc + jnp.dot(x, w, preferred_element_type=F32, precision=precision)

    acc = lax.fori_loop(0, steps, body, jnp.zeros((bi * bj, f), F32))
    acc = acc + b_ref[...].astype(F32)[None, :]
    den = EPS + n_ref[...].astype(F32).reshape(bi * bj, 1)
    out_ref[...] = (acc / den).reshape(bi, bj, f).astype(out_ref.dtype)


def opm_project_pallas(
    o4, w, b, norm, *, out_dtype=None, bi=2, bj=64, cc=1, warps=4, stages=3, precision=None, interpret=False
):
    """Project the outer product o4 [Ni, C1, Nj, C2] with w [C1, C2, F], add b and normalize."""
    ni, c1, nj, c2 = o4.shape
    f = w.shape[-1]
    assert w.shape == (c1, c2, f) and b.shape == (f,) and norm.shape == (ni, nj), (
        o4.shape,
        w.shape,
        b.shape,
        norm.shape,
    )
    assert ni % bi == 0 and nj % bj == 0 and c1 % cc == 0 and bi * bj >= 16, (o4.shape, bi, bj, cc)
    for v in (bi, bj, cc, c2, f):
        assert v & (v - 1) == 0, f"tile sizes must be powers of two, got {(bi, bj, cc, c2, f)}"
    check_index_width(o4=o4.size, out=ni * nj * f)
    out_dtype = out_dtype or o4.dtype
    kern = functools.partial(
        _proj_kernel, bi=bi, bj=bj, c1=c1, c2=c2, f=f, cc=cc, precision=_dot_precision(o4.dtype, precision)
    )
    kw = dict(interpret=True) if interpret else dict(compiler_params=_CP(num_warps=warps, num_stages=stages))
    return pl.pallas_call(
        kern,
        grid=(ni // bi, nj // bj),
        in_specs=[
            pl.BlockSpec((bi, c1, bj, c2), lambda i, j: (i, 0, j, 0)),
            pl.BlockSpec((c1, c2, f), lambda i, j: (0, 0, 0)),
            pl.BlockSpec((f,), lambda i, j: (0,)),
            pl.BlockSpec((bi, bj), lambda i, j: (i, j)),
        ],
        out_specs=pl.BlockSpec((bi, bj, f), lambda i, j: (i, j, 0)),
        out_shape=jax.ShapeDtypeStruct((ni, nj, f), out_dtype),
        name="opm_project",
        **kw,
    )(o4, w.astype(o4.dtype), b, norm)


def plan_rows(n, c1, c2, itemsize, bi, bj, chunk_bytes=DEFAULT_CHUNK_BYTES):
    """Choose padded sizes and row chunks so each chunk's outer product fits in `chunk_bytes`."""
    nj = -(-n // bj) * bj
    row_bytes = c1 * nj * c2 * itemsize
    max_rows = max(bi, (chunk_bytes // row_bytes) // bi * bi)
    n_chunks = -(-n // max_rows)
    ci = -(-(-(-n // n_chunks)) // bi) * bi
    return ci * n_chunks, nj, ci, n_chunks


def mask_norm(mask):
    m = mask.astype(F32)
    return lax.dot_general(m, m, (((0,), (0,)), ((), ())), precision=lax.Precision.HIGHEST, preferred_element_type=F32)


def opm_two_launch(
    left, right, norm, w, b, *, cfg=None, chunk_bytes=DEFAULT_CHUNK_BYTES, precision=None, interpret=False
):
    """Compute OuterProductMean with an XLA matmul and the Pallas projection kernel.

    Callers must pass `left` and `right` already masked.
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    bi, bj = int(cfg["bi"]), int(cfg["bj"])
    s, n, c1 = left.shape
    c2 = right.shape[-1]
    f = w.shape[-1]
    dt = left.dtype
    ni, nj, ci, n_chunks = plan_rows(n, c1, c2, jnp.dtype(dt).itemsize, bi, bj, chunk_bytes)
    lp = jnp.pad(left, ((0, 0), (0, ni - n), (0, 0))) if ni != n else left
    rp = jnp.pad(right, ((0, 0), (0, nj - n), (0, 0))) if nj != n else right
    npad = jnp.pad(norm.astype(F32), ((0, ni - n), (0, nj - n))) if (ni != n or nj != n) else norm.astype(F32)
    r2 = rp.reshape(s, nj * c2)
    lc = lp.reshape(s, n_chunks, ci * c1)
    nc = npad.reshape(n_chunks, ci, nj)

    def one(args):
        l2, nrm = args
        o = lax.dot_general(l2, r2, (((0,), (0,)), ((), ())), preferred_element_type=dt)
        return opm_project_pallas(
            o.reshape(ci, c1, nj, c2),
            w,
            b,
            nrm,
            out_dtype=dt,
            bi=bi,
            bj=bj,
            cc=int(cfg["cc"]),
            warps=int(cfg["warps"]),
            stages=int(cfg["stages"]),
            precision=precision,
            interpret=interpret,
        )

    if n_chunks == 1:
        out = one((lc[:, 0], nc[0]))
    else:
        out = lax.map(one, (jnp.moveaxis(lc, 1, 0), nc)).reshape(ni, nj, f)
    return out[:n, :n] if (ni != n or nj != n) else out


def reassoc_wins(s, c1=32, c2=32, f=128) -> bool:
    """Return True if contracting `left` with `w` first needs fewer FLOPs."""
    return s * f < c1 * (s + f)


def opm_reassoc(left, right, norm, w, b, *, chunk_bytes=DEFAULT_CHUNK_BYTES, precision=None):
    s, n, c1 = left.shape
    c2 = right.shape[-1]
    f = w.shape[-1]
    dt = left.dtype
    t = jnp.einsum("sic,cef->sief", left, w.astype(dt), preferred_element_type=F32, precision=precision).astype(dt)
    bf = b.astype(F32)
    rows = max(1, min(n, chunk_bytes // (n * f * 4)))
    n_chunks = -(-n // rows)
    rows = -(-n // n_chunks)
    npad = rows * n_chunks

    def one(args):
        tc, nrm = args
        acc = jnp.einsum("sje,sief->ijf", right, tc, preferred_element_type=F32, precision=precision)
        return ((acc + bf) / (EPS + nrm)[..., None]).astype(dt)

    nf = norm.astype(F32)
    if n_chunks == 1:
        return one((t, nf))
    tp = jnp.pad(t, ((0, 0), (0, npad - n), (0, 0), (0, 0))) if npad != n else t
    nfp = jnp.pad(nf, ((0, npad - n), (0, 0))) if npad != n else nf
    out = lax.map(
        one, (jnp.moveaxis(tp.reshape(s, n_chunks, rows, c2, f), 1, 0), nfp.reshape(n_chunks, rows, n))
    ).reshape(npad, n, f)
    return out[:n]


def opm_stock(left, right, mask, w, b, *, chunk_size=STOCK_CHUNK):
    """Reproduce the upstream op for already projected and masked arrays.

    Follows alphafold-colabfold 2.3.13 modules.py:1649-1672 + mapping.sharded_apply's scan + remainder.
    """
    dt = left.dtype
    s, n, c1 = left.shape
    f = w.shape[-1]

    def compute_chunk(left_chunk):
        lt = jnp.transpose(left_chunk, [0, 2, 1])
        act = jnp.einsum("acb,ade->dceb", lt, right)
        act = jnp.einsum("dceb,cef->dbf", act, w.astype(dt)) + b.astype(dt)
        return jnp.transpose(act, [1, 0, 2])

    n_full, rem = divmod(n, chunk_size)
    if rem == 0 and n_full > 0:
        n_scan, last = n_full - 1, chunk_size  # Run the last full chunk outside the scan.
    else:
        n_scan, last = n_full, rem
    out = jnp.zeros((n, n, f), dt)

    def step(o, start):
        blk = compute_chunk(lax.dynamic_slice_in_dim(left, start, chunk_size, axis=1))
        return lax.dynamic_update_slice_in_dim(o, blk, start, axis=0), ()

    if n_scan > 0:
        out, _ = lax.scan(step, out, jnp.arange(n_scan) * chunk_size)
    blk = compute_chunk(lax.dynamic_slice_in_dim(left, n - last, last, axis=1))
    out = lax.dynamic_update_slice_in_dim(out, blk, n - last, axis=0)
    m = mask.astype(dt)[..., None]
    nrm = jnp.einsum("abc,adc->bdc", m, m)
    return out / (EPS + nrm)


def opm_reference(left, right, mask, w, b, *, dtype=jnp.float64):
    hp = lax.Precision.HIGHEST
    l, r, m = left.astype(dtype), right.astype(dtype), mask.astype(dtype)
    o = jnp.einsum("sic,sje->icje", l, r, precision=hp)
    acc = jnp.einsum("icje,cef->ijf", o, w.astype(dtype), precision=hp) + b.astype(dtype)
    nrm = jnp.einsum("si,sj->ij", m, m, precision=hp)
    return acc / (EPS + nrm)[..., None]
