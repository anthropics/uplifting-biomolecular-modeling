"""Float32 Pallas kernels for the triangle attention and triangle multiplication blocks.

Each call must specify a matmul precision:
    tf32: Triton's default f32 dot, with tf32 operands.
    tf32x3: 3-pass tf32 through the TF32_TF32_F32_X3 dot-algorithm preset.
    ieee: f32 FMA dots (Precision.HIGHEST), slow and meant for validation.
Weights ending in `_kt` have shape [out, in].
"""

from types import SimpleNamespace
from typing import Any, Dict

PRECISIONS = ("tf32", "tf32x3", "ieee")
PRECISION_WORDS_HELP = (
    "'tf32' (fastest), 'tf32x3' (f32-class accuracy, faster than XLA for triangle attention but slower for triangle "
    "multiplication), 'ieee' (CUDA-core FMA, for validation only)"
)
DEFAULT_PRECISION = None  # No default, so callers must choose a precision.
# Default H100 tile settings. A caller's `cfg` overrides them.
DEFAULT_CFG = dict(t1=64, w1=4, hc1=128, t2=64, w2=4, hc2=64, bq=64, bk=64, wa=4, sa=2, vt=1)
TRIMUL_DEFAULT_CFG = dict(t1=64, w1=4, hc1=32, t2=64, w2=4, hc2=32, ein="xla")
TRIMUL_EQUATIONS = ("ikc,jkc->ijc", "kjc,kic->ijc")
_NS: Dict[str, Any] = {}


def _carried():
    from . import fpf_pallas_serve as S  # noqa: WPS433

    return S.kernels()


def _ns() -> SimpleNamespace:
    """Build and cache the f32 kernels on first use."""
    if "ns" in _NS:
        return _NS["ns"]
    import functools  # noqa: WPS433
    import math  # noqa: WPS433
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    from jax.experimental import pallas as pl  # noqa: WPS433

    K, A = _carried()  # K is the triangle multiplication module, A the attention module.
    F32 = jnp.float32
    _CP, LOG2E, NEG, _ln = A._CP, A.LOG2E, A.NEG, A._ln
    presets = getattr(jax.lax, "DotAlgorithmPreset", None)
    PREC = {
        "tf32": None,
        # 3-pass tf32 is available only as a dot-algorithm preset.
        "tf32x3": getattr(presets, "TF32_TF32_F32_X3", None) if presets is not None else None,
        "ieee": jax.lax.Precision.HIGHEST,
    }

    def _prec(name):
        if name is None or name == "std":
            raise ValueError("fpf_pallas_f32: precision_required: precision must be one of " + PRECISION_WORDS_HELP)
        if name not in PREC:
            raise ValueError(
                f"fpf_pallas_f32: invalid precision {name!r}, expected one of {PRECISIONS}: " + PRECISION_WORDS_HELP
            )
        if name == "tf32x3" and PREC[name] is None:
            raise ValueError(
                "fpf_pallas_f32: precision 'tf32x3' requires jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3, which is "
                "not available in this version of jax. Use 'ieee' or 'tf32'."
            )
        return PREC[name]

    def _dot_t(a, bt, prec):
        """Return a @ bt.T in f32, where a is [M, K] and bt is [N, K]."""
        return jax.lax.dot_general(a, bt, (((1,), (1,)), ((), ())), precision=prec, preferred_element_type=F32)

    def _dot(a, b, prec):
        return jnp.dot(a, b, precision=prec, preferred_element_type=F32)

    def _pa1f_kernel(x_ref, s_ref, o_ref, wq_ref, wk_ref, wv_ref, wb_ref, q_ref, k_ref, v_ref, b_ref, *, prec, vt, hc):
        xn = _ln(x_ref[...].astype(F32), s_ref[...], o_ref[...])
        HD = k_ref.shape[-1]
        for c0 in range(0, HD, hc):  # Chunk output columns to bound the f32 weight tile per program.
            q_ref[:, c0 : c0 + hc] = _dot_t(xn, wq_ref[c0 : c0 + hc, :], prec).astype(q_ref.dtype)
            k_ref[:, c0 : c0 + hc] = _dot_t(xn, wk_ref[c0 : c0 + hc, :], prec).astype(k_ref.dtype)
            v = _dot_t(xn, wv_ref[c0 : c0 + hc, :], prec)
            if vt:
                v_ref[c0 : c0 + hc, :] = v.T.astype(v_ref.dtype)  # Transpose v so the sequence axis is contiguous.
            else:
                v_ref[:, c0 : c0 + hc] = v.astype(v_ref.dtype)
        b_ref[...] = _dot_t(xn, wb_ref[...], prec).astype(b_ref.dtype)  # Pair-bias logits, heads padded to 16 columns.

    def attn_prologue_f32(
        act,
        ln_scale,
        ln_offset,
        wq_kt,
        wk_kt,
        wv_kt,
        wb_kt,
        *,
        transpose,
        t=32,
        num_warps=4,
        num_stages=2,
        precision=None,
        vt=0,
        hc=32,
    ):
        """Compute the LayerNorm and the q, k, v and pair-bias projections of act [N, N, C].

        Returns q, k [N, N, HD], v [N, N, HD] or [N, HD, N] if `vt`, and bias [N, N, 16]. The bias
        keeps act's layout even when `transpose` is set.
        """
        N, _, C = act.shape
        HD = wq_kt.shape[0]
        NB = wb_kt.shape[0]
        hc = min(int(hc), HD)
        assert N % t == 0 and HD % hc == 0, (N, t, HD, hc)
        if not transpose:
            x_spec = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
            b_spec = pl.BlockSpec((None, t, NB), lambda i, jb: (i, jb, 0))
        else:
            x_spec = pl.BlockSpec((t, None, C), lambda i, jb: (jb, i, 0))
            b_spec = pl.BlockSpec((t, None, NB), lambda i, jb: (jb, i, 0))
        qk_spec = pl.BlockSpec((None, t, HD), lambda i, jb: (i, jb, 0))
        v_spec = pl.BlockSpec((None, HD, t), lambda i, jb: (i, 0, jb)) if vt else qk_spec
        vec = pl.BlockSpec((C,), lambda i, jb: (0,))
        mat = pl.BlockSpec((HD, C), lambda i, jb: (0, 0))
        matb = pl.BlockSpec((NB, C), lambda i, jb: (0, 0))
        sd = jax.ShapeDtypeStruct
        return pl.pallas_call(
            functools.partial(_pa1f_kernel, prec=precision, vt=vt, hc=hc),
            grid=(N, N // t),
            in_specs=[x_spec, vec, vec, mat, mat, mat, matb],
            out_specs=[qk_spec, qk_spec, v_spec, b_spec],
            out_shape=[
                sd((N, N, HD), F32),
                sd((N, N, HD), F32),
                sd((N, HD, N) if vt else (N, N, HD), F32),
                sd((N, N, NB), F32),
            ],
            compiler_params=_CP(num_warps=num_warps, num_stages=num_stages),
            name="triattn_prologue_f32",
        )(act, ln_scale, ln_offset, wq_kt, wk_kt, wv_kt, wb_kt)

    def _faf_kernel(q_ref, k_ref, v_ref, b_ref, m_ref, o_ref, *, bk, nk, qk_scale, prec, vt):
        bq, D = q_ref.shape
        q = q_ref[...].astype(F32)
        m_i = jnp.full((bq,), NEG, F32)
        l_i = jnp.zeros((bq,), F32)
        acc = jnp.zeros((bq, D), F32)

        def body(j, carry):
            acc, m_i, l_i = carry
            ks = pl.ds(j * bk, bk)
            k = k_ref[ks, :].astype(F32)
            s = _dot_t(q, k, prec) * qk_scale + b_ref[:, ks].astype(F32) * LOG2E  # [bq, bk] logits in the log2 domain.
            s = jnp.where(m_ref[ks][None, :], s, NEG)
            m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
            alpha = jnp.exp2(m_i - m_new)
            p = jnp.exp2(s - m_new[:, None])
            l_new = alpha * l_i + p.sum(axis=1)
            if vt:
                pv = _dot_t(p, v_ref[:, ks].astype(F32), prec)
            else:
                pv = _dot(p, v_ref[ks, :].astype(F32), prec)
            return acc * alpha[:, None] + pv, m_new, l_new

        acc, m_i, l_i = jax.lax.fori_loop(0, nk, body, (acc, m_i, l_i))
        o_ref[...] = (acc / l_i[:, None]).astype(o_ref.dtype)

    def flash_attention_bshd_f32(q, k, v, bias, mask, *, bq=64, bk=32, num_warps=4, num_stages=2, precision=None, vt=0):
        """Compute flash attention with pair bias and key mask on [B, S, H, D] f32.

        Fully masked rows give a uniform average rather than NaN.
        """
        B, S, H, D = q.shape
        assert k.shape == (B, S, H, D) and v.shape == ((B, H, D, S) if vt else (B, S, H, D)), (
            q.shape,
            k.shape,
            v.shape,
            vt,
        )
        assert S % bq == 0 and S % bk == 0, (S, bq, bk)
        if bias.ndim == 4:
            assert bias.shape[0] == 1, bias.shape
            bias = bias[0]
        assert bias.shape == (H, S, S), bias.shape
        mask = (
            jnp.broadcast_to(jnp.reshape(mask, (mask.shape[0], -1))[:, -S:], (B, S))
            if mask.ndim > 2
            else jnp.broadcast_to(mask, (B, S))
        )
        qk_scale = LOG2E / math.sqrt(D)
        v_spec = (
            pl.BlockSpec((None, None, D, S), lambda i, h, b: (b, h, 0, 0))
            if vt
            else pl.BlockSpec((None, S, None, D), lambda i, h, b: (b, 0, h, 0))
        )
        return pl.pallas_call(
            functools.partial(_faf_kernel, bk=bk, nk=S // bk, qk_scale=qk_scale, prec=precision, vt=vt),
            grid=(S // bq, H, B),
            in_specs=[
                pl.BlockSpec((None, bq, None, D), lambda i, h, b: (b, i, h, 0)),
                pl.BlockSpec((None, S, None, D), lambda i, h, b: (b, 0, h, 0)),
                v_spec,
                pl.BlockSpec((None, bq, S), lambda i, h, b: (h, i, 0)),
                pl.BlockSpec((None, S), lambda i, h, b: (b, 0)),
            ],
            out_specs=pl.BlockSpec((None, bq, None, D), lambda i, h, b: (b, i, h, 0)),
            out_shape=jax.ShapeDtypeStruct((B, S, H, D), F32),
            compiler_params=_CP(num_warps=num_warps, num_stages=num_stages),
            name="triattn_fwd_f32",
        )(q, k, v, bias, mask.astype(jnp.bool_))

    def _pa2f_kernel(o_ref, x_ref, s_ref, off_ref, wg_ref, wo_ref, bg_ref, bo_ref, out_ref, *, prec, hc):
        xn = _ln(x_ref[...].astype(F32), s_ref[...], off_ref[...])
        HD = o_ref.shape[-1]
        acc = jnp.zeros(out_ref.shape, F32) + bo_ref[...][None, :]
        for c0 in range(0, HD, hc):
            g = jax.nn.sigmoid(_dot_t(xn, wg_ref[c0 : c0 + hc, :], prec) + bg_ref[c0 : c0 + hc][None, :])
            wa = o_ref[:, c0 : c0 + hc].astype(F32) * g
            acc = acc + _dot_t(wa, wo_ref[:, c0 : c0 + hc], prec)
        out_ref[...] = acc.astype(out_ref.dtype)

    def attn_epilogue_f32(
        o, act, ln_scale, ln_offset, wg_kt, wo_kt, bg, bo,
        *,
        transpose,
        t=32,
        num_warps=4,
        num_stages=2,
        precision=None,
        hc=32,
    ):
        """Apply the sigmoid gate and output projection, returning the result in act's layout."""
        N, _, C = act.shape
        HD = o.shape[-1]
        hc = min(int(hc), HD)
        assert N % t == 0 and HD % hc == 0, (N, t, HD, hc)
        o_spec = pl.BlockSpec((None, t, HD), lambda i, jb: (i, jb, 0))
        if not transpose:
            x_spec = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
            out_spec = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
        else:
            x_spec = pl.BlockSpec((t, None, C), lambda i, jb: (jb, i, 0))
            out_spec = pl.BlockSpec((t, None, C), lambda i, jb: (jb, i, 0))
        vec = pl.BlockSpec((C,), lambda i, jb: (0,))
        return pl.pallas_call(
            functools.partial(_pa2f_kernel, prec=precision, hc=hc),
            grid=(N, N // t),
            in_specs=[
                o_spec, x_spec, vec, vec, pl.BlockSpec((HD, C), lambda i, jb: (0, 0)),
                pl.BlockSpec((C, HD), lambda i, jb: (0, 0)), pl.BlockSpec((HD,), lambda i, jb: (0,)), vec,
            ],
            out_specs=out_spec,
            out_shape=jax.ShapeDtypeStruct((N, N, C), F32),
            compiler_params=_CP(num_warps=num_warps, num_stages=num_stages),
            name="triattn_epilogue_f32",
        )(o, act, ln_scale, ln_offset, wg_kt, wo_kt, bg, bo)

    def grid_self_attention_fused_f32(
        act, pair_mask, kp, *, transpose, ending_bias_transposed=True, cfg=None, precision=None
    ):
        """Run the f32 triangle attention block on act [N, N, C]."""
        N, _, C = act.shape
        H, D = int(kp["H"]), int(kp["D"])
        HD = H * D
        c = {**DEFAULT_CFG, **(cfg or {})}
        prec = _prec(precision)
        vt = int(bool(c.get("vt", 0)))
        f = lambda a: jnp.asarray(a).astype(F32)  # noqa: E731
        wq_kt, wk_kt, wv_kt, wb_kt, wg_kt = (f(kp[n]).T for n in ("wq_t", "wk_t", "wv2", "wb16", "wg_t"))
        wo_kt = f(kp["wo"]).T
        bg = f(kp["bg"]).reshape(HD) if kp.get("bg") is not None else jnp.zeros((HD,), F32)
        bo = f(kp["bo"]).reshape(C) if kp.get("bo") is not None else jnp.zeros((C,), F32)
        x = f(act)
        q, k, v, braw = attn_prologue_f32(
            x,
            f(kp["ln_scale"]),
            f(kp["ln_offset"]),
            wq_kt,
            wk_kt,
            wv_kt,
            wb_kt,
            transpose=transpose,
            t=c["t1"],
            num_warps=c["w1"],
            precision=prec,
            vt=vt,
            hc=c.get("hc1", HD),
        )
        bias = jnp.transpose(braw[:, :, :H], (2, 0, 1))
        if transpose and ending_bias_transposed:
            bias = jnp.swapaxes(bias, -1, -2)
        mask2 = jnp.swapaxes(pair_mask, -1, -2) > 0  # Key k of batch row b is valid if pair_mask[k, b] > 0.
        vv = v.reshape(N, H, D, N) if vt else v.reshape(N, N, H, D)
        o = flash_attention_bshd_f32(
            q.reshape(N, N, H, D),
            k.reshape(N, N, H, D),
            vv,
            bias[None],
            mask2,
            bq=c["bq"],
            bk=c["bk"],
            num_warps=c["wa"],
            num_stages=c["sa"],
            precision=prec,
            vt=vt,
        ).reshape(N, N, HD)
        return attn_epilogue_f32(
            o, x, f(kp["ln_scale"]), f(kp["ln_offset"]), wg_kt, wo_kt, bg, bo,
            transpose=transpose,
            t=c["t2"],
            num_warps=c["w2"],
            precision=prec,
            hc=c.get("hc2", HD),
        )

    def _k1f_kernel(
        x_ref, m_ref, s_ref, o_ref, wpa_ref, wga_ref, wpb_ref, wgb_ref, bpa_ref, bga_ref,
        bpb_ref, bgb_ref, a_ref, b_ref,
        *,
        prec,
        hc,
    ):
        xn = K._ln(x_ref[...].astype(F32), s_ref[...], o_ref[...])
        m = m_ref[...].astype(F32)[:, None]
        C = a_ref.shape[0]
        for c0 in range(0, C, hc):
            a = (
                (_dot_t(xn, wpa_ref[c0 : c0 + hc, :], prec) + bpa_ref[c0 : c0 + hc][None, :])
                * jax.nn.sigmoid(_dot_t(xn, wga_ref[c0 : c0 + hc, :], prec) + bga_ref[c0 : c0 + hc][None, :])
                * m
            )
            a_ref[c0 : c0 + hc, :] = a.T.astype(a_ref.dtype)
            b = (
                (_dot_t(xn, wpb_ref[c0 : c0 + hc, :], prec) + bpb_ref[c0 : c0 + hc][None, :])
                * jax.nn.sigmoid(_dot_t(xn, wgb_ref[c0 : c0 + hc, :], prec) + bgb_ref[c0 : c0 + hc][None, :])
                * m
            )
            b_ref[c0 : c0 + hc, :] = b.T.astype(b_ref.dtype)

    def trimul_prologue_f32(
        act, mask, ln_scale, ln_offset, wpa_kt, wga_kt, wpb_kt, wgb_kt, bpa, bga, bpb, bgb,
        *,
        transpose_out,
        t=64,
        num_warps=4,
        num_stages=2,
        precision=None,
        hc=32,
    ):
        """Compute the gated, masked left and right projections as [C, N, N] planes.

        `transpose_out` stores both planes transposed, for the incoming equation.
        """
        N, N2, C = act.shape
        hc = min(int(hc), C)
        assert N == N2 and N % t == 0 and C % hc == 0, (act.shape, t, hc)
        if not transpose_out:
            x_spec = pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0))
            m_spec = pl.BlockSpec((None, t), lambda i, jb: (i, jb))
            o_spec = pl.BlockSpec((C, None, t), lambda i, jb: (0, i, jb))
        else:
            x_spec = pl.BlockSpec((t, None, C), lambda j, kb: (kb, j, 0))
            m_spec = pl.BlockSpec((t, None), lambda j, kb: (kb, j))
            o_spec = pl.BlockSpec((C, None, t), lambda j, kb: (0, j, kb))
        vec = pl.BlockSpec((C,), lambda i, jb: (0,))
        mat = pl.BlockSpec((C, C), lambda i, jb: (0, 0))
        return pl.pallas_call(
            functools.partial(_k1f_kernel, prec=precision, hc=hc),
            grid=(N, N // t),
            in_specs=[x_spec, m_spec, vec, vec, mat, mat, mat, mat, vec, vec, vec, vec],
            out_specs=[o_spec, o_spec],
            out_shape=[jax.ShapeDtypeStruct((C, N, N), F32), jax.ShapeDtypeStruct((C, N, N), F32)],
            compiler_params=_CP(num_warps=num_warps, num_stages=num_stages),
            name="trimul_prologue_f32",
        )(act, mask, ln_scale, ln_offset, wpa_kt, wga_kt, wpb_kt, wgb_kt, bpa, bga, bpb, bgb)

    def _k2f_kernel(t_ref, x_ref, si_ref, oi_ref, sc_ref, oc_ref, wo_ref, wg_ref, bo_ref, bg_ref, out_ref, *, prec, hc):
        y = K._ln(t_ref[...].astype(F32).T, sc_ref[...], oc_ref[...])
        xn = K._ln(x_ref[...].astype(F32), si_ref[...], oi_ref[...])
        C = out_ref.shape[-1]
        for c0 in range(0, C, hc):
            z = _dot_t(y, wo_ref[c0 : c0 + hc, :], prec) + bo_ref[c0 : c0 + hc][None, :]
            g = jax.nn.sigmoid(_dot_t(xn, wg_ref[c0 : c0 + hc, :], prec) + bg_ref[c0 : c0 + hc][None, :])
            out_ref[:, c0 : c0 + hc] = (z * g).astype(out_ref.dtype)

    def trimul_epilogue_f32(
        tri, act, ln_in_scale, ln_in_offset, ln_c_scale, ln_c_offset, wo_kt, wg_kt, b_out, b_gl,
        *,
        t=64,
        num_warps=4,
        num_stages=2,
        precision=None,
        hc=32,
    ):
        """Apply the center LayerNorm, output projection and gate, returning [N, N, C] f32."""
        N, _, C = act.shape
        hc = min(int(hc), C)
        assert tri.shape == (C, N, N) and N % t == 0 and C % hc == 0, (tri.shape, act.shape, t, hc)
        vec = pl.BlockSpec((C,), lambda i, jb: (0,))
        mat = pl.BlockSpec((C, C), lambda i, jb: (0, 0))
        return pl.pallas_call(
            functools.partial(_k2f_kernel, prec=precision, hc=hc),
            grid=(N, N // t),
            in_specs=[
                pl.BlockSpec((C, None, t), lambda i, jb: (0, i, jb)),
                pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0)), vec, vec, vec, vec, mat, mat, vec, vec,
            ],
            out_specs=pl.BlockSpec((None, t, C), lambda i, jb: (i, jb, 0)),
            out_shape=jax.ShapeDtypeStruct((N, N, C), F32),
            compiler_params=_CP(num_warps=num_warps, num_stages=num_stages),
            name="trimul_epilogue_f32",
        )(tri, act, ln_in_scale, ln_in_offset, ln_c_scale, ln_c_offset, wo_kt, wg_kt, b_out, b_gl)

    # Precision of the triangle contraction, which runs in XLA.
    EIN_PREC = {"tf32": None, "tf32x3": jax.lax.Precision.HIGHEST, "ieee": jax.lax.Precision.HIGHEST}

    def triangle_multiplication_fused_f32(act, mask, p, *, equation, cfg=None, precision=None):
        """Run the f32 triangle multiplication block on act [N, N, C]."""
        assert equation in TRIMUL_EQUATIONS, equation
        c = {**TRIMUL_DEFAULT_CFG, **(cfg or {})}
        if c.get("ein", "xla") != "xla":
            raise ValueError(f"fpf_pallas_f32: ein={c.get('ein')!r} is not supported, expected 'xla'")
        prec = _prec(precision)
        incoming = equation == "kjc,kic->ijc"
        N, _, C = act.shape
        f = lambda a: jnp.asarray(a).astype(F32)  # noqa: E731
        wpa, wga, wpb, wgb = (f(w).T for w in K.split_glu_weights(p["w_proj"], p["w_gate"]))
        if p.get("b_proj") is not None:
            bpa, bga, bpb, bgb = (
                f(b) for b in (p["b_proj"][0::2], p["b_gate"][0::2], p["b_proj"][1::2], p["b_gate"][1::2])
            )
            b_out, b_gl = f(p["b_out"]), f(p["b_gl"])
        else:
            bpa = bga = bpb = bgb = b_out = b_gl = jnp.zeros((C,), F32)
        x = f(act)
        lns, lno = f(p["ln_in_scale"]), f(p["ln_in_offset"])
        A_, B_ = trimul_prologue_f32(
            x, f(mask), lns, lno, wpa, wga, wpb, wgb, bpa, bga, bpb, bgb,
            transpose_out=incoming,
            t=c["t1"],
            num_warps=c["w1"],
            precision=prec,
            hc=c.get("hc1", C),
        )
        P, Q = (B_, A_) if incoming else (A_, B_)
        tri = jnp.einsum("cik,cjk->cij", P, Q, precision=EIN_PREC[precision], preferred_element_type=F32)
        return trimul_epilogue_f32(
            tri, x, lns, lno, f(p["ln_c_scale"]), f(p["ln_c_offset"]), f(p["w_out"]).T, f(p["w_gl"]).T, b_out, b_gl,
            t=c["t2"],
            num_warps=c["w2"],
            precision=prec,
            hc=c.get("hc2", C),
        )

    ns = SimpleNamespace(
        attn_prologue_f32=attn_prologue_f32,
        flash_attention_bshd_f32=flash_attention_bshd_f32,
        attn_epilogue_f32=attn_epilogue_f32,
        grid_self_attention_fused_f32=grid_self_attention_fused_f32,
        trimul_prologue_f32=trimul_prologue_f32,
        trimul_epilogue_f32=trimul_epilogue_f32,
        triangle_multiplication_fused_f32=triangle_multiplication_fused_f32,
        precision_arg=_prec,
    )
    _NS["ns"] = ns
    return ns


def grid_self_attention_fused_f32(
    act, pair_mask, kp, *, transpose, ending_bias_transposed=True, cfg=None, precision=None
):
    return _ns().grid_self_attention_fused_f32(
        act,
        pair_mask,
        kp,
        transpose=transpose,
        ending_bias_transposed=ending_bias_transposed,
        cfg=cfg,
        precision=precision,
    )


def flash_attention_bshd_f32(q, k, v, bias, mask, *, bq=64, bk=32, num_warps=4, num_stages=2, precision=None, vt=0):
    n = _ns()
    return n.flash_attention_bshd_f32(
        q,
        k,
        v,
        bias,
        mask,
        bq=bq,
        bk=bk,
        num_warps=num_warps,
        num_stages=num_stages,
        precision=n.precision_arg(precision),
        vt=vt,
    )


def triangle_multiplication_fused_f32(act, mask, p, *, equation, cfg=None, precision=None):
    return _ns().triangle_multiplication_fused_f32(act, mask, p, equation=equation, cfg=cfg, precision=precision)
