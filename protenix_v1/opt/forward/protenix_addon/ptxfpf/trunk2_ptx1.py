"""Fused Protenix 1.1.0 trunk kernels for the `pfattn`, `opm_fused` and `pwa_fused` optimizations.

`pfattn` patches transformer.py AttentionPairBias.standard_multihead_attention in the trunk and
confidence-head pairformers. `opm_fused` patches triangular/layers.py OuterProductMean.forward, and
`pwa_fused` patches pairformer.py MSAPairWeightedAveraging.forward, in the MSA module. Outputs
differ slightly from upstream's. Unsupported calls fall back to the original method and are counted
by reason. Needs compute capability 8.0 or newer.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict

from ptx1_failed import raise_if_from_a_signal, unless_failed

__version__ = "1.1.0"
APB_PROVIDER = "opt_core.kernels.apb"  # Dispatcher for the attention-with-pair-bias kernels.
APB_PACKAGE = "opt_core.kernels.apb.fpf_apb"
MSA_PACKAGE = "protenix_fpf_msa"
PACKAGES = (APB_PROVIDER, MSA_PACKAGE)
TIER_WORDS = ("fast", "big", "exact")
LEVERS = ("pfattn", "opm_fused", "pwa_fused")
KIND = {"pfattn": "pf", "opm_fused": "opm", "pwa_fused": "pwa"}

PF_HEADS, PF_HEAD_DIMS = 16, (16, 24, 32, 48, 64)
MIN_CC = (8, 0)  # Ampere or newer, for bf16 MMA.
SERVED_DTYPES = ("bfloat16", "float32")

# Triton launch parameters per compute capability for this model's geometry. Supported GPUs without
# an entry use the REFERENCE_CC one. These parameters keep shared-memory use within sm_80's 163 KB.
CELLS = {
    "opm": {"9.0": {"ln_rows": 64, "td": 64, "cg": 1, "num_warps": 4, "num_stages": 3}},
    "pwa": {"9.0": {"mb": 8, "nb": 8, "ln_warps": 4, "out_mb": 8, "out_nb": 8, "out_warps": 4}},
}
REFERENCE_CC = "9.0"

SERVED_PREFIX, ASIDE_PREFIX, ERROR_PREFIX = "t2:", "stock:", "error:"
COUNTS = {"pf": defaultdict(int), "opm": defaultdict(int), "pwa": defaultdict(int)}
STATE = {
    k: {
        "requested": False,
        "installed_on": 0,
        "found": 0,
        "cell": None,
        "cell_key": None,
        "named": None,
        "calls": 0,
        "chunks": 0,
        "tier": None,
        "rows": {},
    }
    for k in ("pf", "opm", "pwa")
}
_INSTALLED = {"pf": [], "opm": [], "pwa": []}  # Patched (module, attr, had, prev) entries for uninstall().
_PRINTED = defaultdict(int)


def card_cell(kind: str, cc):
    """Return the launch parameters, table key and a note for `kind` on capability `cc`.

    The parameters are None on an unsupported GPU, and the note says why.
    """
    if cc is None:
        return None, None, "no CUDA device"
    cc = (int(cc[0]), int(cc[1]))
    if cc < MIN_CC:
        return None, None, "arch=sm_%d%d below sm_%d%d (the kernels require bf16 tensor-core MMA)" % (cc + MIN_CC)
    key = "%d.%d" % cc
    if kind == "pf":
        return {}, key, None
    table = CELLS[kind]
    named = None
    if key not in table:
        named = "cell=%s on sm_%d%d (no tuned configuration for this GPU, using the cc %s configuration)" % (
            (REFERENCE_CC,) + cc + (REFERENCE_CC,)
        )
        key = REFERENCE_CC
    return dict(table[key]), key, named


def _pow2(n) -> bool:
    n = int(n)
    return n >= 16 and n & (n - 1) == 0


def pf_geometry_word(heads: int, head_dim: int, gating: bool, q_bias: bool, c_z: int):
    """Return None if this attention geometry is supported, else a `geometry=` reason."""
    if heads == PF_HEADS and head_dim in PF_HEAD_DIMS and gating and q_bias and _pow2(c_z):
        return None
    return "geometry=%dx%d:c_z%d%s%s" % (
        heads,
        head_dim,
        c_z,
        "" if gating else ":nogate",
        "" if q_bias else ":noqbias",
    )


def opm_geometry_word(c_m: int, c_hidden: int, c_z: int, out_in: int):
    if _pow2(c_m) and _pow2(c_hidden) and _pow2(c_z) and out_in == c_hidden * c_hidden:
        return None
    return "geometry=c_m%d:c%d:c_z%d" % (c_m, c_hidden, c_z)


def pwa_geometry_word(c_m: int, heads: int, c: int, c_z: int):
    if _pow2(c_m) and _pow2(heads * c) and _pow2(c_z) and heads > 0:
        return None
    return "geometry=c_m%d:%dx%d:c_z%d" % (c_m, heads, c, c_z)


def _common_route(dtype: str, is_cuda: bool, autocast: bool, training: bool, autocast_dtype: str = "bfloat16"):
    if not is_cuda:
        return "stock:device"
    if training:
        return "stock:training"
    if dtype not in SERVED_DTYPES:
        return "stock:dtype=%s" % dtype
    if not autocast:
        return "stock:no_autocast"
    if autocast_dtype != "bfloat16":  # The kernels compute in bf16.
        return "stock:autocast_dtype=%s" % autocast_dtype
    return None


def pf_route(
    q_shape,
    kv_is_q: bool,
    z_shape,
    efficient_fusion: bool,
    *,
    dtype: str = "bfloat16",
    z_dtype: str = "bfloat16",
    is_cuda: bool = True,
    autocast: bool = True,
    training: bool = False,
    autocast_dtype: str = "bfloat16",
):
    """Return None if the fused attention supports this call, else a fallback reason."""
    w = _common_route(dtype, is_cuda, autocast, training, autocast_dtype)
    if w:
        return w
    if z_dtype not in SERVED_DTYPES:
        return "stock:z_dtype=%s" % z_dtype
    if efficient_fusion:
        return "stock:efficient_fusion"
    if not kv_is_q:
        return "stock:cross"
    q_shape = tuple(int(x) for x in q_shape)
    z_shape = tuple(int(x) for x in z_shape)
    if len(q_shape) < 2 or len(z_shape) < 3:
        return "stock:q_shape" if len(q_shape) < 2 else "stock:z_shape"
    N = q_shape[-2]
    if z_shape[-3] != z_shape[-2]:
        return "stock:z_shape"
    if any(x != 1 for x in z_shape[:-3]):
        return "stock:z_batch"
    if z_shape[-2] != N:
        return "stock:z_len"
    if N < 1:
        return "stock:q_shape"
    return None


def opm_route(
    m_shape,
    mask_given: bool,
    *,
    dtype: str = "bfloat16",
    is_cuda: bool = True,
    autocast: bool = True,
    training: bool = False,
    fp16: bool = False,
    autocast_dtype: str = "bfloat16",
):
    w = _common_route(dtype, is_cuda, autocast, training, autocast_dtype)
    if w:
        return w
    if fp16:
        return "stock:fp16"
    if mask_given:
        return "stock:mask"
    if len(tuple(m_shape)) != 3:
        return "stock:m_dim=%d" % len(tuple(m_shape))
    return None


def pwa_route(
    m_shape,
    z_shape,
    *,
    dtype: str = "bfloat16",
    z_dtype: str = "bfloat16",
    is_cuda: bool = True,
    autocast: bool = True,
    training: bool = False,
    autocast_dtype: str = "bfloat16",
):
    w = _common_route(dtype, is_cuda, autocast, training, autocast_dtype)
    if w:
        return w
    if z_dtype not in SERVED_DTYPES:
        return "stock:z_dtype=%s" % z_dtype
    m_shape = tuple(int(x) for x in m_shape)
    z_shape = tuple(int(x) for x in z_shape)
    if len(m_shape) != 3:
        return "stock:m_dim=%d" % len(m_shape)
    if len(z_shape) != 3 or z_shape[0] != z_shape[1]:
        return "stock:z_shape"
    if z_shape[0] != m_shape[1]:
        return "stock:z_len"
    return None


def served_word(kind: str, cell_key: str) -> str:
    return "%s%s@%s" % (SERVED_PREFIX, kind, cell_key)


def tier_word(environ=None) -> str:
    """Return the mode from PROTENIX_V1_OPT, defaulting to `fast`."""
    import os

    m = str((environ if environ is not None else os.environ).get("PROTENIX_V1_OPT", "") or "").strip()
    return m if m in TIER_WORDS else "fast"


def _cc():
    import torch

    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


def _dt(t) -> str:
    return str(t.dtype).rsplit(".", 1)[-1]


def _autocast_on() -> bool:
    import torch

    return bool(torch.is_autocast_enabled())


def _autocast_dtype() -> str:
    """Return the CUDA autocast dtype name, or 'bfloat16' when autocast is off."""
    import torch

    try:
        return str(torch.get_autocast_dtype("cuda")).rsplit(".", 1)[-1] if torch.is_autocast_enabled() else "bfloat16"
    except Exception:  # pragma: no cover  # Older torch versions lack get_autocast_dtype.
        return "bfloat16"


def _is_oom(e) -> bool:
    try:
        from opt_core.oom import is_oom

        return bool(is_oom(e))
    except Exception:  # pragma: no cover
        import torch

        return isinstance(e, torch.cuda.OutOfMemoryError)


def _error(kind: str, e: Exception, what: str) -> None:
    COUNTS[kind][ERROR_PREFIX + type(e).__name__] += 1
    _PRINTED[kind] += 1
    if _PRINTED[kind] <= 2:
        print(
            "[trunk2_ptx1] %s: kernel error, falling back to the original Protenix code for this call: %s: %r"
            % (what, type(e).__name__, e),
            file=sys.stderr,
            flush=True,
        )


def _pf_modules(model):
    """Find the has_s=False AttentionPairBias modules outside the DiffusionModule."""
    from protenix.model.modules import transformer as T, diffusion as Dm, primitives as P

    dm_ids = set()
    for m in model.modules():
        if isinstance(m, Dm.DiffusionModule):
            dm_ids |= {id(x) for x in m.modules()}
    out, has_s = [], 0
    for name, m in model.named_modules():
        if isinstance(m, T.AttentionPairBias) and id(m) not in dm_ids:
            if (
                getattr(m, "has_s", True)
                or getattr(m, "cross_attention_mode", False)
                or not isinstance(getattr(m, "attention", None), P.Attention)
            ):
                has_s += 1
                continue
            out.append((name, m))
    if not out:
        return (
            [],
            "no has_s=False AttentionPairBias modules found outside the DiffusionModule (%d has_s / cross modules seen)"
            % has_s,
        )
    return out, None


def _msa_module(model):
    from protenix.model.modules import pairformer as PF

    mm = [x for x in model.modules() if isinstance(x, PF.MSAModule)]
    return (mm[0], None) if len(mm) == 1 else (None, "expected one MSAModule in the model, found %d" % len(mm))


def as_used(norm, x, kept: dict) -> tuple:
    """Return the LayerNorm weight and bias rounded to x's dtype, as upstream uses them."""
    if (key := (norm, x.dtype, x.device)) not in kept:
        offset = getattr(norm, "bias", None)
        kept[key] = tuple(
            w.detach().to(x.dtype).float() for w in (norm.weight, 0 * norm.weight if offset is None else offset)
        )
    return kept[key]


def _make_pf_smha(apb, cell, key, orig):
    """Return a fused standard_multihead_attention for one AttentionPairBias module.

    Falls back to `orig` on unsupported calls, dispatcher rejections and non-OOM kernel errors.
    """
    APB = __import__(APB_PROVIDER, fromlist=["_"])
    att = apb.attention
    H, D = int(att.num_heads), int(att.c_hidden)
    cnt, st = COUNTS["pf"], STATE["pf"]
    ln, wz = apb.layernorm_z, apb.linear_nobias_z
    scale = 1.0 / math.sqrt(D)
    tier = tier_word()
    core_cell = APB.cell_word("pf", heads=H, head_dim=D)
    mod_cell = (
        APB.cell_word("module_pf")
        if (int(getattr(apb, "c_a", 0) or 0), int(getattr(apb, "c_z", 0) or 0)) == (384, 128)
        else None
    )
    pcache, ccache, memo = {}, {}, {}

    def smha(q, kv, z, inplace_safe=False, enable_efficient_fusion=False):
        why = pf_route(
            tuple(q.shape),
            kv is q,
            tuple(z.shape),
            bool(enable_efficient_fusion),
            dtype=_dt(q),
            z_dtype=_dt(z),
            is_cuda=bool(q.is_cuda),
            autocast=_autocast_on(),
            training=bool(apb.training),
            autocast_dtype=_autocast_dtype(),
        )
        if why is not None:
            cnt[why] += 1
            return orig(q, kv, z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
        N = int(q.shape[-2])
        lead = q.shape[:-2]
        try:
            if mod_cell is not None:  # Fall back unless APB.select picks `composed`, the implementation below.
                mk = ("module", N, _dt(z))
                selm = memo.get(mk)
                if selm is None:
                    selm = APB.select(_cc(), z.dtype, mod_cell, N, word=tier)
                    memo[mk] = selm
                if selm.row != "composed":
                    cnt["stock:module_row=%s" % selm.row] += 1
                    return orig(q, kv, z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
            zz = z.reshape(-1, *z.shape[-3:])[0]
            a2 = q.reshape(-1, N, q.shape[-1])
            S = a2.shape[0]
            qh = att.linear_q(a2).view(S, N, H, D)
            kh = att.linear_k(a2).view(S, N, H, D)
            vh = att.linear_v(a2).view(S, N, H, D)
            gh = att.linear_g(a2).view(S, N, H, D) if att.gating else None
            # [H, N, N] bias planes from Linear(LayerNorm(z)).
            bias, selp = unless_failed(
                "pfattn",
                APB.pair_bias_planes,
                zz,
                *as_used(ln, zz, memo),
                wz.weight,
                word=tier,
                eps=float(getattr(ln, "eps", 1e-5)),
                out_layout="hij",
                cache=pcache,
            )
            o, selc = unless_failed(
                "pfattn",
                APB.pair_bias_attention,
                qh,
                kh,
                vh,
                bias if bias.dim() == 4 else bias[None],
                gate=gh,
                word=tier,
                layout="snhd",
                cell=core_cell,
                scale=scale,
                out_dtype=qh.dtype,
                cache=ccache,
            )  # [S, N, H, D]
            out = att.linear_o(o.reshape(*lead, N, H * D))
        except APB.Refusal as r:
            w = "stock:refused:%s" % str(getattr(r, "kind", r)).split(" ")[0][:60]
            cnt[w] += 1
            if _PRINTED[("pf", w)] < 1:
                _PRINTED[("pf", w)] += 1
                print(
                    "[trunk2_ptx1] pfattn: kernel does not support this call (%s). Falling back to the "
                    "original module for such calls." % (r,),
                    flush=True,
                )
            return orig(q, kv, z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
        except Exception as e:
            if _is_oom(e):
                raise
            raise_if_from_a_signal(e)
            _error("pf", e, "pfattn")
            return orig(q, kv, z, inplace_safe=inplace_safe, enable_efficient_fusion=enable_efficient_fusion)
        st["calls"] += 1
        rows = "%s+%s" % (
            selp.row + ((":" + selp.variant) if getattr(selp, "variant", None) else ""),
            selc.row + ((":" + selc.variant) if getattr(selc, "variant", None) else ""),
        )
        st["rows"][rows] = st["rows"].get(rows, 0) + 1
        cnt[served_word("pf", key)] += 1
        return out

    smha.__wrapped__ = orig
    smha._trunk2_ptx1 = "pf"
    return smha


def _make_opm_forward(opm, cell, key, orig):
    """Return a fused OuterProductMean.forward.

    This is upstream's triangular/layers.py:724-765 restated around the kernels.
    """
    import torch
    from opt_core.ops.msa_fused.msa_triton import ln_linear, opm_out

    cnt, st, word = COUNTS["opm"], STATE["opm"], served_word("opm", key)
    ln = opm.layer_norm
    eps_ln = float(getattr(ln, "eps", 1e-5))
    cache = {}

    def _fp16() -> bool:
        try:
            from protenix.model.utils import is_fp16_enabled

            return bool(is_fp16_enabled())
        except Exception:
            return False

    def forward(m, mask=None, chunk_size=None, inplace_safe=False):
        why = opm_route(
            tuple(m.shape),
            mask is not None,
            dtype=_dt(m),
            is_cuda=bool(m.is_cuda),
            autocast=_autocast_on(),
            training=bool(opm.training),
            fp16=_fp16(),
            autocast_dtype=_autocast_dtype(),
        )
        if why is not None:
            cnt[why] += 1
            return orig(m, mask=mask, chunk_size=chunk_size, inplace_safe=inplace_safe)
        try:
            S, N, C = m.shape
            a, b = unless_failed(
                "opm_fused",
                ln_linear,
                m if m.is_contiguous() else m.contiguous(),
                *as_used(ln, m, cache),
                (opm.linear_1.weight, opm.linear_2.weight),
                eps_ln,
                R=int(cell["ln_rows"]),
            )  # Both are [S, N, c_hidden] in bf16.
            # Compute upstream's normalization factor from an all-ones mask.
            mask1 = m.new_ones(m.shape[:-1]).unsqueeze(-1)
            norm = torch.einsum("...abc,...adc->...bdc", mask1, mask1) + opm.eps
            at = a.transpose(-2, -3)
            bt = b.transpose(-2, -3)
            wt = cache.get("wout_t")
            if wt is None or wt.device != m.device:
                wt = opm.linear_out.weight.detach().t().contiguous().to(torch.bfloat16)
                cache["wout_t"] = wt
            ob = opm.linear_out.bias
            bias_b = None if ob is None else ob.detach().to(torch.bfloat16)
            cz = wt.shape[1]
            out = torch.empty((N, N, cz), device=m.device, dtype=torch.bfloat16)
            step = N if chunk_size is None else max(1, int(chunk_size))
            for r0 in range(0, N, step):
                r1 = min(N, r0 + step)
                # Same einsum as upstream, giving [r1 - r0, N, c_hidden, c_hidden].
                outer = torch.einsum("...bac,...dae->...bdce", at[r0:r1], bt)
                unless_failed(
                    "opm_fused",
                    opm_out,
                    outer,
                    wt,
                    bias_b,
                    norm[r0:r1],
                    out[r0:r1],
                    TD=int(cell["td"]),
                    CG=int(cell["cg"]),
                    num_warps=int(cell["num_warps"]),
                    num_stages=int(cell["num_stages"]),
                )
                st["chunks"] += 1
                del outer
        except Exception as e:
            if _is_oom(e):
                raise
            raise_if_from_a_signal(e)
            _error("opm", e, "opm_fused")
            return orig(m, mask=mask, chunk_size=chunk_size, inplace_safe=inplace_safe)
        st["calls"] += 1
        cnt[word] += 1
        return out

    forward.__wrapped__ = orig
    forward._trunk2_ptx1 = "opm"
    return forward


def _make_pwa_forward(pwa, cell, key, orig):
    """Return a fused MSAPairWeightedAveraging.forward.

    This is upstream's pairformer.py:396-422 restated around the kernels.
    """
    import torch
    from opt_core.ops.msa_fused.msa_triton import pwa_ln_vg, pwa_out2

    APB = __import__(APB_PROVIDER, fromlist=["_"])
    tier = tier_word()
    cnt, st, word = COUNTS["pwa"], STATE["pwa"], served_word("pwa", key)
    H, CC = int(pwa.n_heads), int(pwa.c)
    ln, lz = pwa.layernorm_m, pwa.layernorm_z
    eps_m, eps_z = float(getattr(ln, "eps", 1e-5)), float(getattr(lz, "eps", 1e-5))
    cache, norms = {}, {}

    def forward(m, z):
        why = pwa_route(
            tuple(m.shape),
            tuple(z.shape),
            dtype=_dt(m),
            z_dtype=_dt(z),
            is_cuda=bool(m.is_cuda),
            autocast=_autocast_on(),
            training=bool(pwa.training),
            autocast_dtype=_autocast_dtype(),
        )
        if why is not None:
            cnt[why] += 1
            return orig(m, z)
        try:
            # v_hm is [H, N, M, c] and g is [M, N, H*c].
            v_hm, g = unless_failed(
                "pwa_fused",
                pwa_ln_vg,
                m if m.is_contiguous() else m.contiguous(),
                *as_used(ln, m, norms),
                pwa.linear_no_bias_mv.weight,
                pwa.linear_no_bias_mg.weight,
                eps_m,
                H=H,
                CC=CC,
                MB=int(cell["mb"]),
                NB=int(cell["nb"]),
                num_warps=int(cell["ln_warps"]),
            )
            M, N = int(m.shape[0]), int(m.shape[1])
            w = getattr(pwa, "_fpf_zcache_w", None)
            if w is None:
                zz = z if (z.stride(2) == 1 and z.stride(0) == N * z.stride(1)) else z.contiguous()
                try:  # Head-major [H, N, N] logits from Linear(LayerNorm(z)).
                    logits, selz = unless_failed(
                        "pwa_fused",
                        APB.pair_bias_planes,
                        zz,
                        *as_used(lz, zz, norms),
                        pwa.linear_no_bias_z.weight,
                        word=tier,
                        eps=eps_z,
                        out_layout="hij",
                        out_dtype=torch.float32,
                        cache=cache,
                    )
                    if logits.dim() == 4:
                        logits = logits[0]
                    st["rows"][selz.row] = st["rows"].get(selz.row, 0) + 1
                except APB.Refusal as r:
                    zr = "zpath_refused:%s" % str(getattr(r, "kind", r)).split(" ")[0][:60]
                    st["rows"][zr] = st["rows"].get(zr, 0) + 1
                    logits = pwa.linear_no_bias_z(lz(zz)).permute(2, 0, 1).float()
                # Cast to bf16, as autocast does for upstream's einsum.
                w8 = torch.softmax(logits, dim=-1).to(torch.bfloat16).contiguous()
            else:
                w8 = w.permute(2, 0, 1).to(torch.bfloat16).contiguous()
            # Pair-weighted average as one batched matmul over heads.
            wv = torch.matmul(w8, v_hm.view(H, N, M * CC)).view(H, N, M, CC)
            wt = cache.get("wout_t")
            if wt is None or wt.device != m.device:
                wt = pwa.linear_no_bias_out.weight.detach().t().contiguous().to(torch.bfloat16)
                cache["wout_t"] = wt
            # [M, N, c_m]
            out = unless_failed(
                "pwa_fused",
                pwa_out2,
                g,
                wv,
                wt,
                MB=int(cell["out_mb"]),
                NB=int(cell["out_nb"]),
                num_warps=int(cell["out_warps"]),
            )
        except Exception as e:
            if _is_oom(e):
                raise
            raise_if_from_a_signal(e)
            _error("pwa", e, "pwa_fused")
            return orig(m, z)
        st["calls"] += 1
        cnt[word] += 1
        return out

    forward.__wrapped__ = orig
    forward._trunk2_ptx1 = "pwa"
    return forward


def _install(kind: str, model) -> dict:
    st = STATE[kind]
    st["requested"] = True
    if st["installed_on"]:
        return facts(kind)
    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover
        st["named"] = "torch not importable: %r" % (e,)
        return facts(kind)
    cell, key, named = card_cell(kind, _cc())
    st["cell"], st["cell_key"], st["named"] = cell, key, named
    if cell is None:
        return facts(kind)
    try:
        import triton  # noqa: F401

        __import__(APB_PROVIDER, fromlist=["_"])
        st["tier"] = tier_word()
        if kind != "pf":
            import opt_core.ops.msa_fused.msa_triton  # noqa: F401
    except Exception as e:
        st["cell"] = None
        st["named"] = "kernel package not importable: %r" % (e,)
        return facts(kind)
    if kind == "pf":
        mods, why = _pf_modules(model)
    else:
        mm, why = _msa_module(model)
        mods = []
        if why is None:
            for i, blk in enumerate(mm.blocks):
                if kind == "opm":
                    sub = getattr(blk, "outer_product_mean_msa", None)
                    if sub is not None:
                        mods.append(("msa_module.blocks.%d.outer_product_mean_msa" % i, sub))
                else:
                    stk = getattr(blk, "msa_stack", None)
                    sub = getattr(stk, "msa_pair_weighted_averaging", None) if stk is not None else None
                    if sub is not None:
                        mods.append(("msa_module.blocks.%d.msa_stack.msa_pair_weighted_averaging" % i, sub))
            if not mods:
                why = "no %s modules under the MSAModule's blocks" % (
                    "OuterProductMean" if kind == "opm" else "MSAPairWeightedAveraging"
                )
    if why:
        st["cell"] = None
        st["named"] = why
        return facts(kind)
    st["found"] = len(mods)
    skipped = defaultdict(int)
    attr = "standard_multihead_attention" if kind == "pf" else "forward"
    for name, mod in mods:
        if kind == "pf":
            att = mod.attention
            gw = pf_geometry_word(
                int(att.num_heads),
                int(att.c_hidden),
                bool(att.gating),
                getattr(att.linear_q, "bias", None) is not None,
                int(mod.linear_nobias_z.in_features),
            )
        elif kind == "opm":
            gw = opm_geometry_word(
                int(mod.layer_norm.weight.numel()),
                int(mod.c_hidden),
                int(mod.linear_out.weight.shape[0]),
                int(mod.linear_out.weight.shape[1]),
            )
        else:
            gw = pwa_geometry_word(
                int(mod.layernorm_m.weight.numel()), int(mod.n_heads), int(mod.c), int(mod.linear_no_bias_z.in_features)
            )
        if gw is not None:
            skipped[gw] += 1
            continue
        had = attr in vars(mod)
        prev = vars(mod).get(attr)
        # Leave another optimization's instance-level override in place.
        if had and not getattr(prev, "_trunk2_ptx1", None):
            skipped["owned:%s" % getattr(prev, "__name__", type(prev).__name__)] += 1
            continue
        orig = getattr(mod, attr)
        maker = _make_pf_smha if kind == "pf" else (_make_opm_forward if kind == "opm" else _make_pwa_forward)
        setattr(mod, attr, maker(mod, cell, key, orig))
        _INSTALLED[kind].append((mod, attr, had, prev))
    st["installed_on"] = len(_INSTALLED[kind])
    if skipped:
        words = ", ".join("%s x%d" % kv for kv in sorted(skipped.items()))
        st["named"] = ((st["named"] + "; ") if st["named"] else "") + "not installed on " + words
        for w, n in skipped.items():
            COUNTS[kind]["named:" + w] += n
    return facts(kind)


def install_pfattn(model) -> dict:
    """Install the fused attention on has_s=False AttentionPairBias modules outside the DiffusionModule."""
    return _install("pf", model)


def install_opm(model) -> dict:
    """Install the fused OuterProductMean forward on the MSA module's blocks."""
    return _install("opm", model)


def install_pwa(model) -> dict:
    """Install the fused MSAPairWeightedAveraging forward on the MSA module's MSAStack blocks."""
    return _install("pwa", model)


def apply(model, pfattn: bool = False, opm_fused: bool = False, pwa_fused: bool = False) -> dict:
    """Install the requested optimizations, uninstall the rest, and return describe()."""
    for word, on in (("pfattn", pfattn), ("opm_fused", opm_fused), ("pwa_fused", pwa_fused)):
        kind = KIND[word]
        if on:
            _install(kind, model)
        else:
            uninstall(model, kind)
            STATE[kind]["requested"] = False
    return describe()


def uninstall(model=None, kind: str = None) -> None:
    """Restore the original methods for `kind` (pf, opm or pwa), or for all kinds if None."""
    for k in ("pf", "opm", "pwa") if kind is None else (kind,):
        for mod, attr, had, prev in _INSTALLED[k]:
            if had:
                setattr(mod, attr, prev)
            else:
                try:
                    delattr(mod, attr)
                except AttributeError:
                    pass
        _INSTALLED[k] = []
        STATE[k]["installed_on"] = 0


def facts(kind: str) -> dict:
    """Return the install state and counters for `kind`."""
    st = STATE[kind]
    return {
        "engaged": bool(st["installed_on"]),
        "installed_on": st["installed_on"],
        "found": st["found"],
        "cell_key": st["cell_key"],
        "cell": st["cell"],
        "named": st["named"],
        "calls": st["calls"],
        "chunks": st["chunks"],
        "counts": dict(COUNTS[kind]),
        "packages": package_versions(),
        "tier": st["tier"],
        "rows": dict(st["rows"]),
    }


def package_versions() -> dict:
    """Return versions of kernel packages already imported, without importing them."""
    return {
        p: (str(getattr(sys.modules[p], "__version__", "unknown")) if p in sys.modules else "not imported")
        for p in PACKAGES
    }


def describe() -> dict:
    return {"version": __version__, "pf": facts("pf"), "opm": facts("opm"), "pwa": facts("pwa")}


def lever_facts(word: str) -> dict:
    """Summarize one optimization's state and counters.

    Sets `aside` to "no_call" if installed but never called.
    """
    kind = KIND[word]
    f = facts(kind)
    counts = f["counts"]
    served = sum(n for w, n in counts.items() if w.startswith(SERVED_PREFIX))
    gated = {w: n for w, n in counts.items() if (w.startswith(ASIDE_PREFIX) or w.startswith("named:")) and n}
    fallback = {w: n for w, n in counts.items() if w.startswith(ERROR_PREFIX) and n}
    on = f["engaged"]
    out = {
        "state": "on" if on else "skipped",
        "reason": None if on else (f["named"] or "not_requested"),
        "served": served,
        "gated": gated,
        "fallback": fallback,
        "installed_on": f["installed_on"],
        "cell": ("%s@%s" % (kind, f["cell_key"])) if on else None,
        "named": f["named"],
        "calls": f["calls"],
    }
    if on and served == 0 and not fallback and not any(w.startswith(ASIDE_PREFIX) for w in gated):
        out["aside"] = "no_call"
    return out
