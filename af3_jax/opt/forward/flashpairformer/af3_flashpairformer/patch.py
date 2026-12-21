"""Swap AlphaFold 3's TriangleMultiplication and GridSelfAttention for fused Pallas kernels.

Call install() before the first trace.
"""

import collections
import logging
import os

import haiku as hk
import jax
import jax.numpy as jnp

try:
    from opt_core.kernels.fpf_pallas import trimul_pallas as K, triattn_pallas as A
    from opt_core.kernels import fpf_pallas_serve as S
    from opt_core.oom import is_oom
except ImportError as _e:
    raise ImportError(
        f"af3_flashpairformer: can't import opt_core's kernels ({_e}). Add common/opt_core to sys.path "
        "before importing this package"
    ) from _e

log = logging.getLogger("af3_flashpairformer")
MODES = ("off", "trimul", "triatt", "both")
TILE_TABLES, TILE_TABLES_SOURCE = S.TILE_TABLES, S.TILE_TABLES_SOURCE


def _compute_capability():
    try:
        d = jax.devices()[0]
        return str(getattr(d, "compute_capability", "") or "")
    except Exception as e:  # pragma: no cover
        if is_oom(e):
            raise
        return ""


def tables_for(cc=None):
    """Return (compute capability, tile table) for the given or current GPU."""
    cc = cc or _compute_capability()
    _, t, _own = S.tables_for(cc)
    return cc, t


try:
    CC, _T = tables_for()
    NO_TILES = None
except S.Refusal as _no_tiles:  # No tile table for this GPU: install() keeps the upstream classes.
    CC, _T, NO_TILES = _compute_capability(), S.TILE_TABLES[S.FALLBACK_CC], _no_tiles
TRIMUL_CFG = dict(_T["trimul"])
TRIMUL_CFG_BY_N = {int(k): dict(v) for k, v in _T.get("trimul_by_n", {}).items()}
ATTN_CFG_DEFAULT = dict(_T["attn_default"])
ATTN_CFG_BY_N = {int(k): dict(v) for k, v in _T["attn_by_n"].items()}

HI = False
STATE = dict(mode="off", modules=None, stock_tm=None, stock_ga=None, sites=collections.Counter())
KERNEL_KINDS = {"trimul": "trimul", "triatt": "triattn"}
HELD = {}  # Kernels that install() skipped because this GPU has no tile table.


def _served_common(act, mask, kind="trimul", num_head=None):
    """Return True if the fused kernel handles this call without padding."""
    return (
        S.served_reason(
            kind, act.shape, act.dtype, None if mask is None else mask.shape, num_head=num_head, cc=CC, pad=False
        )
        is None
    )


def make_classes(stock_tm, stock_ga):
    from alphafold3.model.components import haiku_modules as hm

    class FlashTriangleMultiplication(stock_tm):
        def __call__(self, act, mask):
            eq = getattr(self.config, "equation", None)
            # Optional alternative implementation. It may return None to fall back.
            row = getattr(self, "trimul_cd_row", None)
            if row is not None:
                out = row(act, mask, site="fused")
                if out is not None:
                    STATE["sites"][("trimul", "fused", tuple(act.shape), str(act.dtype))] += 1
                    return out
            if not (_served_common(act, mask) and eq in ("ikc,jkc->ijc", "kjc,kic->ijc")):
                STATE["sites"][("trimul", "fallback", tuple(act.shape), str(act.dtype))] += 1
                return super().__call__(act, mask)
            STATE["sites"][("trimul", "fused", tuple(act.shape), str(act.dtype))] += 1
            c = act.shape[-1]
            w_proj, _ = hm.haiku_linear_get_params(act, num_output=2 * c, name="projection")
            w_gate, _ = hm.haiku_linear_get_params(
                act, num_output=2 * c, initializer=self.global_config.final_init, name="gate"
            )
            with hk.name_scope("left_norm_input"):
                s_in = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
                o_in = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)
            with hk.name_scope("center_norm"):
                s_c = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
                o_c = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)
            w_out, _ = hm.haiku_linear_get_params(
                act, num_output=c, initializer=self.global_config.final_init, name="output_projection"
            )
            w_gl, _ = hm.haiku_linear_get_params(act, num_output=c, name="gating_linear")
            p = dict(
                ln_in_scale=s_in,
                ln_in_offset=o_in,
                w_proj=w_proj,
                w_gate=w_gate,
                ln_c_scale=s_c,
                ln_c_offset=o_c,
                w_out=w_out,
                w_gl=w_gl,
            )
            return K.triangle_multiplication_fused(
                act,
                mask,
                p,
                equation=eq,
                cfg=dict(TRIMUL_CFG, **TRIMUL_CFG_BY_N.get(int(act.shape[0]), {}), f32_tri=HI),
            ).astype(act.dtype)

    class FlashGridSelfAttention(stock_ga):
        def __call__(self, act, pair_mask):
            h = self.config.num_head
            c = act.shape[-1]
            d = S.head_dim(c, h)
            if not _served_common(act, pair_mask, "triattn", num_head=h):
                STATE["sites"][("triatt", "fallback", tuple(act.shape), str(act.dtype))] += 1
                return super().__call__(act, pair_mask)
            STATE["sites"][("triatt", "fused", tuple(act.shape), str(act.dtype))] += 1
            n = act.shape[0]
            hd = h * d
            dt = act.dtype
            with hk.name_scope("act_norm"):
                s = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
                o = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)

            def w(name, shape):
                with hk.name_scope(name):
                    return hk.get_parameter("weights", shape, dt, init=jnp.zeros)

            hp = {
                "act_norm": {"scale": s, "offset": o},
                "pair_bias_projection": {"weights": w("pair_bias_projection", (c, h))},
                "q_projection": {"weights": w("q_projection", (h, d, c))},
                "k_projection": {"weights": w("k_projection", (h, d, c))},
                "v_projection": {"weights": w("v_projection", (c, h, d))},
                "gating_query": {"weights": w("gating_query", (hd, c))},
                "output_projection": {"weights": w("output_projection", (hd, c))},
            }
            kp = A.attn_params_from_haiku(hp)
            cfg = {**ATTN_CFG_DEFAULT, **ATTN_CFG_BY_N.get(n, {}), "f32_o": HI}
            # Follows the sokrypton port: pair bias transposed for the ending node.
            of3 = bool(getattr(self.global_config, "of3_weights", False))
            # Optional replacement for the attention step. If unset, use the fused Pallas kernel.
            core = getattr(self, "triatt_xla_core", None)
            if core is None:
                return A.grid_self_attention_fused(
                    act, pair_mask, kp, transpose=self.transpose, ending_bias_transposed=of3, cfg=cfg
                ).astype(dt)
            return fused_with_core(
                act, pair_mask, kp, core, transpose=self.transpose, ending_bias_transposed=of3, cfg=cfg
            ).astype(dt)

    return FlashTriangleMultiplication, FlashGridSelfAttention


def fused_with_core(act, pair_mask, kp, core, *, transpose, ending_bias_transposed=True, cfg=None):
    """Run fused grid self-attention with `core(q, k, v, bias, mask)` as the attention step.

    `core` may return None to fall back to the Pallas flash-attention kernel.
    """
    N, _, C = act.shape
    H, D = kp["H"], kp["D"]
    c = {**A.DEFAULT_ATTN_CFG, **A.ATTN_CFG_BY_N.get(N, {}), **(cfg or {})}
    q, k, v, braw = A.attn_prologue(
        act,
        kp["ln_scale"],
        kp["ln_offset"],
        kp["wq_t"],
        kp["wk_t"],
        kp["wv2"],
        kp["wb16"],
        transpose=transpose,
        t=c["t1"],
        num_warps=c["w1"],
    )
    bias = jnp.transpose(braw[:, :, :H], (2, 0, 1))
    if transpose and ending_bias_transposed:
        bias = jnp.swapaxes(bias, -1, -2)
    mask2 = jnp.swapaxes(pair_mask, -1, -2) > 0
    q4, k4, v4 = q.reshape(N, N, H, D), k.reshape(N, N, H, D), v.reshape(N, N, H, D)
    o = core(q4, k4, v4, bias, mask2)
    if o is None:
        o = A.flash_attention_bshd(
            q4,
            k4,
            v4,
            bias[None],
            mask2,
            bq=c["bq"],
            bk=c["bk"],
            num_warps=c["wa"],
            num_stages=c["sa"],
            out_dtype=(A.F32 if c.get("f32_o") else None),
        )
    return A.attn_epilogue(
        o.reshape(N, N, H * D),
        act,
        kp["ln_scale"],
        kp["ln_offset"],
        kp["wg_t"],
        kp["wo"],
        transpose=transpose,
        t=c["t2"],
        num_warps=c["w2"],
    )


def install(mode="both", modules=None):
    mode = (mode or "both").lower()
    if mode not in MODES:
        raise ValueError(f"AF3_FLASHPAIRFORMER mode must be one of {MODES}, got {mode!r}")
    if modules is None:
        import alphafold3.model.network.modules as modules
    if STATE["modules"] is not None and STATE["modules"] is not modules:
        uninstall()
    if STATE["modules"] is None:
        STATE.update(modules=modules, stock_tm=modules.TriangleMultiplication, stock_ga=modules.GridSelfAttention)
    HELD.clear()
    wanted = {"trimul": mode in ("trimul", "both"), "triatt": mode in ("triatt", "both")}
    if NO_TILES is not None:
        cc = (CC or "unknown").replace(".", "")
        for k, want in wanted.items():
            if want:
                HELD[k] = f"fallback:no_tiles_cc{cc}({KERNEL_KINDS[k]})"
    ftm, fga = (
        make_classes(STATE["stock_tm"], STATE["stock_ga"])
        if any(want and k not in HELD for k, want in wanted.items())
        else (None, None)
    )
    modules.TriangleMultiplication = ftm if (wanted["trimul"] and "trimul" not in HELD) else STATE["stock_tm"]
    modules.GridSelfAttention = fga if (wanted["triatt"] and "triatt" not in HELD) else STATE["stock_ga"]
    STATE["mode"] = mode
    STATE["sites"].clear()
    try:
        backend = jax.default_backend()
    except Exception as e:  # pragma: no cover
        if is_oom(e):
            raise
        backend = "?"
    log.warning(
        "af3_flashpairformer: mode=%s (TriangleMultiplication=%s, GridSelfAttention=%s), jax %s backend %s",
        mode,
        modules.TriangleMultiplication.__name__,
        modules.GridSelfAttention.__name__,
        jax.__version__,
        backend,
    )
    if HELD:
        log.warning(
            "af3_flashpairformer: held=%s (these kernels don't support compute capability %s, so they are disabled)",
            ",".join(f"{k}:{w}" for k, w in sorted(HELD.items())),
            CC or "unknown",
        )
    return mode


def uninstall():
    m = STATE["modules"]
    if m is not None:
        m.TriangleMultiplication = STATE["stock_tm"]
        m.GridSelfAttention = STATE["stock_ga"]
    STATE.update(mode="off")
    HELD.clear()
    return "off"


def status():
    return dict(
        mode=STATE["mode"],
        patched_module=getattr(STATE["modules"], "__name__", None),
        compute_capability=CC,
        tile_table=(S.tiles_label(CC) if NO_TILES is None else f"none:{NO_TILES.detail.split()[0]}"),
        trimul_cfg=TRIMUL_CFG,
        trimul_cfg_by_n=TRIMUL_CFG_BY_N,
        attn_cfg=ATTN_CFG_DEFAULT,
        attn_cfg_by_n=ATTN_CFG_BY_N,
        held=dict(HELD),
    )


def served_report():
    """Return counts of fused and fallback call sites seen during tracing."""
    return dict(STATE["sites"])
