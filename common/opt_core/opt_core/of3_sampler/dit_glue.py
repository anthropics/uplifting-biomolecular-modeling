"""Fused replacement for the OF3 diffusion transformer block, used in `fast` mode.

Replaces DiffusionTransformerBlock.forward from layers/diffusion_transformer.py with AdaLN, one
packed q/k/v/gate GEMM, pair-bias attention, the output GEMM, a sigmoid-gated residual add, and the
conditioned transition. Unsupported calls fall back to the upstream block.
"""

from __future__ import annotations

import atexit
import math
import os
import sys
from typing import Any, Dict, Optional

from . import dit_rows as DR

PREFIX = "[opt_core/of3_sampler.dit_glue]"
ENV: Optional[str] = None
ENV_MIN: Optional[str] = None
ENV_CORE: Optional[str] = None
ENV_ROWS: Optional[str] = None
# `honour` runs upstream for calls with use_high_precision_attention. `override` runs them fused,
# with 16-bit operands and fp32 softmax.
HIGH_PRECISION = "honour"
VALUES = ("1",)
CORE_VALUES = ("auto", "dtk")
ROWS_VALUES = ("all", "block")  # `all` also patches ConditionedTransitionBlock and AdaLN class-wide.
MIN_DEFAULT = 0
KERNEL = "dtk_kernels"
CORE_MODULE = DR.APB_CORE_MODULE
M_DIT: Optional[str] = None  # Module that defines DiffusionTransformerBlock.
CONFIGURABLE = ("PREFIX", "ENV", "ENV_MIN", "ENV_CORE", "ENV_ROWS", "HIGH_PRECISION", "M_DIT")


def configure(**kw) -> None:
    """Set module settings listed in CONFIGURABLE, raising KeyError for unknown names."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


# Whether the kernel has ever worked at each shape. If not, it isn't retried, since each try may compile it again.
_WORKS = {}
STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "impl": None,
    "served": 0,
    "fallback": {},
    "modes": {},
    "errors": {},
    "first": None,
    "min_tokens": MIN_DEFAULT,
    "core_pref": "auto",
    "core": None,
    "core_served": 0,
    "core_refused": {},
    "high_precision_asked": 0,
    "high_precision_overridden": 0,
    "rows": "all",
    "rows_state": "off",
    "cond_served": 0,
    "cond_fallback": {},
    "cond_modes": {},
    "cond_first": None,
    "adaln_served": 0,
    "adaln_fallback": {},
}
_DK = {"mod": None}
_CORE = {"mod": None, "tried": False, "why": ""}
_ONCE = set()


class Refuse(Exception):
    """Signal that a block call should fall back to the upstream block."""


def _log(msg: str, once_key=None) -> None:
    if once_key is not None:
        if once_key in _ONCE:
            return
        _ONCE.add(once_key)
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    c = (environ.get(ENV_CORE) or "auto").strip().lower()
    if c not in CORE_VALUES:
        raise ValueError(f"{ENV_CORE}={c!r} is not one of {'|'.join(CORE_VALUES)}")
    mt = (environ.get(ENV_MIN) or "").strip()
    if mt and not mt.isdigit():
        raise ValueError(f"{ENV_MIN}={mt!r} is not a non-negative integer token count")
    rw = ((environ.get(ENV_ROWS) if ENV_ROWS else None) or "all").strip().lower()
    if rw not in ROWS_VALUES:
        raise ValueError(f"{ENV_ROWS}={rw!r} is not one of {'|'.join(ROWS_VALUES)}")
    return True


def _apb_core():
    """Return the pair-bias attention backend, or None to use dtk_kernels. Resolved once."""
    if not _CORE["tried"]:
        _CORE["tried"] = True
        _CORE["mod"], _CORE["why"] = DR.resolve_apb_core(STATE["core_pref"])
        STATE["core"] = "apb" if _CORE["mod"] is not None else "dtk(%s)" % _CORE["why"]
    return _CORE["mod"]


def plan(blk, a, s, z, mask, flags: dict, mask_trans: bool = True):
    """Return (ok, reason) for whether this block call can use the fused path."""
    import torch

    if getattr(blk, "use_cross_attention", True):
        return False, "cross_attention_block"
    for k, v in flags.items():
        if v and not (k == "use_high_precision_attention" and HIGH_PRECISION == "override"):
            return False, "flag:" + k
    apb = getattr(blk, "attention_pair_bias", None)
    tr = getattr(blk, "conditioned_transition", None)
    if apb is None or tr is None or not hasattr(apb, "mha"):
        return False, "block_layout"
    mha = apb.mha
    ada = getattr(apb, "use_ada_layer_norm", None)  # DiffusionAttentionPairBias lacks this attribute.
    if (
        ada is False
        or not hasattr(apb, "linear_ada_out")
        or not hasattr(getattr(apb, "layer_norm_a", None), "layer_norm_s")
    ):
        return False, "no_adaln"
    if blk.training:
        return False, "training"
    if not (torch.is_tensor(a) and a.is_cuda and torch.is_tensor(s) and s.is_cuda and torch.is_tensor(z)):
        return False, "not_cuda"
    N = int(a.shape[-2])
    if N < STATE["min_tokens"]:
        return False, "gated:lt_min"
    if DR.compute_dtype(a) not in (torch.bfloat16, torch.float16):  # fp32 calls deliberately fall back to upstream.
        return False, "gated:cd_%s" % str(DR.compute_dtype(a)).replace("torch.", "")
    H, D = int(mha.no_heads), int(mha.c_hidden)
    if D > 128:
        return False, "head_dim:%d" % D
    c = int(a.shape[-1])
    for lin in (mha.linear_q, mha.linear_k, mha.linear_v, mha.linear_o, apb.linear_ada_out) + (
        (mha.linear_g,) if getattr(mha, "linear_g", None) is not None else ()
    ):
        if getattr(lin, "precision", None) is not None:
            return False, "linear_precision"
    if (
        tuple(mha.linear_q.weight.shape) != (H * D, c)
        or tuple(mha.linear_k.weight.shape) != (H * D, c)
        or tuple(mha.linear_v.weight.shape) != (H * D, c)
        or tuple(mha.linear_o.weight.shape) != (c, H * D)
    ):
        return False, "channels"
    if apb.linear_ada_out.bias is None or tuple(apb.linear_ada_out.weight.shape) != (c, int(s.shape[-1])):
        return False, "ada_out_layout"
    if mask is not None and int(mask.shape[-1]) != N:
        return False, "mask_shape"
    ok, why, _ = DR.plan_adaln(apb.layer_norm_a, a, s)
    if not ok:
        return False, "transition_adaln:%s" % why
    ok, why, _ = DR.plan_cond_transition(tr, a, s, mask if mask_trans else None)
    if not ok:
        return False, "transition_cond:%s" % why
    return True, ""


def _weights(blk, cd, device) -> dict:
    import torch

    apb = blk.attention_pair_bias
    mha = apb.mha
    lins = [mha.linear_q, mha.linear_k, mha.linear_v] + (
        [mha.linear_g] if getattr(mha, "linear_g", None) is not None else []
    )
    params = (
        tuple(l.weight for l in lins)
        + tuple(l.bias for l in lins if l.bias is not None)
        + (mha.linear_o.weight, apb.linear_ada_out.weight, apb.linear_ada_out.bias)
    )
    key = DR._key(params, cd, device)
    # Cache per dtype, since a CUDA graph may still read another dtype's weights.
    cache = blk.__dict__.setdefault("_of3opt_dit_glue_w", {}).get(cd)
    if cache is None or cache["key"] != key:
        with torch.no_grad():
            w_qkvg = torch.cat([l.weight.detach() for l in lins], 0).to(device=device, dtype=cd).contiguous()
            if any(l.bias is not None for l in lins):
                b_qkvg = (
                    torch.cat(
                        [
                            (
                                l.bias.detach()
                                if l.bias is not None
                                else torch.zeros(l.weight.shape[0], device=l.weight.device, dtype=l.weight.dtype)
                            )
                            for l in lins
                        ],
                        0,
                    )
                    .to(device=device, dtype=cd)
                    .contiguous()
                )
            else:
                b_qkvg = None
            w_o = mha.linear_o.weight.detach().to(device=device, dtype=cd).contiguous()
            b_o = (
                mha.linear_o.bias.detach().to(device=device, dtype=cd).contiguous()
                if mha.linear_o.bias is not None
                else None
            )
            w_ada = apb.linear_ada_out.weight.detach().to(device=device, dtype=cd).contiguous()  # [c, c_s]
            b_ada = apb.linear_ada_out.bias.detach().to(device=device, dtype=cd).contiguous()
        cache = {
            "key": key,
            "w_qkvg": w_qkvg,
            "b_qkvg": b_qkvg,
            "w_o": w_o,
            "b_o": b_o,
            "w_ada": w_ada,
            "b_ada": b_ada,
            "gated": getattr(mha, "linear_g", None) is not None,
        }
        blk.__dict__["_of3opt_dit_glue_w"][cd] = cache
        DR.STATS["packed"] += 1
    return cache


def block_forward(blk, a, s, z, mask, mask_trans: bool = True):
    """Run one diffusion transformer block on the fused path and return the updated `a`.

    Shapes: a [..., N, c], s [..., N, c_s], mask [..., N] or None.
    """
    import torch

    dk = _DK["mod"]
    apb = blk.attention_pair_bias
    mha = apb.mha
    tr = blk.conditioned_transition
    cd = DR.compute_dtype(a)
    c = int(a.shape[-1])
    N = int(a.shape[-2])
    H, D = int(mha.no_heads), int(mha.c_hidden)
    HD = H * D
    biases = apb._prep_bias(a=a, z=z, mask=mask)  # [mask bias, pair bias]
    pair = biases[1]
    nb = 1
    for d_ in tuple(pair.shape[:-3]):
        nb *= int(d_)
    R = 1
    for d_ in tuple(a.shape[:-1]):
        R *= int(d_)
    S_ = R // N
    if pair.dim() < 3 or tuple(pair.shape[-3:]) != (H, N, N) or nb not in (1, S_):
        raise Refuse("bias_shape")
    x = DR.adaln_forward(apb.layer_norm_a, a, s)
    if x.dtype != cd or tuple(x.shape) != tuple(a.shape):
        raise Refuse("adaln_out:%s" % str(x.dtype).replace("torch.", ""))
    with torch.autocast("cuda", enabled=False):
        W = _weights(blk, cd, a.device)
        x2 = x.reshape(R, c)
        # Columns are q, k, v, then the optional gate.
        qkvg = torch.addmm(W["b_qkvg"], x2, W["w_qkvg"].t()) if W["b_qkvg"] is not None else x2 @ W["w_qkvg"].t()
        ncol = qkvg.shape[1]
        q5 = qkvg.view(S_, N, ncol // HD, H, D)
        g3 = qkvg.view(S_, N, ncol)
        pb = pair.reshape(nb, H, N, N)
        o = torch.empty((R, HD), device=a.device, dtype=cd)
        o3 = o.view(S_, N, HD)
        km2 = None
        nm = 1
        if mask is not None:
            km2 = mask.reshape(-1, N)  # Token mask rows, 1 means keep.
            nm = km2.shape[0]
        scale = 1.0 / math.sqrt(D)
        served_by_core = False
        bmode = None
        core = _apb_core() if nb == 1 else None
        if core is not None:
            pbc = pb[0]  # [H, N, N]
            if pbc.stride(-1) != 1 or pbc.dtype != cd:
                pbc = pbc.to(cd).contiguous()
                cmode = "core:bias_copy"
            else:
                cmode = "core:bias_direct"
            try:
                core.pair_bias_attention(
                    qkvg[:, 0:HD],
                    qkvg[:, HD : 2 * HD],
                    qkvg[:, 2 * HD : 3 * HD],
                    pbc,
                    key_mask=km2,
                    gate=(qkvg[:, 3 * HD : 4 * HD] if W["gated"] else None),
                    num_samples=S_,
                    num_heads=H,
                    layout="rows",
                    out=o,
                    scale=scale,
                    inf=float(getattr(apb, "inf", 1e9)),
                )
                served_by_core = True
                bmode = cmode
                STATE["core_served"] += 1
            except core.Unsupported as e:  # Unsupported is raised before any work, so dtk_kernels can take over.
                ev = getattr(e, "event", type(e).__name__)
                _count(STATE["core_refused"], ev)
                _log(
                    "opt_core pair-bias attention does not support this shape (%s: %s). Falling "
                    "back to %s.flash_bias_attn." % (ev, e, KERNEL),
                    once_key=("core", ev),
                )
        if not served_by_core:
            bias_h = None
            for i in range(S_):
                if bias_h is None or nb != 1:
                    bias_h = pb[0 if nb == 1 else i]
                    if bias_h.dtype != cd or bias_h.stride(-1) != 1:
                        bias_h = bias_h.to(cd).contiguous()
                        bmode = "dtk:bias_copy"
                    else:
                        bmode = "dtk:bias_direct"
                km = None if km2 is None else km2[0 if nm == 1 else i % nm]
                dk.flash_bias_attn(
                    q5[i, :, 0].permute(1, 0, 2),
                    q5[i, :, 1].permute(1, 0, 2),
                    q5[i, :, 2].permute(1, 0, 2),
                    bias=bias_h,
                    key_mask=km,
                    gate=(g3[i][:, 3 * HD : 4 * HD] if W["gated"] else None),
                    out=o3[i],
                    scale=scale,
                )
        u = torch.addmm(W["b_o"], o, W["w_o"].t()) if W["b_o"] is not None else o @ W["w_o"].t()  # [R, c]
        P = DR.lead_period(s.shape[:-1], a.shape[:-1])
        if P is None:
            s2 = s.expand(*a.shape[:-1], s.shape[-1]).reshape(-1, s.shape[-1])
            P = R
            smode = "expanded"
        else:
            s2 = s.reshape(-1, s.shape[-1])
            smode = "direct" if P == R else "periodic"
        if s2.stride(-1) != 1:
            s2 = s2.contiguous()
        s2c = s2 if s2.dtype == cd else s2.to(cd)
        gg = torch.addmm(W["b_ada"], s2c, W["w_ada"].t())  # [P, c] adaLN-zero gate logits.
        a2 = a.reshape(R, c)
        if a2.stride(-1) != 1:
            a2 = a2.contiguous()
        a_new = dk.gate_residual(u, gate=gg, gate_period=P, res=a2, out_dtype=a.dtype, sigmoid_gate=True).view(a.shape)
    out = DR.cond_transition_forward(tr, a_new, s, mask=(mask if mask_trans else None), residual=True)
    STATE["served"] += 1
    _count(STATE["modes"], "%s:%s:s=%s:S=%d" % (str(cd).replace("torch.", ""), bmode, smode, S_))
    if STATE["first"] is None:
        STATE["first"] = "a=%s:%s s=%s pair=%s:%s mask=%s cd=%s bias=%s" % (
            tuple(a.shape),
            str(a.dtype).replace("torch.", ""),
            tuple(s.shape),
            tuple(pair.shape),
            str(pair.dtype).replace("torch.", ""),
            None if mask is None else tuple(mask.shape),
            str(cd).replace("torch.", ""),
            bmode,
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log("first fused block call: " + STATE["first"])
    return out


def _patch_block(mod) -> bool:
    Blk = mod.DiffusionTransformerBlock
    if getattr(Blk.forward, "_of3opt_dit_glue", False):
        return False
    orig = Blk.forward
    import inspect

    has_mask_trans = "_mask_trans" in inspect.signature(orig).parameters
    FLAGS = (
        "use_deepspeed_evo_attention",
        "use_cueq_triangle_kernels",
        "use_triton_triangle_kernels",
        "use_lma",
        "use_high_precision_attention",
    )

    def forward(self, a, s, z, mask=None, **kw):
        stock = lambda: orig(self, a=a, s=s, z=z, mask=mask, **kw)  # noqa: E731
        if STATE["state"] != "on" or getattr(self, "use_cross_attention", True):
            return stock()
        flags = {k: kw.get(k, False) for k in FLAGS}
        hp = bool(flags.get("use_high_precision_attention"))
        if hp:
            STATE["high_precision_asked"] += 1
        unknown = [k for k in kw if k not in FLAGS and k != "_mask_trans"]
        mask_trans = bool(kw.get("_mask_trans", True)) if has_mask_trans else True
        try:
            ok, why = (
                (False, "kwargs:" + ",".join(sorted(unknown)))
                if unknown
                else plan(self, a, s, z, mask, flags, mask_trans=mask_trans)
            )
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            ok, why = False, "plan_error:%s" % type(e).__name__
        if not ok:
            _count(STATE["fallback"], why)
            _log(
                "block call a=%s: falling back to the original block (fallback:%s)" % (tuple(a.shape), why),
                once_key=("fb", why),
            )
            return stock()
        if _WORKS.get(("block", a.shape)) is False:
            return stock()
        try:
            out = block_forward(self, a, s, z, mask, mask_trans=mask_trans)
            _WORKS["block", a.shape] = True
            if hp:
                STATE["high_precision_overridden"] += 1
            return out
        except (Refuse, DR.Refuse) as e:
            why = str(e) or "refused"
            _count(STATE["fallback"], why)
            _log(
                "block call a=%s: falling back to the original block (fallback:%s)" % (tuple(a.shape), why),
                once_key=("fb", why),
            )
            return stock()
        except Exception as e:  # noqa: BLE001  # Inputs are untouched, so the upstream block can rerun.
            from ..oom import is_oom

            if is_oom(e):
                raise
            why = "error:%s" % type(e).__name__
            _count(STATE["fallback"], why)
            _WORKS.setdefault(("block", a.shape), False)
            _count(STATE["errors"], why)
            _log(
                "fused block raised %r on a=%s, falling back to the original block (%s)"
                % (e, tuple(a.shape), why),
                once_key=("err", why),
            )
            return stock()

    forward._of3opt_dit_glue = True
    forward.__wrapped__ = orig
    Blk.forward = forward
    return True


def _rows_fallback(kind: str, why: str, shape) -> None:
    _count(STATE[kind + "_fallback"], why)
    _log(
        "%s call a=%s: falling back to the original method (fallback:%s:%s)" % (kind, tuple(shape), kind, why),
        once_key=("rows", kind, why),
    )


def _cond_forward_factory(orig):
    """Wrap ConditionedTransitionBlock.forward to use dit_rows, returning the update without the residual."""

    def forward(self, a, s, mask=None, chunk_size=None, **kw):
        stock = lambda: orig(self, a, s, mask=mask, chunk_size=chunk_size, **kw)  # noqa: E731
        if STATE["rows_state"] != "on":
            return stock()
        import torch

        if kw:
            _rows_fallback("cond", "kwargs:" + ",".join(sorted(kw)), getattr(a, "shape", ()))
            return stock()
        if chunk_size is not None:
            _rows_fallback("cond", "chunked", a.shape)
            return stock()
        try:
            ok, why, mode = DR.plan_cond_transition(self, a, s, mask)
            if not ok:
                _rows_fallback("cond", why, a.shape)
                return stock()
            if _WORKS.get(("cond", a.shape)) is False:
                return stock()
            out = DR.cond_transition_forward(self, a, s, mask=mask, residual=False)
            _WORKS["cond", a.shape] = True
        except DR.Refuse as e:
            _rows_fallback("cond", str(e) or "refused", a.shape)
            return stock()
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            why = "error:%s" % type(e).__name__
            _WORKS.setdefault(("cond", a.shape), False)
            _count(STATE["errors"], "cond:" + why)
            _rows_fallback("cond", why, a.shape)
            return stock()
        STATE["cond_served"] += 1
        _count(
            STATE["cond_modes"],
            "%s:%s%s" % (str(DR.compute_dtype(a)).replace("torch.", ""), mode, "" if mask is None else ":mask"),
        )
        if STATE["cond_first"] is None:
            STATE["cond_first"] = "a=%s:%s s=%s mask=%s" % (
                tuple(a.shape),
                str(a.dtype).replace("torch.", ""),
                tuple(s.shape),
                None if mask is None else tuple(mask.shape),
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log("first fused conditioned-transition call: " + STATE["cond_first"])
        return out

    forward._of3opt_dit_rows = True
    forward.__wrapped__ = orig
    return forward


def _adaln_forward_factory(orig):
    """Wrap AdaLN.forward to use dit_rows when compute and input dtypes match."""

    def forward(self, a, s, **kw):
        stock = lambda: orig(self, a, s, **kw)  # noqa: E731
        if STATE["rows_state"] != "on":
            return stock()
        import torch

        if kw:
            _rows_fallback("adaln", "kwargs:" + ",".join(sorted(kw)), getattr(a, "shape", ()))
            return stock()
        try:
            ok, why, _ = DR.plan_adaln(self, a, s)
            if not ok:
                _rows_fallback("adaln", why, a.shape)
                return stock()
            cd = DR.compute_dtype(a)
            if cd != a.dtype:  # Upstream returns the LayerNorm's dtype here, and consumers may depend on it.
                _rows_fallback("adaln", "mixed_%s" % str(cd).replace("torch.", ""), a.shape)
                return stock()
            if _WORKS.get(("adaln", a.shape)) is False:
                return stock()
            out = DR.adaln_forward(self, a, s)
            _WORKS["adaln", a.shape] = True
        except DR.Refuse as e:
            _rows_fallback("adaln", str(e) or "refused", a.shape)
            return stock()
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            why = "error:%s" % type(e).__name__
            _WORKS.setdefault(("adaln", a.shape), False)
            _count(STATE["errors"], "adaln:" + why)
            _rows_fallback("adaln", why, a.shape)
            return stock()
        STATE["adaln_served"] += 1
        return out

    forward._of3opt_dit_rows = True
    forward.__wrapped__ = orig
    return forward


def _patch_rows(mod) -> str:
    """Patch ConditionedTransitionBlock and AdaLN forwards class-wide.

    Returns "" or the reason they are unavailable.
    """
    CTB = getattr(mod, "ConditionedTransitionBlock", None)
    if CTB is None:
        return "no ConditionedTransitionBlock in %s" % getattr(mod, "__name__", mod)
    tmod = sys.modules.get(getattr(CTB, "__module__", ""))
    Ada = getattr(tmod, "AdaLN", None) if tmod is not None else None
    if Ada is None:
        return "no AdaLN in %s (the module defining ConditionedTransitionBlock)" % getattr(tmod, "__name__", "?")
    if not getattr(CTB.forward, "_of3opt_dit_rows", False):
        CTB.forward = _cond_forward_factory(CTB.forward)
    if not getattr(Ada.forward, "_of3opt_dit_rows", False):
        Ada.forward = _adaln_forward_factory(Ada.forward)
    return ""


def census_line() -> str:
    core_c = None
    try:
        core_c = _CORE["mod"].census() if _CORE["mod"] is not None and hasattr(_CORE["mod"], "census") else None
    except Exception:  # noqa: BLE001
        pass
    return (
        f"{PREFIX} LEVER name=dit_glue state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" impl={STATE['impl']} min_tokens={STATE['min_tokens']} served={STATE['served']} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'} "
        f"modes={','.join('%s:%d' % kv for kv in sorted(STATE['modes'].items())) or 'none'} "
        f"core={STATE['core'] or ('pending:' + STATE['core_pref'])} core_served={STATE['core_served']} "
        f"core_refused={','.join('%s:%d' % kv for kv in sorted(STATE['core_refused'].items())) or 'none'} "
        f"high_precision={HIGH_PRECISION} high_precision_asked={STATE['high_precision_asked']} "
        f"high_precision_overridden={STATE['high_precision_overridden']}"
        + f" rows={STATE['rows'] if STATE['rows_state'] in ('on', 'off') else STATE['rows_state']} "
        f"cond_served={STATE['cond_served']} cond_fallback="
        f"{','.join('%s:%d' % kv for kv in sorted(STATE['cond_fallback'].items())) or 'none'} cond_modes="
        f"{','.join('%s:%d' % kv for kv in sorted(STATE['cond_modes'].items())) or 'none'} "
        f"adaln_served={STATE['adaln_served']} adaln_fallback="
        f"{','.join('%s:%d' % kv for kv in sorted(STATE['adaln_fallback'].items())) or 'none'}"
        + (f" core_census={core_c}" if core_c is not None else "")
        + (f" first={STATE['first']}" if STATE["first"] else "")
        + (f" cond_first={STATE['cond_first']}" if STATE["cond_first"] else "")
    )


def install(environ=None) -> dict:
    """Patch DiffusionTransformerBlock.forward class-wide if enabled. Idempotent.

    By default also patches AdaLN and ConditionedTransitionBlock. Raises if the kernel module is
    missing or too old.
    """
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not (M_DIT):
        raise RuntimeError(f"{PREFIX} model module path not set: call configure(M_DIT=) before install")
    from opt_core.kernels import route

    route(KERNEL)
    import importlib

    dk = importlib.import_module(KERNEL)
    import inspect

    if "rowmask" not in inspect.signature(dk.gate_residual).parameters:
        raise RuntimeError(
            f"{PREFIX} {KERNEL} at {getattr(dk, '__file__', None)} is missing the row-masked gate_residual "
            "(requires opt_core >= 0.5.18.20)"
        )
    _DK["mod"] = dk
    DR._DK["mod"] = dk
    STATE["min_tokens"] = int((environ.get(ENV_MIN) or "").strip() or MIN_DEFAULT)
    STATE["core_pref"] = (environ.get(ENV_CORE) or "auto").strip().lower()
    mod = importlib.import_module(M_DIT)
    _patch_block(mod)
    STATE["rows"] = ((environ.get(ENV_ROWS) if ENV_ROWS else None) or "all").strip().lower()
    if STATE["rows"] == "all":
        why = _patch_rows(mod)
        STATE["rows_state"] = "on" if not why else "unavailable:" + why
        if why:
            _log(
                "fused ConditionedTransitionBlock / AdaLN kernels unavailable (%s). These calls "
                "use the original methods." % why
            )
    STATE["state"] = "on"
    STATE["impl"] = getattr(dk, "__file__", None)
    STATE["installed"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "installed: dit_glue enabled for the token diffusion transformer's self-attention blocks (attention "
            f"kernel: {'module ' + CORE_MODULE + ' if available, otherwise ' if STATE['core_pref'] == 'auto' else ''}"
            f"{KERNEL}.flash_bias_attn) from {STATE['impl']}, min_tokens={STATE['min_tokens']}, rows={STATE['rows']}"
            + (
                (
                    " (ConditionedTransitionBlock.forward and AdaLN.forward also use the fused kernels for all other "
                    "conditioned sub-layers, including the atom transformer)"
                )
                if STATE["rows_state"] == "on"
                else ""
            )
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
