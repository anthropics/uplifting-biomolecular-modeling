"""Patch OpenFold3's PairBlock to run its pair updates on opt_core's fused kernels.

PairBlock.forward is restated so that the pair transition can update z in place. Unsupported calls
fall back, though some raise if OPENFOLD3_OB0_OPT_PAIR_STRICT=1.

The fused TriMul workspace grows with N without limit, so large inputs can exhaust GPU memory.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
from typing import Any, Dict, Optional

PREFIX = "[openfold3_ob0-opt/pairfused]"
LEVER_NAMES = ("trimul_v4", "triatt_block", "pair_transition")
# Preferred transition variants, in order. `pb_forward` (PairBlock proper's restated tail) uses
# v2_fold to update z in place.
TRANSITION_VARIANTS = ("v2_fold", "v1")
ENV_LEVERS = "OPENFOLD3_OB0_OPT_PAIR"
ENV_IMPL = "OPENFOLD3_OB0_OPT_PAIR_IMPL"
ENV_LN = "OPENFOLD3_OB0_OPT_PAIR_LN"
ENV_CORE = "OPENFOLD3_OB0_OPT_PAIR_CORE"
ENV_STRICT = "OPENFOLD3_OB0_OPT_PAIR_STRICT"
ENV_TRIMUL_PROVIDER = "OPENFOLD3_OB0_OPT_TRIMUL_PROVIDER"
ENV_TRIMUL_WORD = "OPENFOLD3_OB0_OPT_TRIMUL_WORD"
ENV_TRIMUL_TIER = "OPENFOLD3_OB0_OPT_TRIMUL_TIER"


def trimul_weights(mod) -> dict:
    """Map a TriangleMultiplicativeUpdate's parameters to the fused TriMul weight names.

    The row-sharded TriMul in opt_core.mem.rowpair also reads this map, so keep its keys stable.
    """
    return dict(
        ln_in_w=mod.layer_norm_in.weight,
        ln_in_b=mod.layer_norm_in.bias,
        ln_out_w=mod.layer_norm_out.weight,
        ln_out_b=mod.layer_norm_out.bias,
        w_o=mod.linear_z.weight,
        w_og=mod.linear_g.weight,
        w_ag=mod.linear_a_g.weight,
        w_ap=mod.linear_a_p.weight,
        w_bg=mod.linear_b_g.weight,
        w_bp=mod.linear_b_p.weight,
        b_o=mod.linear_z.bias,
        b_og=mod.linear_g.bias,
        b_ag=mod.linear_a_g.bias,
        b_ap=mod.linear_a_p.bias,
        b_bg=mod.linear_b_g.bias,
        b_bp=mod.linear_b_p.bias,
    )


TRUNK_C = 128  # Pair width c_z of the trunk, MSA module and confidence head.
# Triangle attention bias layout, keyed by `ending`. Upstream keeps the ending node's bias in z's original orientation.
BIAS_FRAME = {False: "x", True: "z"}

STATE: Dict[str, Any] = {
    "installed": False,
    "levers": [],
    "impl": None,
    "core": None,
    "provider": None,
    "trimul_provider": None,
    "ln": None,
    "strict": False,
    "errors": [],
    "counts": {n: {"served": 0, "fallback": 0} for n in LEVER_NAMES},
    "reasons": {n: {} for n in LEVER_NAMES},
    "degraded": {n: {} for n in LEVER_NAMES},
    "first": {},
}
_LOCK = threading.Lock()
_ONCE: set = set()


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _log_once(key: str, msg: str) -> None:
    if key not in _ONCE:
        _ONCE.add(key)
        _log(msg)


def _count(lever: str, served: bool, reason: str = "", C: int = 0) -> None:
    with _LOCK:
        c = STATE["counts"][lever]
        if served:
            c["served"] += 1
        else:
            c["fallback"] += 1
            r = STATE["reasons"][lever]
            r[reason] = r.get(reason, 0) + 1
            if _is_degradation(reason, C):
                d = STATE["degraded"][lever]
                d[reason] = d.get(reason, 0) + 1


def _is_degradation(reason: str, C: int) -> bool:
    """Return True for an unexpected fallback at the trunk pair width."""
    return C == TRUNK_C and not str(reason).startswith(STRICT_EXEMPT)


def fallbacks() -> Dict[str, int]:
    """Return unexpected fallback counts at the trunk pair width, by optimization and reason."""
    with _LOCK:
        return {
            f"{lever}:{reason}": n for lever, d in STATE["degraded"].items() for reason, n in sorted(d.items()) if n
        }


def levers_requested(environ=None) -> list:
    environ = os.environ if environ is None else environ
    out = []
    for w in (environ.get(ENV_LEVERS) or "").replace(" ", "").replace(",", ":").split(":"):
        if not w:
            continue
        if w not in LEVER_NAMES:
            raise ValueError(f"{ENV_LEVERS}: unknown optimization {w!r}, expected one of: {', '.join(LEVER_NAMES)}")
        if w not in out:
            out.append(w)
    return out


def _residual_fields() -> str:
    """Format counts of attention residuals added in place vs out of place."""
    r = STATE.get("residual", {"epilogue": 0, "add": 0})
    return f" residual=epilogue:{r['epilogue']},add:{r['add']}"


def census_lines() -> list:
    lines = []
    for name in LEVER_NAMES:
        if name not in STATE["levers"]:
            continue
        c = STATE["counts"][name]
        rs = STATE["reasons"][name]
        extra = " ".join(f"fallback:{k}={v}" for k, v in sorted(rs.items()))
        first = STATE["first"].get(name)
        dg = sum(STATE["degraded"][name].values())
        lines.append(
            f"{PREFIX} LEVER name={name} state=on served={c['served']} fallback={c['fallback']} degraded={dg}"
            + (f" {extra}" if extra else "")
            + (
                f" impl={STATE['impl']} core={STATE['core']}" + _residual_fields()
                if name == "triatt_block"
                else f" impl={STATE['impl']}" + _transition_fields()
                if name == "pair_transition"
                else " impl=fpf_trimul_v4.generic"
            )
            + (f" first={first}" if first else "")
        )
        if name == "triatt_block" and STATE.get("provider") is not None:
            lines.append(f"{PREFIX} LEVER name=triatt_provider state=on {STATE['provider'].fields()}")
        if name == "trimul_v4" and STATE.get("trimul_provider") is not None:
            lines.append(f"{PREFIX} LEVER name=trimul_provider state=on {STATE['trimul_provider'].fields()}")
    return lines


def _transition_fields() -> str:
    """Format transition call counts for the log.

    The `fold` field counts residuals added in place (PairBlock proper's restated tail,
    `pb_forward`) and those added by the caller.
    """
    variants = ",".join(f"{k}:{v}" for k, v in sorted(STATE.get("variants", {}).items())) or "none"
    roles = ",".join(f"{k}:{v}" for k, v in sorted(STATE.get("roles", {}).items())) or "none"
    fold = STATE.get("fold", {"inplace": 0, "update": 0})
    return f" variants={variants} roles={roles} fold=inplace:{fold['inplace']},update:{fold['update']}"


# Fallback reasons that are expected even at the trunk pair width. `cell:` means opt_core chose
# upstream's implementation, e.g. for small inputs.
STRICT_EXEMPT = ("n<", "N<", "chunk", "training", "stream:float32", "cell:")


def _strict_refusal(lever: str, reason: str, C: int, N: int) -> None:
    """Raise on an unexpected trunk-width fallback if OPENFOLD3_OB0_OPT_PAIR_STRICT=1."""
    if STATE["strict"] and _is_degradation(reason, C):
        raise RuntimeError(
            f"{PREFIX} {lever}: trunk input not supported by the fused kernel (c_z={C}, N={N}): {reason}. Cannot fall "
            f"back because {ENV_STRICT}=1. Unset {ENV_LEVERS} to run without the fused pair kernels."
        )


def _flat(z, pair_mask):
    """Flatten z to [B, N, N, C] and the pair mask to [B, N, N].

    Returns (z4, mask3, lead, why), where `why` is a fallback reason or None.
    """
    lead = tuple(z.shape[:-3])
    z4 = z.reshape(-1, *z.shape[-3:]) if z.dim() != 4 else z
    m3 = None
    if pair_mask is not None:
        m3 = pair_mask.reshape(-1, *pair_mask.shape[-2:]) if pair_mask.dim() != 3 else pair_mask
        if m3.shape[0] != z4.shape[0]:
            if m3.shape[0] != 1:
                return z4, m3, lead, "mask-batch"
            m3 = m3.expand(z4.shape[0], -1, -1)
    return z4, m3, lead, None


def _install_trimul_v4(PairBlock, TMU):
    from opt_core.kernels import route

    route("fpf_trimul_v4")  # Make `import fpf_trimul_v4` resolve to the bundled kernel.
    from opt_core.kernels.fpf_trimul_v4 import generic as G
    import torch

    _inner = PairBlock.tri_mul_out_in
    router = None
    from .. import of3_trimul

    if of3_trimul.requested():  # Let opt_core's TriMul dispatcher choose the kernel per call shape.
        router = of3_trimul.Router(of3_trimul.spec())
        STATE["trimul_provider"] = router
        how = "mode default" if router.by_tier else "user setting"
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                "trimul_provider: TriMul kernel selected for each kind of call by opt_core.kernels.trimul, "
                f"word={router.word} ({how}). Unsupported calls use the v4 kernel, then this mode's standard TriMul."
            )

    def _weights(mod):
        w = getattr(mod, "_of3v2_trimul_w", None)
        if w is None:
            w = G.pack_weights(**trimul_weights(mod))
            mod._of3v2_trimul_w = w
        return w

    def tri_mul_out_in(
        self, z, pair_mask, inplace_safe, use_cueq_triangle_kernels=False, use_triton_triangle_kernels=False
    ):
        mods = (self.tri_mul_out, self.tri_mul_in)
        why = None
        if self.training:
            why = "training"
        elif not all(type(m) in TMU for m in mods):
            why = "module:" + type(mods[0]).__name__
        elif z.dim() < 3:
            why = f"rank{z.dim()}"
        else:
            z4, m3, lead, why = _flat(z, pair_mask)  # z is [..., N, N, C].
            C = z.shape[-1]
            N = z.shape[-2]
            kit_why = None  # Why the v4 kernel can't handle this call. The dispatcher may choose another kernel.
            if why is not None:
                pass
            elif C != mods[0].c_hidden or C not in (128, 256):
                kit_why = f"c:{C}x{mods[0].c_hidden}"
            elif N < G.N_MIN:
                kit_why = f"n<{G.N_MIN}"
            if why is None and (kit_why is None or router is not None):
                if z.dtype not in (torch.bfloat16, torch.float32) or not z.is_cuda:
                    why = f"dtype:{str(z.dtype).replace('torch.', '')}"
                elif pair_mask is not None and tuple(pair_mask.shape[-2:]) != (N, N):
                    why = "mask-shape"
            if why is None and kit_why is None:
                ok, r = G.supported(z4, m3, weights=_weights(mods[0]))
                if not ok:
                    kit_why = r
            if why is None and kit_why is not None and router is None:
                why = kit_why
        if why is not None:
            _count("trimul_v4", False, why, C=int(z.shape[-1]))
            _strict_refusal("trimul_v4", why, z.shape[-1], z.shape[-2])
            _log_once(
                "tm_fb:" + why,
                f"trimul_v4: z={tuple(z.shape)} {z.dtype} not supported, falling back to this mode's "
                f"standard TriMul (fallback:{why})",
            )
            if router is not None:
                router.count_line(why)
            return _inner(
                self,
                z,
                pair_mask,
                inplace_safe,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
            )
        m = m3 if m3 is None or m3.dtype == z4.dtype else m3.to(z4.dtype)  # [B, N, N], 1 = keep, in z's dtype.
        if router is None:
            for mod, outgoing in ((self.tri_mul_out, True), (self.tri_mul_in, False)):
                # Returns z + update. Dropout is a no-op at inference.
                z4 = G.trimul_packed(z4, m, outgoing=outgoing, weights=_weights(mod), residual=True)
        else:
            dm = ((self.tri_mul_out, "outgoing"), (self.tri_mul_in, "incoming"))
            plans = [router.plan(mod, z4, m, direction, kit_why) for mod, direction in dm]
            on_line = [p for p in plans if p.kind == "line"]
            if on_line:
                why = on_line[0].reason or "line"
                router.count_line(why)
                _count("trimul_v4", False, why, C=int(z.shape[-1]))
                _strict_refusal("trimul_v4", why, z.shape[-1], z.shape[-2])
                _log_once(
                    "tm_fb:" + why,
                    f"trimul_v4: falling back to this mode's standard TriMul for z={tuple(z.shape)} {z.dtype} "
                    f"(fallback:{why}, trimul_provider word={router.word})",
                )
                return _inner(
                    self,
                    z,
                    pair_mask,
                    inplace_safe,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_triton_triangle_kernels=use_triton_triangle_kernels,
                )
            for (mod, direction), plan in zip(dm, plans):
                zin = z4
                out = None
                while plan.kind == "row":
                    ref_fn = (
                        (
                            lambda mod=mod, zin=zin, direction=direction: G.trimul_packed(
                                zin, m, outgoing=(direction == "outgoing"), weights=_weights(mod), residual=True
                            )
                        )
                        if kit_why is None
                        else None
                    )
                    out = router.serve_row(plan, mod, zin, m, direction, ref_fn=ref_fn)
                    if out is not None:
                        break
                    # The kernel was rejected at run time, so plan the next candidate.
                    plan = router.plan(mod, zin, m, direction, kit_why)
                if out is None:  # Fall back and rerun both directions from the original z.
                    why = plan.reason or "line"
                    router.count_line(why)
                    _count("trimul_v4", False, why, C=int(z.shape[-1]))
                    _log_once(
                        "tm_fb:" + why,
                        f"trimul_v4: falling back to this mode's standard TriMul for z={tuple(z.shape)} {z.dtype} "
                        f"(fallback:{why}, trimul_provider word={router.word})",
                    )
                    return _inner(
                        self,
                        z,
                        pair_mask,
                        inplace_safe,
                        use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                        use_triton_triangle_kernels=use_triton_triangle_kernels,
                    )
                z4 = out
        z = z4.reshape(*lead, *z4.shape[-3:])
        _count("trimul_v4", True)
        if "trimul_v4" not in STATE["first"]:
            STATE["first"]["trimul_v4"] = f"{tuple(z.shape)}:{str(z.dtype).replace('torch.', '')}"
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"trimul_v4: first call handled, z={tuple(z.shape)} {z.dtype} (fpf_trimul_v4.generic with fused "
                    f"residual, configuration {G.COUNTS.get('first_call')})"
                )
        return z

    PairBlock.tri_mul_out_in = tri_mul_out_in


def _ln_mode(z) -> str:
    return "stock" if STATE["ln"] == "stock" else "fused"


def _install_triatt_block(PairBlock, TriangleAttention):
    from opt_core.attn import pair_fused as PF
    import torch

    _inner = PairBlock.tri_att_start_end
    impl = STATE["impl"]
    core = STATE["core"]
    if isinstance(core, str) and core.startswith("provider"):
        from .. import of3_triattn

        core = of3_triattn.pair_core(core)
        STATE["provider"] = core
    STATE.setdefault("residual", {"epilogue": 0, "add": 0})

    def _weights(att):
        W = getattr(att, "_of3v2_triatt_w", None)
        if W is None:
            mha = att.mha
            # The packed weights assume these projections have no bias, as in upstream.
            for lin in (att.linear_z, mha.linear_q, mha.linear_k, mha.linear_v, mha.linear_g):
                assert lin.bias is None, (
                    f"{PREFIX} triatt_block: {lin} has a bias, which the fused kernel does not support"
                )
            W = PF.pack_triattn_weights(
                ln_w=att.layer_norm.weight,
                ln_b=att.layer_norm.bias,
                w_q=mha.linear_q.weight,
                w_k=mha.linear_k.weight,
                w_v=mha.linear_v.weight,
                w_g=mha.linear_g.weight,
                w_b=att.linear_z.weight,
                w_o=mha.linear_o.weight,
                b_o=mha.linear_o.bias,
                n_heads=att.no_heads,
                head_dim=att.c_hidden,
                eps=getattr(att.layer_norm, "eps", 1e-5),
                device=att.linear_z.weight.device,
            )
            att._of3v2_triatt_w = W
        return W

    def _x_ln(att, z, ending):
        x = z.transpose(-2, -3) if ending else z
        return att.layer_norm(x).to(torch.bfloat16).contiguous()

    def tri_att_start_end(
        self,
        z,
        _attn_chunk_size,
        pair_mask,
        use_deepspeed_evo_attention,
        use_cueq_triangle_kernels,
        use_triton_triangle_kernels=False,
        use_lma=False,
        inplace_safe=False,
    ):
        atts = (self.tri_att_start, self.tri_att_end)
        why = None
        if self.training:
            why = "training"
        elif (
            not all(type(a) is TriangleAttention and getattr(a, "starting", True) for a in atts)
            or atts[0].mha.linear_g is None
        ):
            why = "module"
        elif z.dim() < 3:
            why = f"rank{z.dim()}"
        elif z.dtype != torch.bfloat16:  # The kernels take bf16 activations, so other dtypes fall back.
            why = f"stream:{str(z.dtype).replace('torch.', '')}"
        else:
            z4, m3, lead, why = _flat(z, pair_mask)
            ln = _ln_mode(z)
            # Add the residual in place only for a plain PairBlock, since TemplatePairBlock's z may alias its input.
            residual = (
                not why
                and type(self) is PairBlock
                and z4.is_contiguous()
                and all(
                    PF.supported_triattn(z4, _weights(a), m3, impl=impl, core=core, ending=e, ln=ln, residual=True)[0]
                    for a, e in zip(atts, (False, True))
                )
            )
            for a, ending in () if why or residual else zip(atts, (False, True)):
                ok, r = PF.supported_triattn(
                    z4, _weights(a), m3, impl=impl, core=core, ending=ending, ln=ln, residual=False
                )
                if not ok:
                    why = r
                    break
        if why is not None:
            _count("triatt_block", False, why, C=int(z.shape[-1]))
            _strict_refusal("triatt_block", why, z.shape[-1], z.shape[-2])
            _log_once(
                "ta_fb:" + why,
                f"triatt_block: z={tuple(z.shape)} {z.dtype} not supported, falling back to the original triangle "
                f"attention (fallback:{why})",
            )
            return _inner(
                self,
                z,
                _attn_chunk_size,
                pair_mask,
                use_deepspeed_evo_attention,
                use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
                use_lma=use_lma,
                inplace_safe=inplace_safe,
            )
        ln = _ln_mode(z)
        for a, ending in zip(atts, (False, True)):
            x_ln = _x_ln(a, z4, ending) if ln == "stock" else None
            if residual:  # Add the update into z in place.
                PF.tri_attn_block(
                    z4,
                    _weights(a),
                    m3,
                    ending=ending,
                    residual=True,
                    impl=impl,
                    core=core,
                    ln=ln,
                    x_ln=x_ln,
                    bias_frame=BIAS_FRAME[ending],
                )
            else:
                u = PF.tri_attn_block(
                    z4,
                    _weights(a),
                    m3,
                    ending=ending,
                    residual=False,
                    impl=impl,
                    core=core,
                    ln=ln,
                    x_ln=x_ln,
                    bias_frame=BIAS_FRAME[ending],
                )
                z4 = z4 + u
        STATE["residual"]["epilogue" if residual else "add"] += 1
        z = z4.reshape(*lead, *z4.shape[-3:])
        _count("triatt_block", True)
        if "triatt_block" not in STATE["first"]:
            STATE["first"]["triatt_block"] = f"{tuple(z.shape)}:{str(z.dtype).replace('torch.', '')}:ln={ln}"
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"triatt_block: first call handled, z={tuple(z.shape)} {z.dtype} impl={impl} core={core} ln={ln} "
                    f"residual={'epilogue' if residual else 'add'} (ending node read without a transpose copy, "
                    f"bias_frame={BIAS_FRAME[True]})"
                )
        return z

    PairBlock.tri_att_start_end = tri_att_start_end


def _install_pair_transition(PairBlock, SwiGLUTransition):
    from opt_core.attn import pair_fused as PF
    import torch

    _inner_fwd = SwiGLUTransition.forward
    _inner_pb_init_done = getattr(PairBlock, "_of3v2_tagging", False)
    t_impl = STATE["impl"] if STATE["impl"] in ("fpf", "lnl") else "fpf"

    def _weights(tr):
        T = getattr(tr, "_of3v2_trans_w", None)
        if T is None:
            for lin in (tr.swiglu.linear_a, tr.swiglu.linear_b, tr.linear_out):
                assert lin.bias is None, (
                    f"{PREFIX} pair_transition: {lin} has a bias, which the fused kernel does not support"
                )
            T = PF.pack_transition_weights(
                ln_w=tr.layer_norm.weight,
                ln_b=tr.layer_norm.bias,
                w_a=tr.swiglu.linear_a.weight,
                w_b=tr.swiglu.linear_b.weight,
                w_out=tr.linear_out.weight,
                eps=getattr(tr.layer_norm, "eps", 1e-5),
                device=tr.linear_out.weight.device,
            )
            tr._of3v2_trans_w = T
        return T

    # Tag PairBlock's own transitions, the only ones this optimization handles.
    # In eval with bf16 z and inplace_safe, when the v2_fold variant applies, PairBlock.forward
    # restates its tail `z = add(z, pair_transition(z, mask), inplace)` as one kernel writing z +
    # mask*T(z) in place.
    import inspect

    _pb_forward = PairBlock.forward
    _pb_sig = inspect.signature(_pb_forward)

    def pb_forward(self, z, *a, **k):
        tr = self.pair_transition
        if not getattr(tr, "_of3v2_pair", False) and isinstance(tr, SwiGLUTransition):
            tr._of3v2_pair = True
        if (
            type(self) is not PairBlock
            or self.training
            or not (isinstance(tr, SwiGLUTransition) and torch.is_tensor(z) and z.is_cuda and z.dtype == torch.bfloat16)
        ):
            return _pb_forward(self, z, *a, **k)
        try:
            bound = _pb_sig.bind(self, z, *a, **k)
            bound.apply_defaults()
            kw = bound.arguments
        except TypeError:
            return _pb_forward(self, z, *a, **k)
        if not kw.get("inplace_safe", False):
            return _pb_forward(self, z, *a, **k)
        pair_mask = kw.get("pair_mask")
        pair_trans_mask = pair_mask if kw.get("_mask_trans", True) else None
        if pair_trans_mask is not None and tuple(pair_trans_mask.shape) != tuple(z.shape[:-1]):
            try:
                pair_trans_mask = pair_trans_mask.expand(tuple(z.shape[:-1]))
            except RuntimeError:
                return _pb_forward(self, z, *a, **k)
        ok, word = PF.transition_plan_words(
            z,
            _weights(tr),
            impl=t_impl,
            ln=_ln_mode(z),
            residual=True,
            mask=pair_trans_mask,
            variants=TRANSITION_VARIANTS,
        )
        if not (ok and word == "v2_fold"):
            return _pb_forward(self, z, *a, **k)
        attn_chunk = kw.get("_attn_chunk_size")
        if attn_chunk is None:
            attn_chunk = kw.get("chunk_size")
        z = self.tri_mul_out_in(
            z=z,
            pair_mask=pair_mask,
            inplace_safe=True,
            use_cueq_triangle_kernels=kw.get("use_cueq_triangle_kernels", False),
            use_triton_triangle_kernels=kw.get("use_triton_triangle_kernels", False),
        )
        z = self.tri_att_start_end(
            z=z,
            _attn_chunk_size=attn_chunk,
            pair_mask=pair_mask,
            use_deepspeed_evo_attention=kw.get("use_deepspeed_evo_attention", False),
            use_cueq_triangle_kernels=kw.get("use_cueq_triangle_kernels", False),
            use_triton_triangle_kernels=kw.get("use_triton_triangle_kernels", False),
            use_lma=kw.get("use_lma", False),
            inplace_safe=True,
        )
        from openfold3.core.utils.tensor_utils import add

        # Use an unfused residual add for a non-bf16 or non-contiguous z.
        if z.dtype != torch.bfloat16 or not z.is_contiguous():
            return add(z, tr(z, mask=pair_trans_mask, chunk_size=kw.get("chunk_size")), inplace=True)
        ln = _ln_mode(z)
        try:
            PF.transition(
                z,
                _weights(tr),
                residual=True,
                ln=ln,
                impl=t_impl,
                mask=pair_trans_mask,
                out=z,
                variants=TRANSITION_VARIANTS,
            )
        except PF.Unsupported as e:
            why = e.reason if e.reason.startswith("no-cell:") else "fold:" + e.reason
            _count("pair_transition", False, why, C=int(z.shape[-1]))
            _strict_refusal("pair_transition", why, z.shape[-1], z.shape[-2])
            _log_once(
                "tr_fb:" + why,
                f"pair_transition: z={tuple(z.shape)} {z.dtype} not supported, falling back to the original "
                f"transition and residual add (fallback:{why})",
            )
            return add(z, _inner_fwd(tr, z, mask=pair_trans_mask, chunk_size=kw.get("chunk_size")), inplace=True)
        _count("pair_transition", True)
        STATE.setdefault("variants", {})
        STATE.setdefault("roles", {})
        STATE.setdefault("fold", {"inplace": 0, "update": 0})
        STATE["variants"]["v2_fold"] = STATE["variants"].get("v2_fold", 0) + 1
        role = f"pair:c{int(z.shape[-1])}"
        STATE["roles"][role] = STATE["roles"].get(role, 0) + 1
        STATE["fold"]["inplace"] += 1
        if "pair_transition" not in STATE["first"]:
            STATE["first"]["pair_transition"] = (
                f"{tuple(z.shape)}:{str(z.dtype).replace('torch.', '')}:ln={ln}:v2_fold:inplace"
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"pair_transition: first call handled, x={tuple(z.shape)} {z.dtype} ln={ln} variant=v2_fold in "
                    "place (block tail z + mask*T(z) in one kernel)"
                )
        return z

    if not _inner_pb_init_done:
        PairBlock.forward = pb_forward
        PairBlock._of3v2_tagging = True

    def forward(self, x, mask=None, chunk_size=None, ckpt_chunk_size=None):
        if not getattr(self, "_of3v2_pair", False):
            return _inner_fwd(self, x, mask=mask, chunk_size=chunk_size, ckpt_chunk_size=ckpt_chunk_size)
        why = None
        variant = None
        mask_rows = None
        if self.training:
            why = "training"
        elif ckpt_chunk_size is not None:
            why = "ckpt_chunk"
        elif x.dim() < 2 or not x.is_cuda:
            why = "rank"
        elif x.dtype != torch.bfloat16:
            why = f"stream:{str(x.dtype).replace('torch.', '')}"
        else:
            ln = _ln_mode(x)
            mask_rows = mask
            if mask is not None and tuple(mask.shape) != tuple(x.shape[:-1]):
                try:
                    mask_rows = mask.expand(tuple(x.shape[:-1]))
                except RuntimeError:
                    mask_rows = None
            ok, r = PF.transition_plan_words(
                x, _weights(self), impl=t_impl, ln=ln, residual=False, mask=mask_rows, variants=TRANSITION_VARIANTS
            )
            if not ok and mask_rows is not None and r.startswith("mask"):
                mask_rows = None
                ok, r = PF.transition_plan_words(
                    x, _weights(self), impl=t_impl, ln=ln, residual=False, mask=None, variants=TRANSITION_VARIANTS
                )
            if ok:
                variant = r
            else:
                why = r
        if why is not None:
            return _refused(self, x, why, mask, chunk_size, ckpt_chunk_size)
        ln = _ln_mode(x)
        if variant == "v2_fold" and mask_rows is not None:
            try:
                u = PF.transition(
                    x, _weights(self), residual=False, ln=ln, impl=t_impl, mask=mask_rows, variants=TRANSITION_VARIANTS
                )
            except PF.Unsupported as e:
                return _refused(
                    self,
                    x,
                    e.reason if e.reason.startswith("no-cell:") else "update:" + e.reason,
                    mask,
                    chunk_size,
                    ckpt_chunk_size,
                )
        else:
            x_ln = self.layer_norm(x).to(torch.bfloat16).contiguous() if ln == "stock" else None
            xin = (
                x
                if x.dtype == torch.bfloat16 and x.stride(-1) == 1
                else (x.contiguous() if x.dtype == torch.bfloat16 else x)
            )
            try:
                u = PF.transition(
                    xin, _weights(self), residual=False, ln=ln, x_ln=x_ln, impl=t_impl, variants=TRANSITION_VARIANTS
                )
            except PF.Unsupported as e:
                return _refused(
                    self,
                    x,
                    e.reason if e.reason.startswith("no-cell:") else "update:" + e.reason,
                    mask,
                    chunk_size,
                    ckpt_chunk_size,
                )
            if mask is not None:
                u = u * mask.unsqueeze(-1).to(u.dtype)  # Mask the update as upstream does.
        _count("pair_transition", True)
        STATE.setdefault("variants", {})
        STATE.setdefault("roles", {})
        STATE.setdefault("fold", {"inplace": 0, "update": 0})
        STATE["variants"][variant] = STATE["variants"].get(variant, 0) + 1
        role = f"pair:c{int(x.shape[-1])}"
        STATE["roles"][role] = STATE["roles"].get(role, 0) + 1
        STATE["fold"]["update"] += 1
        if "pair_transition" not in STATE["first"]:
            STATE["first"]["pair_transition"] = (
                f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}:ln={ln}:{variant}"
            )
            _log(
                f"pair_transition: first call handled, x={tuple(x.shape)} {x.dtype} ln={ln} variant={variant} (fused "
                f"transition, the {self.n}*{self.c_in} hidden layer is not written to HBM)"
            )
        return u if u.dtype == x.dtype or torch.is_autocast_enabled() else u.to(x.dtype)

    def _refused(tr, x, why, mask, chunk_size, ckpt_chunk_size):
        _count("pair_transition", False, why, C=int(x.shape[-1]))
        _strict_refusal("pair_transition", why, x.shape[-1], x.shape[-2])
        _log_once(
            "tr_fb:" + why,
            f"pair_transition: x={tuple(x.shape)} {x.dtype} not supported, falling back to the original "
            f"transition (fallback:{why})",
        )
        return _inner_fwd(tr, x, mask=mask, chunk_size=chunk_size, ckpt_chunk_size=ckpt_chunk_size)

    SwiGLUTransition.forward = forward


def install(environ=None) -> dict:
    """Install the optimizations requested by the environment on PairBlock, once.

    Raises on an invalid setting.
    """
    environ = os.environ if environ is None else environ
    if STATE["installed"]:
        return STATE
    levers = levers_requested(environ)
    if not levers:
        return STATE
    STATE["impl"] = (environ.get(ENV_IMPL) or "fpf").strip()
    if STATE["impl"] not in ("fpf", "lnl", "torch"):
        raise ValueError(f"invalid {ENV_IMPL}={STATE['impl']!r}, expected one of fpf|lnl|torch")
    STATE["core"] = (environ.get(ENV_CORE) or "flash_triattn").strip()
    if STATE["core"] not in ("flash_triattn", "k2b") and not (
        STATE["core"] == "provider" or STATE["core"].startswith("provider:")
    ):
        raise ValueError(
            f"invalid {ENV_CORE}={STATE['core']!r}, expected one of flash_triattn, k2b, provider or provider:<name>"
        )
    STATE["ln"] = (environ.get(ENV_LN) or "fused").strip()
    if STATE["ln"] not in ("fused", "stock"):
        raise ValueError(f"invalid {ENV_LN}={STATE['ln']!r}, expected one of fused|stock")
    STATE["strict"] = environ.get(ENV_STRICT, "").strip() == "1"
    from openfold3.core.model.latent.base_blocks import PairBlock
    from openfold3.core.model.layers.triangular_attention import TriangleAttention
    from openfold3.core.model.layers.triangular_multiplicative_update import (
        TriangleMultiplicationOutgoing,
        TriangleMultiplicationIncoming,
    )
    from openfold3.core.model.layers.transition import SwiGLUTransition

    if "trimul_v4" in levers:
        _install_trimul_v4(PairBlock, (TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming))
    if "triatt_block" in levers:
        _install_triatt_block(PairBlock, TriangleAttention)
    if "pair_transition" in levers:
        _install_pair_transition(PairBlock, SwiGLUTransition)
    STATE["installed"] = True
    STATE["levers"] = levers
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed levers={','.join(levers)} impl={STATE['impl']} core={STATE['core']} ln={STATE['ln']} "
            f"strict={int(STATE['strict'])} (applies to all PairBlock instances: trunk, MSA-module, template and "
            "confidence pair stacks. Unsupported shapes use this mode's standard code paths.)"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(*census_lines()))
    return STATE
