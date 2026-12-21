"""Patch OpenFold3's PairBlock so its pair operations run on opt_core's fused kernels.

This module restates the steps of `openfold3.core.model.latent.base_blocks.PairBlock.forward`:
TriMul out and in, triangle attention start and end, then the pair transition, each a
residual update.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
from typing import Any, Dict, Optional

PREFIX = "[openfold3-opt/pairfused]"
LEVER_NAMES = ("trimul_v4", "triatt_block", "pair_transition")
ENV_LEVERS = "OPENFOLD3_OPT_PAIR"
ENV_IMPL = "OPENFOLD3_OPT_PAIR_IMPL"
ENV_LN = "OPENFOLD3_OPT_PAIR_LN"
ENV_CORE = "OPENFOLD3_OPT_PAIR_CORE"
ENV_STRICT = "OPENFOLD3_OPT_PAIR_STRICT"
ENV_TRIMUL_PROVIDER = "OPENFOLD3_OPT_TRIMUL_PROVIDER"
ENV_TRIMUL_WORD = "OPENFOLD3_OPT_TRIMUL_WORD"
ENV_TRIMUL_TIER = "OPENFOLD3_OPT_TRIMUL_TIER"


def trimul_weights(mod) -> dict:
    """Return a TriangleMultiplicativeUpdate's tensors keyed by opt_core's TriMul weight names."""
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


TRUNK_C = 128  # c_z for the trunk, MSA module and confidence pair stacks. Templates use 64.

TRUNK_H, TRUNK_D, TRUNK_N = 4, 32, 4  # Trunk triangle attention heads, head dim, and transition expansion.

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
    "first": {},
    "cells": {},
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


def _safe_fields(name: str) -> str:
    """Return summary fields if this optimization uses opt_core's safe default settings."""
    v = STATE["cells"].get(name) or {}
    return f" cells={v['cells']} settings={v['settings']}" if v.get("cells") == "safe" else ""


def census_lines() -> list:
    lines = []
    for name in LEVER_NAMES:
        if name not in STATE["levers"]:
            continue
        c = STATE["counts"][name]
        rs = STATE["reasons"][name]
        extra = " ".join(f"fallback:{k}={v}" for k, v in sorted(rs.items()))
        first = STATE["first"].get(name)
        lines.append(
            f"{PREFIX} LEVER name={name} state=on served={c['served']} fallback={c['fallback']}"
            + (f" {extra}" if extra else "")
            + (
                f" impl={STATE['impl']} core={STATE['core']}" + _residual_fields()
                if name == "triatt_block"
                else f" impl={STATE['impl']}" + _transition_fields()
                if name == "pair_transition"
                else " impl=fpf_trimul_v4.generic"
            )
            + (f" first={first}" if first else "")
            + _safe_fields(name)
        )
        if name == "triatt_block" and STATE.get("provider") is not None:
            lines.append(f"{PREFIX} LEVER name=triatt_provider state=on {STATE['provider'].fields()}")
        if name == "trimul_v4" and STATE.get("trimul_provider") is not None:
            lines.append(f"{PREFIX} LEVER name=trimul_provider state=on {STATE['trimul_provider'].fields()}")
    return lines


def _residual_fields() -> str:
    """Format triangle attention call counts by where the residual was added."""
    r = STATE.get("residual", {"epilogue": 0, "add": 0})
    return f" residual=epilogue:{r['epilogue']},add:{r['add']}"


def _transition_fields() -> str:
    variants = ",".join(f"{k}:{v}" for k, v in sorted(STATE.get("variants", {}).items())) or "none"
    roles = ",".join(f"{k}:{v}" for k, v in sorted(STATE.get("roles", {}).items())) or "none"
    fold = STATE.get("fold", {"inplace": 0, "update": 0})
    return f" variants={variants} roles={roles} fold=inplace:{fold['inplace']},update:{fold['update']}"


def trunk_cells(lever: str, impl: str) -> list:
    """Return the pair_fused kernel entries that the trunk pair stack needs."""
    if lever == "triatt_block":
        return {
            "fpf": [("fpf", "prologue", (TRUNK_C, TRUNK_H, TRUNK_D)), ("fpf", "epilogue", (TRUNK_C, TRUNK_H, TRUNK_D))],
            "lnl": [("lnl", "ln_linear", (TRUNK_C,)), ("lnl", "gate_transpose", (TRUNK_H * TRUNK_D,))],
        }.get(impl, [])
    if lever == "pair_transition":
        return {
            "fpf": [("fpf", "transition", (TRUNK_C, TRUNK_N * TRUNK_C))],
            "lnl": [("lnl", "fused_transition", (TRUNK_C, TRUNK_N * TRUNK_C))],
        }.get(impl, [])
    return []


def _shape_word(lever: str) -> str:
    return {
        "triatt_block": f"c_z={TRUNK_C},H={TRUNK_H}",
        "pair_transition": f"c_z={TRUNK_C},n={TRUNK_N}",
        "trimul_v4": f"trimul_v4:c_z={TRUNK_C}",
    }[lever]


def trimul_verdict(stack, environ=None) -> dict:
    """Look up the fpf_trimul_v4 configuration for a (compute capability, Triton version) pair."""
    from opt_core.kernels import safe_settings as _ss

    cc, mm = stack
    from opt_core.kernels.fpf_trimul_v4 import table as _v4table

    try:
        tab = _v4table.load_table()
    except (OSError, ValueError):
        tab = {}
    for key, _kind in _v4table.candidate_keys(cc, mm):
        row = tab.get(key)
        if isinstance(row, dict) and "k1" in row and _v4table.admitted(row):
            return {"served": True, "cells": key, "settings": None, "reason": ""}
    if _ss.safe_row("pair_fused:trimul", cc) is not None:
        return {"served": True, "cells": "safe", "settings": "safe:no_cell:cc" + str(cc).replace(".", ""), "reason": ""}
    return {"served": False, "cells": None, "settings": None, "reason": f"no-cell:fpf_trimul_v4:{cc}|{mm}"}


def preflight(levers, impl: str, *, device=None, stack=None, environ=None) -> dict:
    """Look up each optimization's kernel configuration for the trunk pair stack."""
    from opt_core.attn import pair_fused as PF

    if stack is None:
        import torch

        if not torch.cuda.is_available():
            return {}
        device = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        stack = PF._stack(device)
    out = {}
    for lever in levers:
        if lever == "trimul_v4":
            out[lever] = trimul_verdict(stack, environ)
            continue
        ds = PF.preflight(trunk_cells(lever, impl), device, stack=stack)
        refused = [d for d in ds if not d.served]
        if refused:
            out[lever] = {"served": False, "cells": None, "settings": None, "reason": refused[0].reason}
            continue
        safe = [d for d in ds if d.safe]
        keys = "+".join(sorted({d.served_by for d in ds})) if ds else None
        out[lever] = {
            "served": True,
            "cells": "safe" if safe else keys,
            "settings": safe[0].word(_shape_word(lever)) if safe else None,
            "reason": "",
        }
    return out


# Fallback reasons that are expected on the trunk shape and never raise in strict mode.
STRICT_EXEMPT = ("n<", "N<", "chunk", "training", "no-cell:", "cell:")


def _strict_refusal(lever: str, reason: str, C: int, N: int) -> None:
    """Raise in strict mode when a trunk-shape call falls back for an unexpected reason."""
    if STATE["strict"] and C == TRUNK_C and not reason.startswith(STRICT_EXEMPT):
        raise RuntimeError(
            f"{PREFIX} {lever}: trunk input not supported by the fused kernel (c_z={C}, N={N}): {reason}. Cannot fall "
            f"back because {ENV_STRICT}=1."
        )


def _flat(z, pair_mask):
    """Flatten z to [B, N, N, C] and the pair mask to [B, N, N].

    Also returns z's leading dimensions and a fallback reason, if any.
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

    route("fpf_trimul_v4")  # Use opt_core's bundled fpf_trimul_v4 kernel.
    from opt_core.kernels.fpf_trimul_v4 import generic as G
    from .. import pair_sums
    import torch

    _inner = PairBlock.tri_mul_out_in  # Existing TriMul implementation, used as the fallback.
    router = None
    from .. import of3_trimul

    if of3_trimul.requested():  # Let opt_core's TriMul dispatcher pick the kernel per call.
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
            w = G.pack_weights(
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
            mod._of3v2_trimul_w = w
        return w

    def tri_mul_out_in(
        self,
        z,
        pair_mask,
        inplace_safe,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        wide=None,
        float16=False,
    ):
        mods = (self.tri_mul_out, self.tri_mul_in)
        why = None
        if self.training:
            why = "training"
        elif not all(type(m) in TMU for m in mods):
            why = "module:" + type(mods[0]).__name__
        elif float16:  # Only the v4 kernel supports float16 inputs.
            if (router is None or router.by_tier) and G.supported(
                z, pair_mask, weights=_weights(mods[0]), float16=True
            )[0]:
                try:
                    for mod, outgoing in zip(mods, (True, False)):
                        z = G.trimul_packed(
                            z, pair_mask, outgoing=outgoing, weights=_weights(mod), residual=True, float16=True
                        )
                except G.TrimulUnsupported:  # The caller's z is left unmodified.
                    return None
                _count("trimul_v4", True)
                return z
        elif z.dim() < 3:
            why = f"rank{z.dim()}"
        else:
            z4, m3, lead, why = _flat(z, pair_mask)
            C = z.shape[-1]
            N = z.shape[-2]
            kit_why = None  # Reason the v4 kernel can't run this call. The dispatcher may still handle it.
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
        if float16:
            return None
        if why is not None:
            _count("trimul_v4", False, why)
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
        m = m3 if m3 is None or m3.dtype == z4.dtype else m3.to(z4.dtype)  # [B, N, N] mask, 1 = keep, in z's dtype.
        summed = lambda out: out if wide is None else wide.add_(out)
        if router is None:
            for mod, outgoing in ((self.tri_mul_out, True), (self.tri_mul_in, False)):
                # Skip upstream's dropout, which is a no-op at inference.
                z4 = summed(
                    G.trimul_packed(z4.to(z.dtype), m, outgoing=outgoing, weights=_weights(mod), residual=wide is None)
                )
        else:  # Let opt_core's dispatcher pick a kernel per module and direction.
            dm = ((self.tri_mul_out, "outgoing"), (self.tri_mul_in, "incoming"))
            plans = [router.plan(mod, z4, m, direction, kit_why) for mod, direction in dm]
            on_line = [p for p in plans if p.kind == "line"]
            if on_line:  # If either direction gets no kernel, run both with the existing implementation.
                why = on_line[0].reason or "line"
                router.count_line(why)
                _count("trimul_v4", False, why)
                _strict_refusal("trimul_v4", why, z.shape[-1], z.shape[-2])
                _log_once(
                    "tm_fb:" + why,
                    f"trimul_v4: falling back to this mode's standard TriMul for z={tuple(z.shape)} {z.dtype} "
                    f"(fallback:{why}, trimul_provider word={router.word})",
                )
                if wide is not None:  # Add only the updates, so that the sum isn't rounded to bfloat16.
                    flags = inplace_safe, use_cueq_triangle_kernels, use_triton_triangle_kernels
                    for mod in mods:
                        wide.add_(mod(wide.to(z.dtype), pair_mask, *flags))
                    return wide
                return _inner(
                    self,
                    z,
                    pair_mask,
                    inplace_safe,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_triton_triangle_kernels=use_triton_triangle_kernels,
                )
            for (mod, direction), plan in zip(dm, plans):
                zin = z4.to(z.dtype)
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
                    out = router.serve_row(plan, mod, zin, m, direction, ref_fn=ref_fn, residual=wide is None)
                    if out is not None:
                        break
                    # The kernel failed at call time: ask for the next one.
                    plan = router.plan(mod, zin, m, direction, kit_why)
                if out is None:  # No kernel left: run the existing implementation on the unmodified z.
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
                z4 = out = summed(out)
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

    PairBlock.tri_mul_out_in = pair_sums.in_bfloat16(tri_mul_out_in)


def _ln_mode(z) -> str:
    """Return the LayerNorm mode: upstream's module or fused into the kernel."""
    return "stock" if STATE["ln"] == "stock" else "fused"


def _install_triatt_block(PairBlock, TriangleAttention):
    from opt_core.attn import pair_fused as PF
    from .. import pair_sums
    import torch

    _inner = PairBlock.tri_att_start_end
    impl = STATE["impl"]
    core = STATE["core"]
    # The `provider` setting selects opt_core's triangle attention dispatcher.
    if isinstance(core, str) and core.startswith("provider"):
        from .. import of3_triattn

        core = of3_triattn.pair_core(core)
        STATE["provider"] = core
    STATE.setdefault("residual", {"epilogue": 0, "add": 0})

    def _weights(att):
        W = getattr(att, "_of3v2_triatt_w", None)
        if W is None:
            mha = att.mha
            # These layers are packed without biases, so check that they have none.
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
        """Return contiguous bf16 LayerNorm output, transposing z first for ending-node attention."""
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
        wide=None,
        float16=False,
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
        elif float16:
            how = dict(impl=impl, core=core, ln=_ln_mode(z), residual=True, float16=True)
            if all(
                PF.supported_triattn(z, _weights(a), pair_mask, ending=e, **how)[0] for a, e in zip(atts, (False, True))
            ):
                for a, e in zip(atts, (False, True)):
                    PF.tri_attn_block(z, _weights(a), pair_mask, ending=e, **how)
                STATE["residual"]["epilogue"] += 1
                _count("triatt_block", True)
                return z
        elif z.dim() < 3:
            why = f"rank{z.dim()}"
        else:
            z4, m3, lead, why = _flat(z, pair_mask)
            ln = _ln_mode(z)
            # An in-place residual add is unsafe for TemplatePairBlock, where z may be aliased.
            residual = (
                not why
                and wide is None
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
        if float16:
            return None
        if why is not None:
            _count("triatt_block", False, why)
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
            z4 = z4.to(z.dtype)
            x_ln = _x_ln(a, z4, ending) if ln == "stock" else None
            if residual:
                PF.tri_attn_block(
                    z4, _weights(a), m3, ending=ending, residual=True, impl=impl, core=core, ln=ln, x_ln=x_ln
                )
            else:
                u = PF.tri_attn_block(
                    z4, _weights(a), m3, ending=ending, residual=False, impl=impl, core=core, ln=ln, x_ln=x_ln
                )
                z4 = z4 + u if wide is None else wide.add_(u)
                del u
        STATE["residual"]["epilogue" if residual else "add"] += 1
        z = z4.reshape(*lead, *z4.shape[-3:])
        _count("triatt_block", True)
        if "triatt_block" not in STATE["first"]:
            STATE["first"]["triatt_block"] = (
                f"{tuple(z.shape)}:{str(z.dtype).replace('torch.', '')}:ln={ln}:residual="
                f"{'epilogue' if residual else 'add'}"
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"triatt_block: first call handled, z={tuple(z.shape)} {z.dtype} impl={impl} core={core} ln={ln} "
                    f"residual={'epilogue' if residual else 'add'} (ending node read without a transpose copy)"
                )
        return z

    PairBlock.tri_att_start_end = pair_sums.in_bfloat16(tri_att_start_end)


TRANSITION_VARIANTS = ("v2_fold", "v1")  # Transition kernel variants in order of preference.
ROLE_ATTR = "_of3v2_role"


def _role_from_path(path: str, coarse: str) -> str:
    p = path.lower()
    if coarse in ("msa", "template"):
        return coarse
    if "template" in p:
        return "template"
    if "msa" in p:
        return "msa_pair"
    if "head" in p or "confidence" in p:
        return "confidence"
    return "pairformer"


def tag_transition_roles(model) -> int:
    """Tag each PairBlock and MSABlock transition with a role from its module path.

    Returns the number of instances retagged.
    """
    from openfold3.core.model.latent.base_blocks import PairBlock, MSABlock
    from openfold3.core.model.layers.transition import SwiGLUTransition

    n = 0
    for path, m in model.named_modules():
        for cls, attr, coarse in ((PairBlock, "pair_transition", "pair"), (MSABlock, "msa_transition", "msa")):
            if isinstance(m, cls):
                tr = getattr(m, attr, None)
                if isinstance(tr, SwiGLUTransition):
                    role = _role_from_path(path + "." + attr, getattr(tr, ROLE_ATTR, None) or coarse)
                    if getattr(tr, ROLE_ATTR, None) != role:
                        setattr(tr, ROLE_ATTR, role)
                        n += 1
    return n


def _install_pair_transition(PairBlock, SwiGLUTransition):
    """Run the PairBlock and MSABlock SwiGLU transitions on opt_core's fused kernel."""
    from opt_core.attn import pair_fused as PF
    from .. import pair_sums
    import inspect
    import torch
    from openfold3.core.model.latent.base_blocks import MSABlock

    _inner_fwd = SwiGLUTransition.forward
    _inner_pb_init_done = getattr(PairBlock, "_of3v2_tagging", False)
    t_impl = STATE["impl"] if STATE["impl"] in ("fpf", "lnl") else "fpf"
    STATE.setdefault("roles", {})
    STATE.setdefault("variants", {})
    STATE.setdefault("fold", {"inplace": 0, "update": 0})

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

    def _tag(tr, role):
        if isinstance(tr, SwiGLUTransition) and getattr(tr, ROLE_ATTR, None) is None:
            setattr(tr, ROLE_ATTR, role)

    def _served(tr, x, fold, variant):
        role = "%s:c%d" % (getattr(tr, ROLE_ATTR, "?"), x.shape[-1])
        with _LOCK:
            STATE["roles"][role] = STATE["roles"].get(role, 0) + 1
            STATE["variants"][variant] = STATE["variants"].get(variant, 0) + 1
            STATE["fold"][fold] += 1
        _count("pair_transition", True)
        if "pair_transition" not in STATE["first"]:
            STATE["first"]["pair_transition"] = (
                f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}:ln={_ln_mode(x)}:{fold}"
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"pair_transition: first call handled, x={tuple(x.shape)} {x.dtype} role={role} fold={fold} "
                    f"(fused transition, the {tr.n}*{tr.c_in} hidden layer is not written to HBM)"
                )

    def _refused(tr, x, why, mask, chunk_size, ckpt_chunk_size):
        _count("pair_transition", False, why)
        _strict_refusal("pair_transition", why, x.shape[-1], x.shape[-2])
        _log_once(
            "tr_fb:" + why,
            f"pair_transition: x={tuple(x.shape)} {x.dtype} not supported, falling back to the original "
            f"transition (fallback:{why})",
        )
        return _inner_fwd(tr, x, mask=mask, chunk_size=chunk_size, ckpt_chunk_size=ckpt_chunk_size)

    def _plan(tr, x, mask, residual):
        """Return (variant, "") for the kernel variant to use, or (None, reason)."""
        if residual and torch.is_grad_enabled():
            return None, "grad"
        if not (torch.is_tensor(x) and x.is_cuda):
            return None, "device"
        if x.dim() < 2:
            return None, "rank"
        ln = _ln_mode(x)
        ok, word = PF.transition_plan_words(
            x, _weights(tr), impl=t_impl, ln=ln, residual=residual, mask=mask, variants=TRANSITION_VARIANTS
        )
        # If the kernel can't fuse this mask, plan without it and apply it in torch.
        if not ok and mask is not None and word.startswith("mask"):
            ok, word = PF.transition_plan_words(
                x, _weights(tr), impl=t_impl, ln=ln, residual=False, mask=None, variants=TRANSITION_VARIANTS
            )
            return (word if ok else None), (word if not ok else "")
        return (word if ok else None), ("" if ok else word)

    if not _inner_pb_init_done:
        for cls, attr, coarse in ((PairBlock, "pair_transition", "pair"), (MSABlock, "msa_transition", "msa")):
            init0 = cls.__init__

            def __init__(self, *a, __init0=init0, __attr=attr, __coarse=coarse, **k):
                __init0(self, *a, **k)
                _tag(
                    getattr(self, __attr, None),
                    "template" if (__coarse == "pair" and type(self).__name__.startswith("Template")) else __coarse,
                )

            __init__.__wrapped__ = init0
            cls.__init__ = __init__

    _pb_forward = PairBlock.forward
    _pb_sig = inspect.signature(_pb_forward)

    def pb_forward(self, z, *a, **k):
        tr = self.pair_transition
        _tag(tr, "template" if type(self).__name__.startswith("Template") else "pair")
        wide = pair_sums.widened(z)
        if self.training or not (
            isinstance(tr, SwiGLUTransition)
            and torch.is_tensor(z)
            and z.is_cuda
            and (wide or z.dtype == torch.bfloat16)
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
                return _pb_forward(self, z, *a, **k)  # Fall back if the mask doesn't broadcast to z.shape[:-1].
        if not wide and _plan(tr, z, pair_trans_mask, True)[0] != "v2_fold":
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
        if wide:
            how = dict(
                impl=t_impl,
                ln=_ln_mode(z),
                residual=True,
                mask=pair_trans_mask,
                variants=TRANSITION_VARIANTS,
                float16=True,
            )
            if z.dtype == torch.float16:
                try:
                    PF.transition(z, _weights(tr), out=z, **how)
                    _served(tr, z, "inplace", "v2_fold")
                    return z
                except PF.Unsupported:
                    pass
            return z.add_(tr(z.bfloat16(), mask=pair_trans_mask, chunk_size=kw.get("chunk_size")))
        try:
            z.view(-1, z.shape[-1])
        except RuntimeError:  # If z can't be viewed as [M, C], use upstream's residual add.
            from openfold3.core.utils.tensor_utils import add

            return add(z, tr(z, mask=pair_trans_mask, chunk_size=kw.get("chunk_size")), inplace=True)
        try:
            PF.transition(
                z,
                _weights(tr),
                residual=True,
                ln=_ln_mode(z),
                impl=t_impl,
                mask=pair_trans_mask,
                out=z,
                variants=TRANSITION_VARIANTS,
            )
        except PF.Unsupported as e:
            from openfold3.core.utils.tensor_utils import add

            why = e.reason if e.reason.startswith("no-cell:") else "fold:" + e.reason
            _count("pair_transition", False, why)
            _strict_refusal("pair_transition", why, z.shape[-1], z.shape[-2])
            _log_once(
                "tr_fb:" + why,
                f"pair_transition: z={tuple(z.shape)} {z.dtype} not supported, falling back to the original "
                f"transition and residual add (fallback:{why})",
            )
            return add(
                z,
                _inner_fwd(
                    tr, z, mask=pair_mask if kw.get("_mask_trans", True) else None, chunk_size=kw.get("chunk_size")
                ),
                inplace=True,
            )
        _served(tr, z, "inplace", "v2_fold")
        return z

    if not _inner_pb_init_done:
        PairBlock.forward = pb_forward
        PairBlock._of3v2_tagging = True

    # Patched transition forward for callers that add the update themselves.
    def forward(self, x, mask=None, chunk_size=None, ckpt_chunk_size=None):
        if getattr(self, ROLE_ATTR, None) is None or not torch.is_tensor(x) or x.dim() < 2:
            return _inner_fwd(self, x, mask=mask, chunk_size=chunk_size, ckpt_chunk_size=ckpt_chunk_size)
        if self.training:
            return _refused(self, x, "training", mask, chunk_size, ckpt_chunk_size)
        if ckpt_chunk_size is not None:
            return _refused(self, x, "ckpt_chunk", mask, chunk_size, ckpt_chunk_size)
        mask_rows = mask
        if mask is not None and tuple(mask.shape) != tuple(x.shape[:-1]):
            try:
                mask_rows = mask.expand(tuple(x.shape[:-1]))
            except RuntimeError:
                return _refused(self, x, "mask-shape", mask, chunk_size, ckpt_chunk_size)
        variant, why = _plan(self, x, mask_rows, False)
        if variant is None:
            return _refused(self, x, why, mask, chunk_size, ckpt_chunk_size)
        ln = _ln_mode(x)
        if variant == "v2_fold":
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
            _served(self, x, "update", "v2_fold")
            return u if u.dtype == x.dtype or torch.is_autocast_enabled() else u.to(x.dtype)
        x_ln = self.layer_norm(x).to(torch.bfloat16).contiguous() if ln == "stock" else None
        xin = (
            x
            if x.dtype == torch.bfloat16 and x.stride(-1) == 1
            else (x.contiguous() if x.dtype == torch.bfloat16 else x)
        )
        u = PF.transition(
            xin, _weights(self), residual=False, ln=ln, x_ln=x_ln, impl=t_impl, variants=TRANSITION_VARIANTS
        )
        if mask is not None:
            u = u * mask.unsqueeze(-1).to(u.dtype)  # Apply the mask as upstream does.
        _served(self, x, "update", variant)
        return u if u.dtype == x.dtype or torch.is_autocast_enabled() else u.to(x.dtype)

    SwiGLUTransition.forward = forward

    _arm_model_walk()


_WALK = {"armed": False, "done": False}


def _arm_model_walk():
    """Wrap OpenFold3.__init__ once to tag transitions by role after construction."""
    if _WALK["armed"]:
        return
    _WALK["armed"] = True
    modname, clsname = "openfold3.projects.of3_all_atom.model", "OpenFold3"

    def arm(module):
        cls = getattr(module, clsname, None)
        if cls is None:
            return
        init0 = cls.__init__

        def __init__(self, *a, **k):
            init0(self, *a, **k)
            if not _WALK["done"]:
                _WALK["done"] = True
                n = tag_transition_roles(self)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log(f"pair_transition: {n} transition instances tagged by role from the model's module paths")

        __init__.__wrapped__ = init0
        cls.__init__ = __init__

    mod = sys.modules.get(modname)
    if mod is not None:
        arm(mod)
        return
    import importlib.abc
    import importlib.util

    class _RoleWalkFinder(importlib.abc.MetaPathFinder):  # Removes itself once the model module is imported.
        def find_spec(self, fullname, path=None, target=None):
            if fullname != modname:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            real_exec = spec.loader.exec_module

            def exec_module(module, _real=real_exec):
                _real(module)
                arm(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _RoleWalkFinder())


def install(environ=None) -> dict:
    """Install the requested optimizations if not already installed."""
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
    verdicts = preflight(levers, STATE["impl"], environ=environ)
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
    if {"trimul_v4", "triatt_block", "pair_transition"} <= set(levers):
        from .. import pair_sums

        pair_sums.install()
    STATE["installed"] = True
    STATE["levers"] = levers
    STATE["cells"] = {
        l: {"cells": v["cells"], "settings": v["settings"]} for l, v in verdicts.items() if v.get("served")
    }
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed levers={','.join(levers)} impl={STATE['impl']} core={STATE['core']} ln={STATE['ln']} "
            f"strict={int(STATE['strict'])} (applies to all PairBlock instances: trunk, MSA-module, template and "
            "confidence pair stacks. Unsupported shapes use this mode's standard code paths.)"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(*census_lines()))
    return STATE
