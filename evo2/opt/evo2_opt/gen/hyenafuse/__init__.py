# Restates code from vortex's model.py and engine.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): sequential_forward calls this kit's
# fused kernel.
"""Fused Triton kernel for the per-token Hyena state update in Evo 2 cached generation.

Replaces each hyena block's `sequential_forward` with one kernel launch per decode step. To match
upstream bit for bit, the kernel spells out upstream's arithmetic (fp32 FIR/IIR math with separately
rounded products and sums, bf16 gate products, ATen's reduction order for `torch.sum` over the
taps; kernel.py docstring).
"""

import time

import torch

from evo2_opt import is_verbose

TAG = "[evo2-gen hyenafuse]"
LEVER = "hyenafuse"
NUMERICS_CLASS = "exact"

__all__ = [
    "arm", "install", "disarm", "uninstall", "selftest_against_stock", "Handle", "HyenaFuseRefused", "TAG",
    "LEVER", "NUMERICS_CLASS",
]


class HyenaFuseRefused(RuntimeError):
    """Raised when the fused decode step can't be used for a model or input."""


def _lanes(n):
    p = 1
    while p * 2 <= n:
        p *= 2
    return min(p, 32)


def _say(msg, always=False):
    if always or is_verbose():
        print(f"{TAG} {msg}", flush=True)


def _core(model):
    """Return the StripedHyena module of an `Evo2` wrapper, or the module itself."""
    m = getattr(model, "model", model)
    if not hasattr(m, "blocks"):
        raise HyenaFuseRefused(f"expected an Evo2 or vortex StripedHyena instance, got {type(m).__name__}")
    return m


class _BlockCtx:
    """Per-block constants and state buffers for the fused step."""

    def __init__(self, filt, kind, block_c, num_warps):
        from vortex.model.utils import column_split, interleave

        self.filt = filt
        self.kind = kind
        self.layer_idx = filt.layer_idx
        self.block_c = block_c
        self.num_warps = num_warps
        H = filt.hidden_size
        self.H = H
        dev = filt.short_filter_weight.device
        self.device = dev
        # Find the x2, x1 and v channels by applying upstream's interleave and split to indices.
        idx = torch.arange(3 * H, device=dev, dtype=torch.int64)[None]
        if filt.config.interleave:
            idx = interleave(idx)
        if filt.column_split_hyena:
            x2, x1, v = column_split(idx, filt.num_attention_heads, filt.hidden_size_per_attention_head)
        else:
            x2, x1, v = idx.split([H, H, H], dim=1)
        if filt.hyena_flip_x1x2:
            x1, x2 = x2, x1
        self.map = torch.stack([x2[0], x1[0], v[0]]).to(torch.int32).contiguous()
        assert sorted(self.map.flatten().tolist()) == list(range(3 * H)), (
            "The map of projection rows is not a permutation"
        )
        # Outer short FIR taps in fp32, shape [3H, 3].
        self.ws = filt.short_filter_weight.detach().squeeze().to(torch.float32).contiguous()
        assert self.ws.shape == (3 * H, 3)
        if kind in ("hcs", "hcm"):
            self.mode = 0
            n_filter = filt.fir_inner_filter_length
            self.ni = n_filter - 1
            h = filt.h.detach()[:, 0, :].to(torch.float32)  # [G, N]
            flip = n_filter >= 128  # Upstream flips the filter and gates the bias for lengths >= 128.
            self.gated_bias = bool(flip)
            self.wi = (h.flip(-1) if flip else h).contiguous()
            self.G = self.wi.shape[0]
            self.cpg = H // self.G
            self.bi = filt.D.detach().to(torch.float32).contiguous() if self.gated_bias else self.ws
            self.po = self.re = self.ws
            self.dd = filt.short_filter_weight
        else:
            self.mode = 1
            self.ni = filt.state_size
            self.gated_bias = False
            # Same as upstream: poles = exp(log_poles)[..., 0].
            self.po = torch.exp(filt.log_poles.detach())[..., 0].contiguous()
            self.re = filt.residues.detach().contiguous()
            assert self.po.dtype == torch.float32 and self.re.dtype == torch.float32
            assert self.po.shape == (H, self.ni) and self.re.shape == (H, self.ni)
            self.dd = filt.D.detach().contiguous()
            self.wi = self.bi = self.ws
            self.G, self.cpg = 1, H
        self.L = _lanes(self.ni)
        assert self.ni <= 4 * self.L, f"Inner state size {self.ni} is too large"
        # Current and next state buffers, swapped after each step.
        self.ss = self.si = self.ss_alt = self.si_alt = None

    def launch(self, u2, ss, ss_out, inner, inner_out, y):
        """Run one fused decode step.

        Shapes: u2 [B, 3H], y [B, H]. In and out state buffers must not alias and must share strides.
        """
        from .kernel import _hyena_decode_step

        B = u2.shape[0]
        grid = (triton_cdiv(self.H, self.block_c), B)
        assert ss.stride() == ss_out.stride() and inner.stride() == inner_out.stride()
        assert ss.data_ptr() != ss_out.data_ptr() and inner.data_ptr() != inner_out.data_ptr()
        dummy = self.ws
        si, sio = (inner, inner_out) if self.mode == 0 else (dummy, dummy)
        sr, sro = (inner, inner_out) if self.mode == 1 else (dummy, dummy)
        st3 = (inner.stride(0), inner.stride(1), inner.stride(2))
        with torch.cuda.device(u2.device):
            _hyena_decode_step[grid](
                u2, u2.stride(0), u2.stride(1),
                self.map, self.ws,
                ss, ss_out, ss.stride(0), ss.stride(1), ss.stride(2),
                self.wi, self.bi,
                si, sio, *(st3 if self.mode == 0 else (0, 0, 0)),
                self.po, self.re, self.dd,
                sr, sro, *(st3 if self.mode == 1 else (0, 0, 0)),
                y, y.stride(0), y.stride(1),
                self.H, self.cpg,
                MODE=self.mode,
                NI=self.ni,
                L=self.L,
                GATED_BIAS=self.gated_bias,
                BLOCK_C=self.block_c,
                num_warps=self.num_warps,
                enable_fp_fusion=False,
            )


def triton_cdiv(a, b):
    return (a + b - 1) // b


def _kind_of(core, block_idx):
    cfg = core.config
    if block_idx in cfg.hcs_layer_idxs:
        return "hcs"
    if block_idx in cfg.hcm_layer_idxs:
        return "hcm"
    if block_idx in cfg.hcl_layer_idxs:
        return "hcl"
    return None


def _refusals(core):
    """Return why the fused step is unsupported, or an empty list."""
    from vortex.model.model import HyenaCascade, ParallelGatedConvBlock

    cfg = core.config
    bad = []
    if not torch.cuda.is_available():
        bad.append("no CUDA device")
    if cfg.get("print_activations", False):
        bad.append("print_activations=True is not supported")
    if cfg.get("short_filter_bias", False):
        bad.append("short_filter_bias=True is not supported")
    if cfg.short_filter_length != 3:
        bad.append(f"short_filter_length={cfg.short_filter_length} (expected 3)")
    n_hyena = 0
    for i, blk in enumerate(core.blocks):
        kind = _kind_of(core, i)
        if kind is None:
            continue
        if not isinstance(blk, ParallelGatedConvBlock) or not isinstance(blk.filter, HyenaCascade):
            bad.append(
                f"block {i}: {type(blk).__name__}/{type(getattr(blk, 'filter', None)).__name__} is not "
                "the original Hyena block"
            )
            continue
        f = blk.filter
        n_hyena += 1
        if f.short_filter_weight.dtype != torch.bfloat16 or tuple(f.short_filter_weight.shape) != (
            3 * f.hidden_size,
            1,
            3,
        ):
            bad.append(
                f"block {i}: short_filter_weight {f.short_filter_weight.dtype} {tuple(f.short_filter_weight.shape)} "
                "(expected bf16 [3H,1,3])"
            )
        if f.short_filter_bias is not None:
            bad.append(f"block {i}: short_filter_bias is not supported")
        if kind in ("hcs", "hcm"):
            n = f.fir_inner_filter_length
            if n is None or n < 2 or n - 1 > 128:
                bad.append(f"block {i}: inner filter length {n} (expected 2 to 129)")
            elif f.h is None or f.h.dtype != torch.bfloat16 or f.h.dim() != 3 or f.h.shape[1:] != (1, n):
                bad.append(
                    f"block {i}: inner filter h {None if f.h is None else (f.h.dtype, tuple(f.h.shape))} "
                    f"(expected bf16 [G,1,{n}])"
                )
            elif f.hidden_size % f.h.shape[0]:
                bad.append(
                    f"block {i}: hidden size {f.hidden_size} is not a multiple of the {f.h.shape[0]} filter groups"
                )
            if (
                n is not None
                and n >= 128
                and (f.D is None or f.D.dtype != torch.bfloat16 or tuple(f.D.shape) != (f.hidden_size,))
            ):
                bad.append(
                    f"block {i}: gated bias D "
                    f"{None if f.D is None else (f.D.dtype, tuple(f.D.shape))} (expected bf16 [H])"
                )
            if n is not None and n < 128 and f.D is not None:
                bad.append(f"block {i}: a bias D is not supported with an inner filter of length {n}")
        else:
            if f.fir_inner_filter_length is not None:
                bad.append(f"block {i}: an HCL block must not set fir_inner_filter_length")
            s = f.state_size
            if s < 1 or s > 32 or (s & (s - 1)):
                bad.append(f"block {i}: state_size {s} (expected a power of two up to 32)")
            if f.log_poles.dtype != torch.float32 or tuple(f.log_poles.shape) != (f.hidden_size, s, 1):
                bad.append(
                    f"block {i}: log_poles {f.log_poles.dtype} {tuple(f.log_poles.shape)} (expected fp32 [H,{s},1])"
                )
            if f.residues.dtype != torch.float32 or tuple(f.residues.shape) != (f.hidden_size, s):
                bad.append(f"block {i}: residues {f.residues.dtype} {tuple(f.residues.shape)} (expected fp32 [H,{s}])")
            if f.D is None or f.D.dtype != torch.bfloat16 or tuple(f.D.shape) != (f.hidden_size,):
                bad.append(f"block {i}: D {None if f.D is None else (f.D.dtype, tuple(f.D.shape))} (expected bf16 [H])")
    if n_hyena == 0:
        bad.append("no Hyena blocks found")
    return bad


def selftest_against_stock(ctxs, trials=24, batch=1, seed=0, denormal_trials=4):
    """Compare the fused kernel bitwise with upstream's step on random inputs.

    Returns {"ok": bool, "cases": [...]}. Inputs at subnormal scale are counted separately and do
    not affect `ok`.
    """
    from vortex.model.cache import HyenaCascadeFIRInferenceParams, HyenaCascadeIIRInferenceParams
    from vortex.model.model import HyenaCascade

    seen, cases = set(), []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ctx in ctxs:
        key = (ctx.kind, ctx.H, ctx.ni, ctx.G, str(ctx.device))
        if key in seen:
            continue
        seen.add(key)
        f, dev, H = ctx.filt, ctx.device, ctx.H
        n_out = n_ss = n_in = 0
        d_out = d_ss = d_in = 0
        for t in range(trials + denormal_trials):
            denormal = t >= trials
            scale = 1e-39 if denormal else [1.0, 1e-3, 30.0][t % 3]
            u = (torch.randn(batch, 1, 3 * H, generator=g) * scale).to(dev, torch.bfloat16)
            ss0 = (torch.randn(batch, 3 * H, 2, generator=g) * scale).to(torch.bfloat16)
            if ctx.mode == 0:
                in0 = (torch.randn(batch, H, ctx.ni, generator=g) * scale).to(torch.bfloat16)
            else:
                in0 = (torch.randn(batch, H, ctx.ni, generator=g) * scale).to(torch.float32)
            if t % 4 == 1:
                ss0[..., 0] = 0.0
                in0[:, ::3] = -0.0
                u[..., ::5] = -0.0
            # FIR states are bf16 at the first decode step and fp32 afterward.
            as_prefill = t % 2 == 0
            if as_prefill:
                ss_stock = ss0.to(dev).transpose(1, 2).contiguous().transpose(1, 2)  # [B,3H,2] with time-major strides
                in_stock = in0.to(dev) if ctx.mode == 0 else in0.to(dev)
            else:
                ss_stock = ss0.to(dev, torch.float32).contiguous()
                in_stock = in0.to(dev, torch.float32).contiguous()
            if ctx.mode == 0:
                ip = HyenaCascadeFIRInferenceParams()
                ip.fir_state_dict[f.layer_idx] = ss_stock.clone()
                ip.fir_inner_state_dict[f.layer_idx] = in_stock.clone()
            else:
                ip = HyenaCascadeIIRInferenceParams()
                ip.fir_state_dict[f.layer_idx] = ss_stock.clone()
                ip.state_dict[f.layer_idx] = in_stock.clone()
            saved_dtype = f.data_dtype
            with torch.inference_mode():
                # Upstream's class method, which is never patched.
                y_ref, _ = HyenaCascade.sequential_forward(f, u.clone(), ip)
            f.data_dtype = saved_dtype
            ss_ref = ip.fir_state_dict[f.layer_idx]
            in_ref = ip.fir_inner_state_dict[f.layer_idx] if ctx.mode == 0 else ip.state_dict[f.layer_idx]
            ss_f = ss_stock.to(torch.float32).contiguous().clone()
            in_f = in_stock.to(torch.float32).contiguous().clone()
            ss_o, in_o = torch.empty_like(ss_f), torch.empty_like(in_f)
            y_f = torch.empty(batch, H, dtype=torch.bfloat16, device=dev)
            with torch.inference_mode():
                ctx.launch(u[:, -1], ss_f, ss_o, in_f, in_o, y_f)
            torch.cuda.synchronize(dev)
            m_out = int(not _bit_equal(y_ref.reshape(batch, H), y_f))
            m_ss = int(not _bit_equal(ss_ref.to(torch.float32), ss_o))
            m_in = int(not _bit_equal(in_ref.to(torch.float32), in_o))
            if denormal:
                d_out += m_out
                d_ss += m_ss
                d_in += m_in
            else:
                n_out += m_out
                n_ss += m_ss
                n_in += m_in
        cases.append(
            {
                "kind": ctx.kind,
                "H": H,
                "inner": ctx.ni,
                "groups": ctx.G,
                "device": str(dev),
                "trials": trials,
                "batch": batch,
                "mismatch_out": n_out,
                "mismatch_outer_state": n_ss,
                "mismatch_inner_state": n_in,
                "denormal_trials": denormal_trials,
                "denormal_mismatch_out": d_out,
                "denormal_mismatch_outer_state": d_ss,
                "denormal_mismatch_inner_state": d_in,
            }
        )
    ok = all(
        c["mismatch_out"] == 0 and c["mismatch_outer_state"] == 0 and c["mismatch_inner_state"] == 0 for c in cases
    )
    return {"ok": ok, "cases": cases}


def _bit_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.dtype == torch.float32:
        return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
    return torch.equal(a, b)


def arm(model, *, strict=False, selftest=True, selftest_trials=24, block_c=32, num_warps=4, warm=True):
    """Install the fused decode step on every hyena block and return a Handle.

    Raises HyenaFuseRefused, patching nothing, on unsupported settings or a failed self-test.
    """
    t0 = time.time()
    core = _core(model)
    status = {
        "lever": LEVER,
        "class": NUMERICS_CLASS,
        "armed": False,
        "installed": False,
        "refused": None,
        "strict": bool(strict),
        "blocks": {},
        "fused_steps": 0,
        "fallback_steps": 0,
        "fallback_layers": [],
        "selftest": None,
        "knobs": {
            "block_c": block_c,
            "num_warps": num_warps,
            "selftest": selftest,
            "selftest_trials": selftest_trials,
            "warm": warm,
        },
    }
    if getattr(core, "_hyenafuse_ctx", None):
        _say("ARMED: already enabled on this model")
        return Handle(model, core._hyenafuse_status)
    reasons = _refusals(core)
    if not reasons:
        try:
            import triton  # noqa: F401
            from .kernel import _hyena_decode_step  # noqa: F401
        except Exception as e:  # pragma: no cover
            reasons.append(f"could not load the Triton kernel: {type(e).__name__}: {e}")
    ctxs = {}
    if not reasons:
        for i, blk in enumerate(core.blocks):
            kind = _kind_of(core, i)
            if kind is None:
                continue
            ctxs[i] = _BlockCtx(blk.filter, kind, block_c, num_warps)
        if selftest:
            rec = selftest_against_stock(list(ctxs.values()), trials=selftest_trials)
            status["selftest"] = rec
            if not rec["ok"]:
                reasons.append(
                    "the fused decode step did not match the original in a self-test: "
                    + "; ".join(
                        f"{c['kind']}@{c['device']} out {c['mismatch_out']}/{c['trials']} outer "
                        f"{c['mismatch_outer_state']} inner {c['mismatch_inner_state']}"
                        for c in rec["cases"]
                        if c["mismatch_out"] or c["mismatch_outer_state"] or c["mismatch_inner_state"]
                    )
                )
        elif warm:
            _warm(ctxs)
    if reasons:
        status["refused"] = "; ".join(reasons)
        _say(f"ERROR: Cannot use the fused decode step: {status['refused']}", always=True)
        try:
            model._hyenafuse_status = status
        except Exception:
            pass
        raise HyenaFuseRefused(status["refused"])
    for i, ctx in ctxs.items():
        _patch(core, ctx, status)
        # Rebuild the context when new weights are loaded, since it holds copies.
        ctx.filt.register_load_state_dict_post_hook(
            lambda *_, c=ctx: c.__init__(c.filt, c.kind, c.block_c, c.num_warps)
        )
        status["blocks"][i] = ctx.kind
    core._hyenafuse_ctx = ctxs
    core._hyenafuse_status = status
    if model is not core:
        model._hyenafuse_status = status
    status["armed"] = True
    kinds = {k: sum(1 for v in status["blocks"].values() if v == k) for k in ("hcs", "hcm", "hcl")}
    ver = status["selftest"]
    vtxt = (
        (
            "self-test matched the original ("
            + ", ".join(f"{c['kind']} {c['trials']} trials" for c in ver["cases"])
            + ")"
        )
        if ver
        else "self-test skipped"
    )
    _say(
        f"ARMED: fused decode step on {len(ctxs)} Hyena blocks (hcs {kinds['hcs']}, hcm {kinds['hcm']}, hcl "
        f"{kinds['hcl']}); class={NUMERICS_CLASS}; {vtxt}; strict={bool(strict)}; {time.time() - t0:.1f}s"
    )
    return Handle(model, status)


install = arm


class Handle:
    """Handle for a patched model. Generation uses the unchanged `Evo2.generate`."""

    name = LEVER
    generate = None

    def __init__(self, model, status):
        self.model = model
        self.status = status

    def describe(self):
        st = self.status
        kinds = {k: sum(1 for v in st["blocks"].values() if v == k) for k in ("hcs", "hcm", "hcl")}
        return {
            "name": LEVER,
            "knobs": dict(st["knobs"], strict=st["strict"]),
            "numerics_class": NUMERICS_CLASS,
            "what": (
                "Runs each Hyena block's decode step as one Triton kernel, replacing HyenaCascade.sequential_forward "
                f"on {len(st['blocks'])} blocks (hcs {kinds['hcs']}, hcm {kinds['hcm']}, hcl {kinds['hcl']})."
            ),
            "selftested_on_box": bool(st["selftest"] and st["selftest"]["ok"]),
            "census": {k: st[k] for k in ("armed", "installed", "fused_steps", "fallback_steps", "fallback_layers")},
        }

    def uninstall(self):
        disarm(self.model)


def _warm(ctxs):
    """Compile each kernel variant once on dummy tensors."""
    seen = set()
    for ctx in ctxs.values():
        key = (ctx.mode, ctx.ni, ctx.L, ctx.gated_bias, str(ctx.device))
        if key in seen:
            continue
        seen.add(key)
        H, dev = ctx.H, ctx.device
        u = torch.zeros(1, 3 * H, dtype=torch.bfloat16, device=dev)
        ss = torch.zeros(1, 3 * H, 2, dtype=torch.float32, device=dev)
        inner = torch.zeros(1, H, ctx.ni, dtype=torch.float32, device=dev)
        y = torch.empty(1, H, dtype=torch.bfloat16, device=dev)
        ctx.launch(u, ss, torch.empty_like(ss), inner, torch.empty_like(inner), y)
        torch.cuda.synchronize(dev)


def _patch(core, ctx, status):
    from vortex.model.model import HyenaCascade
    from evo2_opt.kit.guard import in_checked_call

    f = ctx.filt
    li = f.layer_idx
    stock_step = HyenaCascade.sequential_forward

    def fused_sequential_forward(u, inference_params, _f=f, _ctx=ctx, _st=status):
        if not in_checked_call(core):  # Callers may keep or share the state tensors, which the fused step overwrites.
            return type(_f).sequential_forward(_f, u, inference_params)
        if _f.data_dtype is None:
            _f.data_dtype = u.dtype
        u2 = u[:, -1] if len(u.shape) > 2 else u
        ss = inference_params.fir_state_dict[_f.layer_idx]
        inner_dict = inference_params.fir_inner_state_dict if _ctx.mode == 0 else inference_params.state_dict
        inner = inner_dict[_f.layer_idx]
        if ss is not _ctx.ss or inner is not _ctx.si:
            # After a short prompt, fall back to upstream's step until the states reach full length.
            if ss.shape[-1] != 2 or inner.shape[-1] != _ctx.ni:
                if _st["strict"]:
                    raise HyenaFuseRefused(
                        f"block {_f.layer_idx}: the state is shorter than the filter (the prompt has fewer than "
                        f"{_ctx.ni + 1} tokens): outer {tuple(ss.shape)} inner {tuple(inner.shape)}"
                    )
                if _f.layer_idx not in _st["fallback_layers"]:
                    _st["fallback_layers"].append(_f.layer_idx)
                    _say(
                        f"FALLBACK: block {_f.layer_idx} uses the original decode step for the first tokens, "
                        f"because the prompt has fewer than {_ctx.ni + 1} tokens.",
                        always=True,
                    )
                _st["fallback_steps"] += 1
                return stock_step(_f, u, inference_params)
            _ctx.ss = ss.to(torch.float32).contiguous()  # Copy bf16 prefill states to fp32, which is exact.
            _ctx.si = inner.to(torch.float32).contiguous()
            _ctx.ss_alt, _ctx.si_alt = torch.empty_like(_ctx.ss), torch.empty_like(_ctx.si)
            if not _st["installed"]:
                _st["installed"] = True
                _say(
                    f"INSTALLED: first fused decode step (block {_f.layer_idx}, batch "
                    f"{u2.shape[0]}, device {u2.device})"
                )
        y = torch.empty(u2.shape[0], _ctx.H, dtype=torch.bfloat16, device=u2.device)
        _ctx.launch(u2, _ctx.ss, _ctx.ss_alt, _ctx.si, _ctx.si_alt, y)
        _ctx.ss, _ctx.ss_alt = _ctx.ss_alt, _ctx.ss
        _ctx.si, _ctx.si_alt = _ctx.si_alt, _ctx.si
        inference_params.fir_state_dict[_f.layer_idx] = _ctx.ss
        inner_dict[_f.layer_idx] = _ctx.si
        _st["fused_steps"] += 1
        y = y.to(dtype=_f.data_dtype)
        return y[:, None], inference_params

    f.sequential_forward = fused_sequential_forward  # The instance attribute shadows the class method.
    status["blocks"][li] = ctx.kind


def disarm(model):
    """Restore upstream's step on every block and return the final status."""
    core = _core(model)
    ctxs = getattr(core, "_hyenafuse_ctx", None) or {}
    for ctx in ctxs.values():
        ctx.filt.__dict__.pop("sequential_forward", None)
        ctx.ss = ctx.si = ctx.ss_alt = ctx.si_alt = None
    status = getattr(core, "_hyenafuse_status", {"armed": False})
    core._hyenafuse_ctx = None
    status["armed"] = False
    _say(
        f"DISARMED: restored the original decode step on {len(ctxs)} blocks; fused_steps={status.get('fused_steps')} "
        f"fallback_steps={status.get('fallback_steps')}"
    )
    return status


uninstall = disarm
