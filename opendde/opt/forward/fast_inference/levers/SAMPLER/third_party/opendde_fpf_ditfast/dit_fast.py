"""Fused forward for diffusion_module.diffusion_transformer, the sampler's token transformer.

Each block runs as four GEMMs, a pair-bias attention call and fused row-wise kernels. The
conditioning projections of all blocks run up front as two fp32 GEMMs. The residual stream stays
fp32. Safe for CUDA graph capture.
"""

import math, os
import torch
import torch.nn.functional as F
from ._plumbing import LeverRefused, StepAside, count_aside, diffusion_module, say, register_exit, odde_hoist
from opt_core.gates import keep_float32_sums
from opt_core.kernels.apb.ditfast import kernels as K

NAME = "dit_fused"
REPORT = {"installed": False}
COUNTS = {"calls": 0, "lowp_calls": 0, "asides": 0}
C_A, C_S, H, CD, NF = 768, 384, 16, 48, 2


def _hoist():
    return odde_hoist()


class FastTokenStack:
    def __init__(self, dm, act_dtype):
        from opendde.model.modules.transformer import DiffusionTransformerBlock

        self.dm = dm
        self.dt = dm.diffusion_transformer
        self.blocks = list(self.dt.blocks)
        self.nb = len(self.blocks)
        self.act = act_dtype
        self.fused = True
        self.scale = 1.0 / math.sqrt(CD)
        # odde_apb_bind is required, as this module has no attention kernel of its own.
        try:
            import odde_apb_bind as AB
        except Exception as e:
            raise LeverRefused(
                f"{NAME}: requires the dit_attn_apb optimization, but odde_apb_bind could not be imported ({e!r})"
            )
        wd = AB.word("dit")
        if wd is None or AB.KA.split_word(wd)[0] in ("exact", "faithful"):
            raise LeverRefused(
                f"{NAME}: requires the dit_attn_apb optimization to be enabled (ODDE_DIT_ATTN=fast | big | <kernel>, "
                f"got {os.environ.get('ODDE_DIT_ATTN', '')!r})"
            )
        self._apb = AB
        self.attn_name = (
            f"opt_core.kernels.apb with option {wd} (binding {AB.NAME} {AB.__version__}, selected at install: "
            f"{AB.COUNTS['dit'].get('selection')})"
        )
        self.bias_dtype = torch.float32  # The pair bias is stored in fp32 regardless of act_dtype.
        self.calls = 0
        self.range = None  # Optional device-side abs-max recorder, off by default.
        self.range_names = [
            "adaln_att(an)", "qkvg", "attn_out_gated(og)", "o_proj(x)", "adaln_ff(an2)", "a1a2(h12)", "swiglu(hb)",
            "b_proj(xb)", "pair_bias", "residual_A(fp32, never cast)",
        ]
        self.local_bias_cache = None
        dev = next(self.dt.parameters()).device
        for i, blk in enumerate(self.blocks):
            if not isinstance(blk, DiffusionTransformerBlock):
                raise LeverRefused(f"{NAME}: block {i} has unexpected type {type(blk).__name__}")
            apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block
            att = apb.attention
            if (
                not apb.has_s
                or apb.cross_attention_mode
                or att.linear_g is None
                or att.num_heads != H
                or att.c_hidden != CD
            ):
                raise LeverRefused(
                    f"{NAME}: block {i} does not have the expected token-stack shape (has_s={apb.has_s} "
                    f"cross={apb.cross_attention_mode} heads={att.num_heads} c={att.c_hidden})"
                )
            if ctb.n != NF or ctb.c_a != C_A or ctb.c_s != C_S:
                raise LeverRefused(
                    f"{NAME}: block {i} has an unexpected transition shape (n={ctb.n} c_a={ctb.c_a} c_s={ctb.c_s})"
                )
            if att.linear_q.bias is None or att.linear_k.bias is not None or att.linear_o.bias is not None:
                raise LeverRefused(f"{NAME}: block {i} has a bias layout that differs from the original implementation")
        with torch.no_grad():
            W = lambda lin: lin.weight.detach().float()
            self.w_qkvg, self.b_qkvg, self.w_o, self.w_a12, self.w_b = [], [], [], [], []
            ws_cols, bs_cols, wg_cols, bg_cols = [], [], [], []
            z0 = torch.zeros(C_A, device=dev)
            for blk in self.blocks:
                apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block
                att = apb.attention
                self.w_qkvg.append(
                    torch.cat([W(att.linear_q), W(att.linear_k), W(att.linear_v), W(att.linear_g)], 0)
                    .to(act_dtype)
                    .contiguous()
                )
                self.b_qkvg.append(
                    torch.cat([att.linear_q.bias.detach().float(), z0, z0, z0], 0).to(act_dtype).contiguous()
                )
                self.w_o.append(W(att.linear_o).to(act_dtype, copy=True).contiguous())
                self.w_a12.append(
                    torch.cat([W(ctb.linear_nobias_a1), W(ctb.linear_nobias_a2)], 0).to(act_dtype).contiguous()
                )
                self.w_b.append(W(ctb.linear_nobias_b).to(act_dtype, copy=True).contiguous())
                wa, wc = (
                    apb.layernorm_a.layernorm_s.weight.detach().float(),
                    ctb.adaln.layernorm_s.weight.detach().float(),
                )
                ws_cols.append(
                    torch.cat(
                        [
                            W(apb.layernorm_a.linear_s) * wa[None, :],
                            W(apb.layernorm_a.linear_nobias_s) * wa[None, :],
                            W(ctb.adaln.linear_s) * wc[None, :],
                            W(ctb.adaln.linear_nobias_s) * wc[None, :],
                        ],
                        0,
                    )
                )
                bs_cols.append(
                    torch.cat(
                        [
                            apb.layernorm_a.linear_s.bias.detach().float(),
                            z0,
                            ctb.adaln.linear_s.bias.detach().float(),
                            z0,
                        ],
                        0,
                    )
                )
                wg_cols.append(torch.cat([W(apb.linear_a_last), W(ctb.linear_s)], 0))
                bg_cols.append(
                    torch.cat([apb.linear_a_last.bias.detach().float(), ctb.linear_s.bias.detach().float()], 0)
                )
            self.w_s = torch.cat(ws_cols, 0).contiguous()
            self.b_s = torch.cat(bs_cols, 0).contiguous()
            self.w_g = torch.cat(wg_cols, 0).contiguous()
            self.b_g = torch.cat(bg_cols, 0).contiguous()
            self.eps_a = float(self.blocks[0].attention_pair_bias.layernorm_a.layernorm_a.eps)
            self.eps_s = float(self.blocks[0].attention_pair_bias.layernorm_a.layernorm_s.eps)
        self.param_bytes = sum(
            t.numel() * t.element_size() for L in (self.w_qkvg, self.b_qkvg, self.w_o, self.w_a12, self.w_b) for t in L
        ) + sum(t.numel() * 4 for t in (self.w_s, self.b_s, self.w_g, self.b_g))

    def _bias(self, i, z, enable_efficient_fusion, extra_attn_bias=None):
        apb = self.blocks[i].attention_pair_bias
        act = self.bias_dtype

        def producer():
            from opendde.model.utils import permute_final_dims

            if enable_efficient_fusion:
                weight = (apb.linear_nobias_z.weight * apb.layernorm_z.weight[None, :])[:, :, None, None]
                bias = F.conv2d(z, weight)
            else:
                bias = permute_final_dims(apb.linear_nobias_z(apb.layernorm_z(z)), [2, 0, 1])
            # Follows transformer.py AttentionPairBias.standard_multihead_attention:1330-1335 verbatim.
            eb = extra_attn_bias
            if eb is not None:
                while len(eb.shape) < len(bias.shape) - 1:
                    eb = eb.unsqueeze(dim=0)
                if len(eb.shape) == len(bias.shape) - 1:
                    eb = eb.unsqueeze(dim=-3)
                bias = bias + eb.to(dtype=bias.dtype, device=bias.device)
            while bias.dim() > 3 and bias.shape[0] == 1:
                bias = bias[0]
            if bias.dim() != 3:  # The kernel shares one bias across samples, so fall back for per-sample biases.
                raise StepAside("per_sample_bias")
            n = bias.shape[-1]
            if bias.dtype == act and n % 8 == 0 and bias.is_contiguous():
                return bias
            pitch = (n + 7) // 8 * 8  # Pad rows to a multiple of 8 elements for the attention kernel.
            buf = torch.empty(tuple(bias.shape[:-1]) + (pitch,), dtype=act, device=bias.device)[..., :n]
            buf.copy_(bias)
            return buf

        Hh = _hoist()
        if Hh is not None and getattr(Hh, "installed", False):
            return Hh.cached(f"tok.fastbias{i}.{str(act).split('.')[-1]}", producer)
        if self.local_bias_cache is not None:
            if i not in self.local_bias_cache:
                self.local_bias_cache[i] = producer()
            return self.local_bias_cache[i]
        return producer()

    def _rec(self, j, t):
        if self.range is not None:
            torch.maximum(self.range[j], t.detach().abs().amax().float(), out=self.range[j])

    def enable_range(self):
        """Record the running abs-max of several intermediates on the GPU and return the buffer."""
        self.range = torch.zeros(len(self.range_names), device=self.w_o[0].device)
        return self.range

    def forward(
        self,
        a,
        s,
        z,
        n_queries=None,
        n_keys=None,
        inplace_safe=False,
        chunk_size=None,
        enable_efficient_fusion=False,
        extra_attn_bias=None,
    ):
        """Run the fused stack, falling back to the original forward for unsupported calls."""
        kw = dict(
            n_queries=n_queries,
            n_keys=n_keys,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            enable_efficient_fusion=enable_efficient_fusion,
        )
        if extra_attn_bias is not None:
            kw["extra_attn_bias"] = extra_attn_bias
        word = None
        if torch.is_grad_enabled():  # The fused stack has no backward pass.
            word = "grad"
        elif n_queries is not None or n_keys is not None:
            word = "local_attention"
        else:
            lead = a.shape[:-3]
            S, N = int(a.shape[-3]), int(a.shape[-2])
            Ss = int(s.shape[-3]) if s.dim() >= 3 else -1
            if (
                a.shape[-1] != C_A
                or s.shape[-1] != C_S
                or s.dim() < 3
                or s.shape[-2] != N
                or (Ss != S and Ss != 1)
                or math.prod(lead) != 1
            ):
                word = "shapes"
        if word is None:
            try:
                return self._fused(
                    a,
                    s,
                    z,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                    enable_efficient_fusion=enable_efficient_fusion,
                    extra_attn_bias=extra_attn_bias,
                )
            except StepAside as e:  # Undo this call's counters before falling back.
                word = e.word
                self.calls -= 1
                COUNTS["calls"] -= 1
                if self.act != torch.float32:
                    COUNTS["lowp_calls"] -= 1
        count_aside(COUNTS, word)
        return type(self.dt).forward(self.dt, a, s, z, **kw)

    @torch.autocast("cuda", enabled=False)  # Ignore ambient autocast, since the stack sets its own precision.
    def _fused(self, a, s, z, inplace_safe=False, chunk_size=None, enable_efficient_fusion=False, extra_attn_bias=None):
        self.calls += 1
        COUNTS["calls"] += 1
        if self.act != torch.float32:
            COUNTS["lowp_calls"] += 1
        lead = a.shape[:-3]
        S, N = int(a.shape[-3]), int(a.shape[-2])
        Ss = int(s.shape[-3])
        self.last_s_rows = (Ss, N)
        M, Ns = S * N, Ss * N
        act = self.act
        # fp32 residual stream, cloned because it is updated in place.
        A = a.reshape(M, C_A).float().contiguous().clone()
        s2 = s.reshape(Ns, C_S).float()
        s_hat = F.layer_norm(s2, (C_S,), None, None, self.eps_s)  # The LayerNorm affine is folded into w_s.
        XS = torch.addmm(self.b_s, s_hat, self.w_s.t())  # [Ns, nb*3072]: scale and shift for both AdaLNs of each block.
        GS = torch.addmm(self.b_g, s2, self.w_g.t())  # [Ns, nb*1536]: attention and transition output gates.
        biases = [self._bias(i, z, enable_efficient_fusion, extra_attn_bias) for i in range(self.nb)]
        cond = []
        for i in range(self.nb):
            o1 = i * 4 * C_A
            o2 = i * 2 * C_A
            cond.append(
                (
                    XS[:, o1 : o1 + C_A],
                    XS[:, o1 + C_A : o1 + 2 * C_A],
                    XS[:, o1 + 2 * C_A : o1 + 3 * C_A],
                    XS[:, o1 + 3 * C_A : o1 + 4 * C_A],
                    GS[:, o2 : o2 + C_A],
                    GS[:, o2 + C_A : o2 + 2 * C_A],
                )
            )
        an = K.adaln(A, cond[0][0], cond[0][1], act, self.eps_a)
        for i in range(self.nb):
            x1, x2, y1, y2, g_att, g_ff = cond[i]
            qkvg = torch.addmm(self.b_qkvg[i], an, self.w_qkvg[i].t())  # [M, 3072]: packed q, k, v, g.
            # [M, 768]: pair-bias attention gated by sigmoid(g).
            og = self._apb.dit_packed(qkvg, biases[i], S, N, out_dtype=act)
            self._rec(0, an)
            self._rec(1, qkvg)
            self._rec(2, og)
            self._rec(8, biases[i])
            x = torch.mm(og, self.w_o[i].t())
            self._rec(3, x)
            # A += sigmoid(g_att) * x, then the transition AdaLN.
            an2 = K.resgate_adaln(g_att, x, A, y1, y2, act, self.eps_a)
            h12 = torch.mm(an2, self.w_a12[i].t())  # [M, 3072]: both SwiGLU inputs.
            hb = K.swiglu(h12, act)
            self._rec(4, an2)
            self._rec(5, h12)
            self._rec(6, hb)
            xb = torch.mm(hb, self.w_b[i].t())
            self._rec(7, xb)
            self._rec(9, A)
            if i + 1 < self.nb:
                # A += sigmoid(g_ff) * xb, then the next block's AdaLN.
                an = K.resgate_adaln(g_ff, xb, A, cond[i + 1][0], cond[i + 1][1], act, self.eps_a)
            else:
                K.resgate(g_ff, xb, A, out=A)
        return A.view(*lead, S, N, C_A)


def _strip_token_overrides(dm):
    n = 0
    for blk in dm.diffusion_transformer.blocks:
        apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block
        for obj, attr in (
            (blk, "forward"),
            (apb.layernorm_a, "forward"),
            (ctb.adaln, "forward"),
            (apb.attention, "_wrap_up"),
            (apb, "standard_multihead_attention"),
        ):
            if attr in obj.__dict__:
                del obj.__dict__[attr]
                n += 1
    return n


def install(model):
    """Replace the token transformer's forward with the fused stack.

    Call this after the DiT hoist and `dit_attn_apb` are installed.
    """
    dm = diffusion_module(model)
    dt = dm.diffusion_transformer
    if "forward" in dt.__dict__ and getattr(dt.__dict__["forward"], "_fpf_lever", None) == NAME:
        return REPORT
    if os.environ.get("ODDE_DIT_FUSED", "0") != "1":
        raise LeverRefused(
            f"{NAME}: install called with ODDE_DIT_FUSED={os.environ.get('ODDE_DIT_FUSED')!r} (expected 1)"
        )
    lowp = os.environ.get("ODDE_DIT_LOWP", "off")
    if lowp not in ("off", "bf16", "fp16"):
        raise LeverRefused(f"dit_lowp: invalid ODDE_DIT_LOWP={lowp!r}, expected off, bf16 or fp16")
    act = {"off": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[lowp]
    if act == torch.float16:
        keep_float32_sums()
        # Keep fp16 GEMM accumulation in fp32.
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    stripped = _strip_token_overrides(dm)  # Remove per-instance overrides that the DiT hoist placed on token blocks.
    st = FastTokenStack(dm, act)
    _STACKS.append(st)
    fwd = lambda *a, **k: st.forward(*a, **k)
    fwd._fpf_lever = NAME
    dt.forward = fwd
    dt._opendde_fpf_ditfast = st
    hoist = _hoist_installed()
    REPORT.update(
        installed=True,
        blocks=st.nb,
        act=str(st.act),
        lowp=lowp,
        attention=st.attn_name,
        bias_slots="hoist" if hoist else "local",
        strip=stripped,
        packed_param_MB=round(st.param_bytes / 2**20, 1),
    )
    register_exit(
        NAME,
        lambda: {
            "stack_calls": st.calls,
            "blocks_x_calls": st.calls * st.nb,
            "act": str(st.act),
            "lowp": lowp,
            "attention": st.attn_name,
            "s_rows_last": getattr(st, "last_s_rows", None),
            "bias_slots": "hoist" if _hoist_installed() else "local",
        },
    )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        say(
            f"DITFAST:on(blocks={st.nb} act={st.act} lowp={lowp} attn={st.attn_name} "
            f"bias_slots={'hoist' if hoist else 'local'} strip={stripped} qkvg=768x3072 a12=768x3072 "
            f"packed={REPORT['packed_param_MB']}MB)"
        )
    return REPORT


_STACKS = []


def _hoist_installed():
    return odde_hoist() is not None
