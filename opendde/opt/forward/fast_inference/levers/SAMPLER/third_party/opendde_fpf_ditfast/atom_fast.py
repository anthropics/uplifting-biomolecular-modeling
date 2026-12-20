"""Fused forward for the diffusion module's atom transformers.

Each block fuses AdaLN, gating and residuals, and merges GEMMs that share an input. Requires the
`atom_attn_apb` attention optimization. Outputs are close to upstream's, not identical.
"""

import math, os
import torch
import torch.nn.functional as F
from ._plumbing import LeverRefused, count_aside, diffusion_module, say, register_exit, odde_hoist
from opt_core.kernels.apb.ditfast import atom_kernels as K2

NAME = "atom_fused"
REPORT = {"installed": False}
COUNTS = {"calls": 0, "asides": 0}  # Counts of fused calls and of fallbacks to upstream.
C, H, CD, NF = 128, 4, 32, 2


def _hoist():  # Return the cache of step-invariant tensors, or None if it is not installed.
    return odde_hoist()


class FastAtomStack:
    def __init__(self, owner_name, atom_transformer, act_dtype):
        from opendde.model.modules.transformer import DiffusionTransformerBlock

        self.name = owner_name
        self.at = atom_transformer
        self.dt = atom_transformer.diffusion_transformer
        self.blocks = list(self.dt.blocks)
        self.nb = len(self.blocks)
        self.act = act_dtype
        self.n_queries, self.n_keys = atom_transformer.n_queries, atom_transformer.n_keys
        self.calls = 0
        self.range = None
        self.range_names = [
            "adaln_a(an)", "adaln_kv(kvn)", "qg", "kv", "attn_out_gated(og)", "o_proj(x)", "adaln_ff(an2)", "a1a2(h12)",
            "swiglu(hb)", "b_proj(xb)", "residual_A(fp32, never cast)",
        ]
        self.attn_op = None
        try:
            import odde_apb_bind as AB
        except Exception as e:
            raise LeverRefused(
                f"{NAME}: requires the atom_attn_apb optimization, but odde_apb_bind could not be imported ({e!r})"
            )
        wa = AB.word("atom")
        if wa is None:  # `wa` is None unless the atom attention optimization is enabled.
            raise LeverRefused(
                f"{NAME}: requires the atom_attn_apb optimization to be enabled (ODDE_ATOM_ATTN=fast | big | <kernel>)"
            )
        self._apb = AB
        self.attn_name = (
            f"opt_core.kernels.apb with option {wa} (binding {AB.NAME} {AB.__version__}, selected at install: "
            f"{AB.COUNTS['atom'].get('selection')})"
        )
        for i, blk in enumerate(self.blocks):
            if not isinstance(blk, DiffusionTransformerBlock):
                raise LeverRefused(f"{NAME}: {owner_name} block {i} has unexpected type {type(blk).__name__}")
            apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block
            att = apb.attention
            if not (
                apb.has_s
                and apb.cross_attention_mode
                and att.num_heads == H
                and att.c_hidden == CD
                and att.linear_g is not None
                and ctb.n == NF
                and ctb.c_a == C
                and att.linear_q.bias is not None
                and att.linear_k.bias is None
            ):
                raise LeverRefused(f"{NAME}: {owner_name} block {i} does not have the expected atom-block shape")
        with torch.no_grad():
            W = lambda lin: lin.weight.detach().float()
            z0 = torch.zeros(C, device=W(self.blocks[0].attention_pair_bias.attention.linear_q).device)
            self.w_qg, self.b_qg, self.w_kv, self.w_o, self.w_a12, self.w_b = [], [], [], [], [], []
            for blk in self.blocks:
                att, ctb = blk.attention_pair_bias.attention, blk.conditioned_transition_block
                self.w_qg.append(torch.cat([W(att.linear_q), W(att.linear_g)], 0).to(act_dtype).contiguous())
                self.b_qg.append(torch.cat([att.linear_q.bias.detach().float(), z0], 0).to(act_dtype).contiguous())
                self.w_kv.append(torch.cat([W(att.linear_k), W(att.linear_v)], 0).to(act_dtype).contiguous())
                self.w_o.append(W(att.linear_o).to(act_dtype, copy=True).contiguous())
                self.w_a12.append(
                    torch.cat([W(ctb.linear_nobias_a1), W(ctb.linear_nobias_a2)], 0).to(act_dtype).contiguous()
                )
                self.w_b.append(W(ctb.linear_nobias_b).to(act_dtype, copy=True).contiguous())
            self.eps = float(self.blocks[0].attention_pair_bias.layernorm_a.layernorm_a.eps)
        self.scale = 1.0 / math.sqrt(CD)

    # Per-item conditioning for block `i`, cached by the hoist helper if one is installed. The
    # cached terms are computed by upstream's expressions on c, which is [1, N_atom, 128].
    def _cond(self, i, s):
        blk = self.blocks[i]
        apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block

        def mk():
            with torch.no_grad():
                s2 = s.reshape(-1, C).float()
                la, lk, ad = apb.layernorm_a, apb.layernorm_kv, ctb.adaln
                rows = [
                    torch.sigmoid(la.linear_s(la.layernorm_s(s2))),
                    la.linear_nobias_s(la.layernorm_s(s2)),
                    torch.sigmoid(lk.linear_s(lk.layernorm_s(s2))),
                    lk.linear_nobias_s(lk.layernorm_s(s2)),
                    torch.sigmoid(apb.linear_a_last(s2)),
                    torch.sigmoid(ad.linear_s(ad.layernorm_s(s2))),
                    ad.linear_nobias_s(ad.layernorm_s(s2)),
                    torch.sigmoid(ctb.linear_s(s2)),
                ]
                # [8, N_atom, 128] fp32: AdaLN scales, AdaLN shifts and output gates.
                return torch.stack(rows, 0).contiguous()

        Hh = _hoist()
        t = Hh.cached(f"atomfast.{self.name}.{i}.cond", mk) if Hh is not None else mk()
        return [t[j] for j in range(8)]

    def _bias(self, i, p):
        apb = self.blocks[i].attention_pair_bias

        def mk():
            from opendde.model.utils import permute_final_dims

            with torch.no_grad():
                return permute_final_dims(apb.linear_nobias_z(apb.layernorm_z(p)), [3, 0, 1, 2]).contiguous()

        Hh = _hoist()
        return Hh.cached(f"atomfast.{self.name}.{i}.locbias", mk) if Hh is not None else mk()

    def _attention(self, qg, kv, bias, S, NA):
        """Run gated local attention on the packed query/gate and key/value projections."""
        q = qg[:, :C].view(S, NA, H, CD)
        g = qg[:, C:].view(S, NA, H, CD)
        k = kv[:, :C].view(S, NA, H, CD)
        v = kv[:, C:].view(S, NA, H, CD)
        # The kernel applies the 1/sqrt(CD) scale and sigmoid(g), so pass raw q and g.
        o = self._apb.atom_views(q, k, v, bias, g, n_queries=self.n_queries, n_keys=self.n_keys, out_dtype=qg.dtype)
        return o.reshape(S * NA, C)

    def _rec(self, j, t):
        if self.range is not None:
            torch.maximum(self.range[j], t.detach().abs().amax().float(), out=self.range[j])

    def enable_range(self):
        """Track the running abs-max of each intermediate tensor and return the buffer."""
        self.range = torch.zeros(len(self.range_names), device=self.w_o[0].device)
        return self.range

    @torch.autocast("cuda", enabled=False)  # Ignore any autocast that upstream's predict() enables.
    def forward(self, q, c, p, inplace_safe=False, chunk_size=None):
        word = None  # Reason for falling back to upstream's forward, or None.
        if p.dim() < 4 or q.dim() < 3 or tuple(p.shape[-3:-1]) != (self.n_queries, self.n_keys):
            word = "window"
        elif torch.is_grad_enabled():  # The fused stack has no backward pass.
            word = "grad"
        else:
            lead = q.shape[:-3]
            S, NA = int(q.shape[-3]), int(q.shape[-2])
            if (
                q.shape[-1] != C
                or c.shape[-1] != C
                or c.shape[-2] != NA
                or math.prod(lead) != 1
                or math.prod(c.shape[:-2]) != 1
                or math.prod(p.shape[:-4]) != 1
            ):
                word = "shapes"
        if word is not None:
            count_aside(COUNTS, word)
            return type(self.at).forward(self.at, q, c, p, inplace_safe=inplace_safe, chunk_size=chunk_size)
        self.calls += 1
        COUNTS["calls"] += 1
        n_blocks, n_queries, n_keys = p.shape[-4:-1]
        M = S * NA
        act = self.act
        A = q.reshape(M, C).float().contiguous().clone()
        cond = [self._cond(i, c) for i in range(self.nb)]
        biases = [self._bias(i, p) for i in range(self.nb)]
        sca, sha, sck, shk = cond[0][0:4]
        an, kvn = K2.adaln2(A, sca, sha, sck, shk, act, self.eps, kv=True)
        for i in range(self.nb):
            sca, sha, sck, shk, g_att, sct, sht, g_ff = cond[i]
            qg = torch.addmm(self.b_qg[i], an, self.w_qg[i].t())
            kv = torch.mm(kvn, self.w_kv[i].t())  # [M, 256]: k | v
            og = self._attention(qg, kv, biases[i], S, NA)
            self._rec(0, an)
            self._rec(1, kvn)
            self._rec(2, qg)
            self._rec(3, kv)
            self._rec(4, og)
            x = torch.mm(og.to(act) if og.dtype != act else og, self.w_o[i].t())
            self._rec(5, x)
            # A += g_att * x, then the transition AdaLN.
            an2 = K2.resgate_adaln2(g_att, x, A, sct, sht, None, None, act, self.eps, ln=True, kv=False)
            h12 = torch.mm(an2, self.w_a12[i].t())  # [M, 512]
            hb = K2.swiglu2d(h12, act)  # [M, 256]
            xb = torch.mm(hb, self.w_b[i].t())  # [M, 128]
            self._rec(6, an2)
            self._rec(7, h12)
            self._rec(8, hb)
            self._rec(9, xb)
            self._rec(10, A)
            if i + 1 < self.nb:
                nsca, nsha, nsck, nshk = cond[i + 1][0:4]
                # A += g_ff * xb, then the next block's AdaLNs
                an, kvn = K2.resgate_adaln2(g_ff, xb, A, nsca, nsha, nsck, nshk, act, self.eps, ln=True, kv=True)
            else:
                K2.resgate_adaln2(g_ff, xb, A, ln=False)
        return A.view(*lead, S, NA, C)


def _strip_atom_overrides(at):
    n = 0
    for blk in at.diffusion_transformer.blocks:
        apb, ctb = blk.attention_pair_bias, blk.conditioned_transition_block
        for obj, attr in (
            (blk, "forward"),
            (apb.layernorm_a, "forward"),
            (apb.layernorm_kv, "forward"),
            (ctb.adaln, "forward"),
            (apb.attention, "_wrap_up"),
            (apb, "local_multihead_attention"),
            (apb, "forward"),
            (ctb, "forward"),
            (apb.linear_a_last, "forward"),
            (ctb.linear_s, "forward"),
            (apb.layernorm_z, "forward"),
            (apb.linear_nobias_z, "forward"),
        ):
            # Remove instance-level overrides, since the fused forward replaces the whole block.
            if attr in obj.__dict__:
                del obj.__dict__[attr]
                n += 1
        # Also remove the patches that the odde hoist (`dit_hoist`) installs on the AdaLN submodules.
        for aln in (apb.layernorm_a, getattr(apb, "layernorm_kv", None), ctb.adaln):
            if aln is None:
                continue
            for sub_ in (
                getattr(aln, "layernorm_s", None),
                getattr(aln, "linear_s", None),
                getattr(aln, "linear_nobias_s", None),
            ):
                if sub_ is not None and "forward" in sub_.__dict__:
                    del sub_.__dict__["forward"]
                    n += 1
    return n


def install(model):
    """Swap in the fused forward for both atom transformers.

    Requires ODDE_ATOM_FUSED=1.
    """
    dm = diffusion_module(model)
    if os.environ.get("ODDE_ATOM_FUSED", "0") != "1":
        raise LeverRefused(
            f"{NAME}: install called with ODDE_ATOM_FUSED={os.environ.get('ODDE_ATOM_FUSED')!r} (expected 1)"
        )
    act = torch.float32
    rep = {}
    for owner, mod in (
        ("enc", dm.atom_attention_encoder.atom_transformer),
        ("dec", dm.atom_attention_decoder.atom_transformer),
    ):
        if "forward" in mod.__dict__ and getattr(mod.__dict__["forward"], "_fpf_lever", None) == NAME:
            continue
        stripped = _strip_atom_overrides(mod)
        st = FastAtomStack(owner, mod, act)
        _STACKS.append(st)
        fwd = (lambda st_: (lambda *a, **k: st_.forward(*a, **k)))(st)
        fwd._fpf_lever = NAME
        mod.forward = fwd
        mod._opendde_fpf_ditfast = st
        rep[owner] = {"blocks": st.nb, "strip": stripped}
    hoist = _hoist() is not None and getattr(_hoist(), "installed", False)
    REPORT.update(
        installed=True,
        act=str(act),
        stacks=rep,
        attention=_STACKS[-1].attn_name if _STACKS else None,
        cond_slots="hoist" if hoist else "local",
    )
    register_exit(
        NAME,
        lambda: {
            "stack_calls": {st_.name: st_.calls for st_ in _STACKS},
            "blocks_x_calls": sum(st_.calls * st_.nb for st_ in _STACKS),
            "act": str(act),
            "attention": _STACKS[-1].attn_name if _STACKS else None,
        },
    )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        say(
            f"ATOMFAST:on(enc={rep.get('enc', {}).get('blocks')} dec={rep.get('dec', {}).get('blocks')} act={act} "
            f"attn={REPORT['attention']} cond_slots={'hoist' if hoist else 'local'} "
            f"strip={sum(v['strip'] for v in rep.values())})"
        )
    return REPORT


_STACKS = []
