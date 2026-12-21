"""Pairformer optimizations for Protenix 2.0.0, applied by monkeypatching.

Each is enabled by an environment variable and keeps upstream modules and weights. Apply after
ptx_trunk2_levers.apply_from_env().
"""

import os, sys, math, json, time
import torch
import torch.nn.functional as F

STATS = {
    "applied": [],
    "msablk_calls": 0,
    "msablk_bf16_direct": 0,
    "msablk_fallback": 0,
    "msablk_fallback_reasons": {},
    "tmpl_blk_calls": 0,
    "tmpl_fallback": 0,
    "tmpl_fallback_reasons": {},
    "conf_blk_calls": 0,
    "conf_fallback": 0,
    "conf_fallback_reasons": {},
    "census": {},
}
_CENSUS = os.environ.get("PTX_V02_CENSUS", "0") == "1"


def report():
    r = json.loads(json.dumps(STATS, default=str))
    try:
        g = sys.modules.get("fpf_stackgraph.stackgraph")
        if g is not None:
            r["graph"] = g.report()
    except Exception as e:
        r["graph_report_err"] = repr(e)
    return r


def _why(d, key):
    d[key] = d.get(key, 0) + 1


def _census(name, **kw):
    if not _CENSUS:
        return
    c = STATS["census"].setdefault(name, {"n": 0, "first": None})
    c["n"] += 1
    if c["first"] is None:
        c["first"] = {
            k: (str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v) for k, v in kw.items()
        }


def _triatt_stock_strided(module, z, ending, mask, triangle_attention, inplace_safe, chunk_size):
    """Return the triangle attention update for z, using transposed views instead of copies."""
    if not ending:
        return module(
            z, mask=mask, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size
        )
    zt = z.transpose(-2, -3)
    mt = mask.transpose(-1, -2) if mask is not None else None
    u = module(zt, mask=mt, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
    return u.transpose(-2, -3)


def _block_strided(
    self, s, z, pair_mask, triangle_multiplicative, triangle_attention, inplace_safe, chunk_size, counter
):
    """Run the PairformerBlock inplace branch without the two transpose copies.

    All other statements are upstream's.
    """
    z = self.tri_mul_out(
        z,
        mask=pair_mask,
        inplace_safe=inplace_safe,
        _add_with_inplace=True,
        triangle_multiplicative=triangle_multiplicative,
    )
    z = self.tri_mul_in(
        z,
        mask=pair_mask,
        inplace_safe=inplace_safe,
        _add_with_inplace=True,
        triangle_multiplicative=triangle_multiplicative,
    )
    z += self.tri_att_start(
        z, mask=pair_mask, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size
    )
    z += _triatt_stock_strided(self.tri_att_end, z, True, pair_mask, triangle_attention, inplace_safe, chunk_size)
    z += self.pair_transition(z)
    STATS[counter] += 1
    if self.c_s > 0:
        s = s + self.attention_pair_bias(a=s, s=None, z=z)
        s = s + self.single_transition(s)
    return s, z


def _install_msablk():
    import protenix.model.modules.pairformer as PF

    LEV = sys.modules.get("ptx_trunk2_levers")
    blk2_forward = PF.PairformerBlock.forward
    stock_forward = getattr(LEV, "_BLK_ORIG", None) if LEV else None
    try:
        from fpf_triatt_epi.epilogue import triatt_epilogue as _epi_k
        from fpf_triatt_pro.prologue import triatt_prologue as _pro, get_cache as _gc
        from fpf_transition.transition import fn as _tr_fn
    except Exception as e:
        STATS["applied"].append(f"MSABLK:unavailable({e!r})")
        return
    if LEV is None or not hasattr(LEV, "_triatt_block_pro_epi"):
        STATS["applied"].append("MSABLK:unavailable(ptx_trunk2_levers BLK2 not applied)")
        return

    def msa_pair_stack_forward(
        blk,
        s,
        z,
        pair_mask=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        _census(
            "msablk_entry",
            dtype=z.dtype,
            shape=tuple(z.shape),
            inplace=inplace_safe,
            mask=pair_mask is not None,
            chunk=chunk_size,
            ta=triangle_attention,
            autocast=torch.is_autocast_enabled(),
            contiguous=z.is_contiguous(),
        )
        if z.dtype == torch.bfloat16:
            STATS["msablk_bf16_direct"] += 1
            return blk2_forward(
                blk,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        why = None
        if not inplace_safe:
            why = "not_inplace"
        elif triangle_attention != "cuequivariance":
            why = "ta_" + str(triangle_attention)
        elif pair_mask is not None:
            why = "mask"
        elif chunk_size is not None:
            why = "chunk"
        elif z.dtype != torch.float32:
            why = "dtype_" + str(z.dtype)
        elif z.dim() != 3 or z.shape[-1] != 256 or z.shape[-2] <= 16:
            why = "shape"
        elif not torch.is_autocast_enabled() or torch.get_autocast_gpu_dtype() != torch.bfloat16:
            why = "no_bf16_autocast"
        elif blk.training or blk.c_s != 0:
            why = "train_or_cs"
        elif not z.is_contiguous():
            why = "noncontig"
        if why is not None:
            STATS["msablk_fallback"] += 1
            _why(STATS["msablk_fallback_reasons"], why)
            return blk2_forward(
                blk,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        z = _msa_block_fp32(blk, z, triangle_multiplicative, triangle_attention, _epi_k, _pro, _gc, _tr_fn, LEV)
        STATS["msablk_calls"] += 1
        return s, z

    # Patch each MSABlock's pair_stack on that block's first forward call.
    _orig_msablock_forward = PF.MSABlock.forward

    def msablock_forward(
        self,
        m,
        z,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        ps = self.pair_stack
        if not getattr(ps, "_fpf_v02_msa", False):
            import types

            ps.forward = types.MethodType(msa_pair_stack_forward, ps)
            ps._fpf_v02_msa = True
        return _orig_msablock_forward(
            self,
            m,
            z,
            pair_mask,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

    PF.MSABlock.forward = msablock_forward
    STATS["applied"].append("MSABLK:1(fp32-master z; BLK2 producers on bf16(z); stock residual adds)")


def _msa_block_fp32(blk, z, triangle_multiplicative, triangle_attention, _epi_k, _pro, _gc, _tr_fn, LEV):
    """Run a pair block on fp32 z under bf16 autocast.

    Follows upstream's inplace branch statement by statement.
    """
    import protenix.model.triangular.layers as TL

    z = blk.tri_mul_out(
        z, mask=None, inplace_safe=True, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative
    )
    z = blk.tri_mul_in(
        z, mask=None, inplace_safe=True, _add_with_inplace=True, triangle_multiplicative=triangle_multiplicative
    )
    for module, ending in ((blk.tri_att_start, False), (blk.tri_att_end, True)):
        if getattr(module, "_deadskip", False):
            continue  # Skip modules whose update is exactly zero.
        x = z.transpose(-2, -3) if ending else z
        x_ln = module.layer_norm(x)  # LayerNorm on fp32 input, as upstream does.
        x_ln16 = x_ln.to(torch.bfloat16)  # Same rounding as autocast's cast of the Linear input.
        q, k, v, g, bias = _pro(module, x_ln16, ending=False, ln_mode="stock", x_ln=x_ln16)
        scale = 1.0 / math.sqrt(module.mha.c_hidden)
        import ptx_trunk2_levers as _LEVg

        o = TL.cuequivariance_triangular_attn(
            q,
            k,
            v,
            bias.unsqueeze(0),
            (_LEVg._stock_true_mask(q, q.shape[-4], k.shape[-2]) if _LEVg._cueq_sm100f_exposed(k.shape[-2]) else None),
            scale,
        )
        o = o[0] if isinstance(o, (tuple, list)) else o
        if o.dim() == 5:
            o = o[0]
        cch = getattr(module, "_fpf_cache", None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault("trunk2", {})
        wo16 = ns.get("wo16")
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns["wo16"] = wo16
        # bf16 update [I, J, C], still transposed for the ending node.
        upd = _epi_k(o, g, wo16, None, ending=False, residual=False)
        upd = upd[0] if upd.dim() == 4 else upd
        if ending:
            z += upd.transpose(-2, -3)
        else:
            z += upd
    if not getattr(blk.pair_transition, "_deadskip", False):
        z += blk.pair_transition(z)
    return z


def _install_strided(kind):
    """Patch template (`TMPL`) or confidence-head (`CONF`) pairformer blocks to use `_block_strided`.

    Blocks are patched per instance so other blocks keep their forward.
    """
    import types
    import protenix.model.modules.pairformer as PF

    counter = "tmpl_blk_calls" if kind == "TMPL" else "conf_blk_calls"
    fb, fbr = (
        ("tmpl_fallback", "tmpl_fallback_reasons") if kind == "TMPL" else ("conf_fallback", "conf_fallback_reasons")
    )
    LEV = sys.modules.get("ptx_trunk2_levers")

    def strided_forward(
        blk,
        s,
        z,
        pair_mask=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        cls_forward = PF.PairformerBlock.forward
        _census(
            kind.lower() + "_entry",
            dtype=z.dtype,
            shape=tuple(z.shape),
            inplace=inplace_safe,
            mask=pair_mask is not None,
            chunk=chunk_size,
            ta=triangle_attention,
            autocast=torch.is_autocast_enabled(),
            contiguous=z.is_contiguous(),
            c_s=blk.c_s,
        )
        why = None
        if not inplace_safe:
            why = "not_inplace"
        elif chunk_size is not None:
            why = "chunk"
        elif blk.training or torch.is_grad_enabled():
            why = "train/grad"
        elif z.dim() < 3:
            why = "shape"
        if why is not None:
            STATS[fb] += 1
            _why(STATS[fbr], why)
            return cls_forward(
                blk,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        return _block_strided(
            blk, s, z, pair_mask, triangle_multiplicative, triangle_attention, inplace_safe, chunk_size, counter
        )

    def _bind(stack):
        for b in stack.blocks:
            if not getattr(b, "_fpf_v02_strided", False):
                b.forward = types.MethodType(strided_forward, b)
                b._fpf_v02_strided = kind

    if kind == "TMPL":
        _orig = PF.TemplateEmbedder.single_template_forward

        def single_template_forward(self, *a, **kw):
            _bind(self.pairformer_stack)
            return _orig(self, *a, **kw)

        PF.TemplateEmbedder.single_template_forward = single_template_forward
    else:
        import protenix.model.modules.confidence as CF

        _orig = CF.ConfidenceHead.memory_efficient_forward

        def memory_efficient_forward(self, *a, **kw):
            _bind(self.pairformer_stack)
            return _orig(self, *a, **kw)

        CF.ConfidenceHead.memory_efficient_forward = memory_efficient_forward
    STATS["applied"].append(f"{kind}:strided(stock kernels, no transposes)")


def apply_from_env():
    if STATS["applied"]:
        return report()
    if os.environ.get("PTX_V02_MSABLK", "") == "1":
        _install_msablk()
    if os.environ.get("PTX_V02_TMPL", "") == "1":
        _install_strided("TMPL")
    if os.environ.get("PTX_V02_CONF", "") == "1":
        _install_strided("CONF")
    if os.environ.get("PTX_V02_GRAPH", "") == "1" or os.environ.get("PTX_BLK_GRAPH", "") == "1":
        # Replay the trunk's PairformerStack as a CUDA graph.
        try:
            if not os.environ.get("INFOPT_FASTLN_PREBUILT"):
                cand = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "fastln_prebuilt"
                )
                if os.path.isdir(cand):
                    os.environ["INFOPT_FASTLN_PREBUILT"] = cand
            import fpf_stackgraph

            STATS["applied"].append("GRAPH:" + str(fpf_stackgraph.install()))
        except Exception as e:
            STATS["applied"].append(f"GRAPH:unavailable({e!r})")
    if _CENSUS:
        STATS["applied"].append("CENSUS")
    return report()
