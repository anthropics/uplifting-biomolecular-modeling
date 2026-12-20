# Part of OF3_TRUNK_KERNELS_ADDON (inference-speed add-on for OpenFold3); attributions: NOTICE.
"""Optional OpenFold3 trunk optimizations, selected by environment variables.

OF3T_TRIATT, OF3T_APB and OF3T_TRIMUL select kernel backends. OF3T_TEMPL_DISTINCT=1 wraps the
upstream function TemplatePairStack.forward to run the pair stack once when all templates are
identical. In fp32, summing identical copies and dividing by their count may not return the value
exactly. The template mean therefore keeps upstream's reduction, torch.sum(...)/n_templ. The pair
stack's output is first expanded back to n_templ copies, so the arithmetic is bit-identical
to upstream's.
"""

import os, sys
import torch

_SEEN = set()
STATS = {
    "templ_distinct_hits": 0,
    "templ_distinct_miss": 0,
    "templ_calls": 0,
    "triatt_routed": 0,
    "apb_routed": 0,
    "trimul_routed": 0,
}


def _log_once(key, msg):
    if key not in _SEEN:
        _SEEN.add(key)
        sys.stderr.write(f"[of3t_levers] {msg}\n")
        sys.stderr.flush()


def _backend_kwargs(name):
    name = (name or "stock").lower()
    if name == "stock":
        return None
    kw = dict(
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
    )
    if name == "ds":
        kw["use_deepspeed_evo_attention"] = True
        os.environ["CUTLASS_PATH"] = os.environ.get("CUTLASS_PATH", "DS_USE_CUTLASS_PYTHON_BINDINGS")
        if os.environ["CUTLASS_PATH"] == "placeholder":
            os.environ["CUTLASS_PATH"] = "DS_USE_CUTLASS_PYTHON_BINDINGS"
    elif name == "cueq":
        kw["use_cueq_triangle_kernels"] = True
    elif name == "triton":
        kw["use_triton_triangle_kernels"] = True
    else:
        raise ValueError(f"unknown backend {name}, expected one of: stock, ds, cueq, triton")
    return kw


def install():
    from openfold3.core.model.layers.triangular_attention import TriangleAttention
    from openfold3.core.model.layers.attention_pair_bias import AttentionPairBias
    from openfold3.core.model.latent.base_blocks import PairBlock
    from openfold3.core.model.latent import template_module as TM

    triatt = _backend_kwargs(os.environ.get("OF3T_TRIATT"))
    apb = _backend_kwargs(os.environ.get("OF3T_APB"))
    trimul = os.environ.get("OF3T_TRIMUL", "stock").lower() == "cueq"

    if triatt is not None:
        _orig = TriangleAttention.forward

        def triatt_forward(self, x, mask=None, chunk_size=None, **k):
            k.update(triatt)
            STATS["triatt_routed"] += 1
            _log_once(
                "triatt",
                f"TriangleAttention routed to {os.environ.get('OF3T_TRIATT')} (x={tuple(x.shape)} {x.dtype} "
                f"chunk_size={chunk_size})",
            )
            return _orig(self, x, mask=mask, chunk_size=chunk_size, **k)

        TriangleAttention.forward = triatt_forward

    if apb is not None:
        _orig_apb = AttentionPairBias.forward

        def apb_forward(self, a, z, s=None, mask=None, **k):
            if not self.use_ada_layer_norm and not k.get("use_high_precision_attention"):
                k.update({kk: vv for kk, vv in apb.items() if kk != "use_lma" or "use_lma" in k})
                STATS["apb_routed"] += 1
                _log_once(
                    "apb",
                    f"AttentionPairBias (non-AdaLN) routed to {os.environ.get('OF3T_APB')} "
                    f"(a={tuple(a.shape)} {a.dtype})",
                )
            return _orig_apb(self, a, z, s=s, mask=mask, **k)

        AttentionPairBias.forward = apb_forward

    if trimul:
        _orig_tm = PairBlock.tri_mul_out_in

        def tri_mul_out_in(
            self, z, pair_mask, inplace_safe, use_cueq_triangle_kernels=False, use_triton_triangle_kernels=False
        ):
            use_cueq_triangle_kernels = True
            STATS["trimul_routed"] += 1
            _log_once(
                "trimul", f"triangle multiplicative update routed to cuEquivariance (z={tuple(z.shape)} {z.dtype})"
            )
            return _orig_tm(
                self,
                z,
                pair_mask,
                inplace_safe,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
            )

        PairBlock.tri_mul_out_in = tri_mul_out_in

    # In the template module, run the pair stack once if all templates are identical.
    distinct = os.environ.get("OF3T_TEMPL_DISTINCT") == "1"
    _orig_tps = TM.TemplatePairStack.forward

    def tps_forward(self, t, mask, *a, **k):
        if distinct and t.dim() >= 5 and t.shape[-4] > 1:
            n_templ = t.shape[-4]
            STATS["templ_calls"] += 1
            t0 = t.narrow(-4, 0, 1)
            ident = torch.equal(t, t0.expand_as(t)) and (
                mask is None or mask.shape[-3] == 1 or torch.equal(mask, mask.narrow(-3, 0, 1).expand_as(mask))
            )
            if ident:
                STATS["templ_distinct_hits"] += 1
                m = mask if (mask is None or mask.shape[-3] == 1) else mask.narrow(-3, 0, 1)
                out = _orig_tps(self, t0, m, *a, **k)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log_once(
                        "templ_hit",
                        f"template distinct-eval: {n_templ} identical template embeddings, running the template pair "
                        f"stack once and expanding the result to {n_templ} copies",
                    )
                return out.expand(*out.shape[:-4], n_templ, *out.shape[-3:])
            STATS["templ_distinct_miss"] += 1
            _log_once(
                "templ_miss",
                f"template embeddings differ across the {n_templ} templates, using the original OpenFold3 code path",
            )
        return _orig_tps(self, t, mask, *a, **k)

    TM.TemplatePairStack.forward = tps_forward

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(
            f"[of3t_levers] installed: TRIATT={os.environ.get('OF3T_TRIATT', 'stock')} "
            f"APB={os.environ.get('OF3T_APB', 'stock')} TRIMUL={'cueq' if trimul else 'stock'} "
            f"TEMPL_DISTINCT={distinct}\n"
        )
    import atexit

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        atexit.register(lambda: sys.stderr.write(f"[of3t_levers] stats {STATS}\n"))
