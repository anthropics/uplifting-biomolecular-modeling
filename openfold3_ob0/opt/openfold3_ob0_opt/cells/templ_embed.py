"""Fused template embedding kernels for OpenFold3 0.5.0's TemplateEmbedderAllAtom.

The kernels replace parts of upstream's `forward` and `_forward` when inference is not offloaded.
The template pair stack is unchanged.
"""

from opt_core.of3_trunk import templ_embed as _core

ENV = "OPENFOLD3_OB0_OPT_TEMPL_EMBED"
M_TEMPLATE = "openfold3.core.model.latent.template_module"
_core.configure(PREFIX="[openfold3_ob0-opt/templ_embed]", ENV=ENV, M_TEMPLATE=M_TEMPLATE)

STATE = _core.STATE
VALUES, KERNEL = _core.VALUES, _core.KERNEL
requested, census_line, serving = _core.requested, _core.census_line, _core.serving
SHIM_ATTR = "_ob0opt_templ_embed_sig"


def install(environ=None) -> dict:
    """Install the fused forward with OpenFold3 0.5.0's forward signature."""
    rec = _core.install(environ)
    if not (rec.get("installed") and rec.get("state") == "on"):
        return rec
    import importlib

    cls = importlib.import_module(M_TEMPLATE).TemplateEmbedderAllAtom
    served = cls.forward
    if getattr(served, SHIM_ATTR, False) or not getattr(served, "_of3opt_templ_embed", False):
        return rec
    stock = served.__wrapped__

    def forward(
        self,
        batch,
        z,
        pair_mask,
        chunk_size=None,
        _mask_trans=True,
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
        inplace_safe=False,
        offload_inference=False,
    ):
        if offload_inference:
            _core._count_fallback("offload_inference")
            return stock(
                self,
                batch,
                z,
                pair_mask,
                chunk_size=chunk_size,
                _mask_trans=_mask_trans,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
                use_lma=use_lma,
                inplace_safe=inplace_safe,
                offload_inference=True,
            )
        # Upstream's non-offloaded path always uses `_mask_trans=True`.
        return served(
            self,
            batch,
            z,
            pair_mask,
            chunk_size=chunk_size,
            _mask_trans=True,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
        )

    forward._of3opt_templ_embed = True
    forward.__wrapped__ = stock
    setattr(forward, SHIM_ATTR, True)
    cls.forward = forward
    return rec
