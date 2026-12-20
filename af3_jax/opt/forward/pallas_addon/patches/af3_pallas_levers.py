# Parts are from AlphaFold 3's modules.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the triangle multiplication fuses its
# gating, transpose and mask into one kernel.
"""Pallas optimizations for AlphaFold 3's `exact` mode, applied by monkey-patching.

AF3P_GLU_T=1 fuses TriangleMultiplication's tokamax.gated_linear_unit, transpose and mask into
one kernel. Its tile config is resolved by the same tokamax policy as upstream's, and it keeps the same
rounding points (f32 acc -> bf16 -> f32 -> act -> bf16 store).
AF3P_ATTN_CFG=block_q,block_k,num_warps,num_stages pins the flash-attention tile config. Output
matches upstream bitwise only with block_k=64 and num_warps 4 or 8.
"""

import os
import jax, jax.numpy as jnp
import tokamax
from tokamax._src.ops.attention import pallas_triton as _pt

LEVERS = {}

try:
    from opt_core.kernels.pallas import Refusal as _Refusal, family as _family
    from opt_core.kernels.pallas import serve as _PS
except ImportError as _e:
    raise ImportError(
        f"af3_pallas_levers: can't import opt_core.kernels.pallas ({_e}). Add common/opt_core to sys.path "
        "before importing this module"
    ) from _e
GLUT_WORD = "glut"  # Explicit kernel name, since automatic selection picks XLA for the template stack.
GLUT_FORM = "af3"
GLUT_CC = "9.0"  # Always pass compute capability 9.0, since opt_core's probe for untuned GPUs can't trace this kernel.
ASIDE = {}  # Counts of calls that fell back to upstream, keyed by kernel and reason.


def glu_transposed_masked(x, weights, mask2d, *, activation, config=None):
    """Return transpose(GLU(x), (2, 0, 1)) * mask2d from one fused kernel.

    Keep this name, because the `big` mode's chunked triangle multiplication looks it up.
    """
    return _PS.glu_transposed_masked(
        x,
        weights,
        mask2d,
        activation=activation,
        word=GLUT_WORD,
        form=GLUT_FORM,
        cc=GLUT_CC,
        strict=True,
        config=config,
    )


def glut_selection(act):
    """Select the GLU kernel for this call, or return None to run upstream's code."""
    c = act.shape[-1]
    try:
        return _PS.resolve(
            "glut",
            _family("glut", form=GLUT_FORM, c=int(c), out=2 * int(c)),
            act.dtype,
            int(act.shape[0]),
            word=GLUT_WORD,
            direction="fwd",
            cc=GLUT_CC,
        )
    except _Refusal as e:
        key = f"{getattr(e, 'row', None) or GLUT_WORD}:{getattr(e, 'kind', type(e).__name__)}"
        ASIDE[key] = ASIDE.get(key, 0) + 1
        return None


def make_patched_trimul_class(modules):
    """Return a TriangleMultiplication subclass that uses the fused GLU kernel.

    Its __call__ is upstream's body with the use_glu_kernel branch replaced by glu_transposed_masked
    (everything else verbatim).
    """

    class TriangleMultiplicationGLUT(modules.TriangleMultiplication):
        def __call__(self, act, mask):
            from alphafold3.model.components import haiku_modules as hm

            # Select the kernel before reading any parameters.
            sel = glut_selection(act) if self.config.use_glu_kernel else None
            if self.config.use_glu_kernel and sel is None:
                return super().__call__(act, mask)
            mask_b = mask[None, ...]
            num_channels = act.shape[-1]
            equation = {'ikc,jkc->ijc': 'cik,cjk->cij', 'kjc,kic->ijc': 'ckj,cki->cij'}[self.config.equation]
            act = hm.LayerNorm(name='left_norm_input')(act)
            input_act = act
            if self.config.use_glu_kernel:
                weights_projection, _ = hm.haiku_linear_get_params(act, num_output=num_channels * 2, name='projection')
                weights_gate, _ = hm.haiku_linear_get_params(
                    act, num_output=num_channels * 2, initializer=self.global_config.final_init, name='gate'
                )
                weights_glu = jnp.stack([weights_gate, weights_projection], axis=1)
                if mask.dtype == act.dtype:
                    projection = _PS.glu_transposed_masked(
                        act,
                        weights_glu,
                        mask,
                        activation=jax.nn.sigmoid,
                        word=GLUT_WORD,
                        form=GLUT_FORM,
                        selection=sel,
                        strict=True,
                    )
                else:  # Upstream promotes dtypes here, so apply the mask outside the kernel.
                    projection = _PS.glu_transposed_masked(
                        act,
                        weights_glu,
                        None,
                        activation=jax.nn.sigmoid,
                        word=GLUT_WORD,
                        form=GLUT_FORM,
                        selection=sel,
                        strict=True,
                    )
                    projection *= mask_b
            else:
                projection = hm.Linear(num_channels * 2, name='projection')(act)
                projection = jnp.transpose(projection, (2, 0, 1))
                projection *= mask_b
                gate = hm.Linear(
                    num_channels * 2, name='gate', bias_init=1.0, initializer=self.global_config.final_init
                )(act)
                gate = jnp.transpose(gate, (2, 0, 1))
                projection *= jax.nn.sigmoid(gate)
            projection = projection.reshape(num_channels, 2, *projection.shape[1:])
            a, b = jnp.split(projection, 2, axis=1)
            a, b = jnp.squeeze(a, axis=1), jnp.squeeze(b, axis=1)
            act = jnp.einsum(equation, a, b)
            act = hm.LayerNorm(name='center_norm', axis=0, param_axis=0)(act)
            act = jnp.transpose(act, (1, 2, 0))
            act = hm.Linear(num_channels, initializer=self.global_config.final_init, name='output_projection')(act)
            gate_out = hm.Linear(
                num_channels, name='gating_linear', bias_init=1.0, initializer=self.global_config.final_init
            )(input_act)
            act *= jax.nn.sigmoid(gate_out)
            return act

    TriangleMultiplicationGLUT.__name__ = "TriangleMultiplication"
    TriangleMultiplicationGLUT.__qualname__ = "TriangleMultiplication"
    return TriangleMultiplicationGLUT


def apply_levers():
    from alphafold3.model.network import modules

    if os.environ.get("AF3P_GLU_T", "0") == "1":
        modules.TriangleMultiplication = make_patched_trimul_class(modules)
        LEVERS["L-GLUT"] = "TriangleMultiplication: fused transposed+masked Pallas-Triton GLU (stock tile config)"
    cfg = os.environ.get("AF3P_ATTN_CFG", "")
    if cfg:
        bq, bk, nw, ns = (int(v) for v in cfg.split(","))
        impl = _pt.PallasTritonFlashAttention(config=_pt.Config(block_q=bq, block_k=bk, num_warps=nw, num_stages=ns))
        orig = tokamax.dot_product_attention

        def pinned_dpa(*a, **kw):
            if kw.get("implementation", "triton") == "triton":
                kw["implementation"] = impl
            return orig(*a, **kw)

        class _TokamaxProxy:
            dot_product_attention = staticmethod(pinned_dpa)

            def __getattr__(self, k):
                return getattr(tokamax, k)

        modules.tokamax = _TokamaxProxy()
        LEVERS["L-ATTNCFG"] = (
            f"pair attention Pallas-Triton config pinned to block_q={bq}, block_k={bk}, num_warps={nw}, "
            f"num_stages={ns} (stock heuristic 64,64,4,2)"
        )
    return LEVERS
