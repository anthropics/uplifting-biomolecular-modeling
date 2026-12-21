"""Fused kernels for the diffusion transformer block (`DiffusionTransformerBlock.forward`).

In the bf16 rollout, attention ignores `use_high_precision_attention` and uses bf16 operands with
fp32 softmax and accumulation.
"""

from opt_core.of3_sampler import dit_glue as _core

from . import apb_word

ENV = "OPENFOLD3_OB0_OPT_DIT_GLUE"
ENV_MIN = "OPENFOLD3_OB0_OPT_DIT_GLUE_MIN_TOKENS"
ENV_CORE = "OPENFOLD3_OB0_OPT_DIT_GLUE_CORE"
ENV_ROWS = "OPENFOLD3_OB0_OPT_DIT_GLUE_ROWS"
_core.configure(
    PREFIX="[openfold3_ob0-opt/dit_glue]",
    ENV=ENV,
    ENV_MIN=ENV_MIN,
    ENV_CORE=ENV_CORE,
    ENV_ROWS=ENV_ROWS,
    HIGH_PRECISION="override",
    M_DIT="openfold3.core.model.layers.diffusion_transformer",
)

STATE = _core.STATE
VALUES, CORE_VALUES, ROWS_VALUES, KERNEL, CORE_MODULE = (
    _core.VALUES,
    _core.CORE_VALUES,
    _core.ROWS_VALUES,
    _core.KERNEL,
    _core.CORE_MODULE,
)
requested, census_line = _core.requested, _core.census_line


def install(environ=None):
    """If requested, apply the attention kernel setting and install the fused kernels."""
    if requested(environ):
        apb_word.bind(environ)
    return _core.install(environ)
