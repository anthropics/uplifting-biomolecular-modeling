"""Configure opt_core's fused kernels for the OpenFold3 diffusion transformer block."""

from opt_core.of3_sampler import dit_glue as _core

from . import apb_word

ENV = "OPENFOLD3_OPT_DIT_GLUE"
ENV_MIN = "OPENFOLD3_OPT_DIT_GLUE_MIN_TOKENS"
ENV_CORE = "OPENFOLD3_OPT_DIT_GLUE_CORE"
ENV_ROWS = "OPENFOLD3_OPT_DIT_GLUE_ROWS"
_core.configure(
    PREFIX="[openfold3-opt/dit_glue]",
    ENV=ENV,
    ENV_MIN=ENV_MIN,
    ENV_CORE=ENV_CORE,
    ENV_ROWS=ENV_ROWS,
    HIGH_PRECISION="honour",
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
    """If enabled, select the attention kernel and install the fused block."""
    if requested(environ):
        apb_word.bind(environ)
    return _core.install(environ)
