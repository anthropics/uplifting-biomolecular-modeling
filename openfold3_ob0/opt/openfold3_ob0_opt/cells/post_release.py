"""Free CUDA graphs and buffers before the confidence head on large inputs or low memory.

Outputs are unchanged. Configures the shared `opt_core` implementation for OpenFold3.
"""

from opt_core.of3_sampler import post_release as _core

ENV = "OPENFOLD3_OB0_OPT_POST_RELEASE"
ENV_NTOK = "OPENFOLD3_OB0_OPT_POST_RELEASE_NTOK"
ENV_MIN_FREE_GB = "OPENFOLD3_OB0_OPT_POST_RELEASE_MIN_FREE_GB"
_core.configure(
    PREFIX="[openfold3_ob0-opt/post_release]",
    ENV=ENV,
    ENV_NTOK=ENV_NTOK,
    ENV_MIN_FREE_GB=ENV_MIN_FREE_GB,
    M_DIFFUSION="openfold3.core.model.structure.diffusion_module",
    SAMPLER_CLASS="SampleDiffusion",
    M_MODEL="openfold3.projects.of3_all_atom.model",
    MODEL_CLASS="OpenFold3",
    M_GRAPHS="of3_graphs",
    M_PAIRCACHE="of3t_paircache",
)

STATE = _core.STATE
VALUES, NTOK_DEFAULT, MIN_FREE_GB_DEFAULT = _core.VALUES, _core.NTOK_DEFAULT, _core.MIN_FREE_GB_DEFAULT
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
