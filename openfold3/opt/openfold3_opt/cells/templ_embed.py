"""Configure the shared fused template embedder optimization for OpenFold3."""

from opt_core.of3_trunk import templ_embed as _core

ENV = "OPENFOLD3_OPT_TEMPL_EMBED"
_core.configure(PREFIX="[openfold3-opt/templ_embed]", ENV=ENV, M_TEMPLATE="openfold3.core.model.latent.template_module")

STATE = _core.STATE
VALUES, KERNEL = _core.VALUES, _core.KERNEL
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
