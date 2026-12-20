"""Faster JSON encoder for OpenFold3's confidence output files.

Output is byte-identical to upstream's. Enabled by `OPENFOLD3_OB0_OPT_FASTJSON=1`.
"""

from .cells import of3_fastjson as _core

ENV = "OPENFOLD3_OB0_OPT_FASTJSON"
ENV_ROUTE = "OPENFOLD3_OB0_OPT_FASTJSON_ROUTE"
TARGET = "openfold3.core.runners.writer"
_core.configure(
    ENV="OPENFOLD3_OB0_OPT_FASTJSON",
    ENV_ROUTE="OPENFOLD3_OB0_OPT_FASTJSON_ROUTE",
    PREFIX="[openfold3_ob0-opt/fastjson]",
    M_WRITER=TARGET,
    ENCODER_ATTR="NumpyEncoder",
)

STATE = _core.STATE
VALUES = _core.VALUES
ROUTES = _core.ROUTES
requested, route, install, uninstall, census_line, serving = (
    _core.requested,
    _core.route,
    _core.install,
    _core.uninstall,
    _core.census_line,
    _core.serving,
)
