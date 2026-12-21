"""Faster JSON encoder for OpenFold3 confidence score files, with byte-identical output.

Installed by stack.activate and enabled by `OPENFOLD3_OPT_FASTJSON=1`.
"""

from . import of3_fastjson as _core

ENV = "OPENFOLD3_OPT_FASTJSON"
ENV_ROUTE = "OPENFOLD3_OPT_FASTJSON_ROUTE"
_core.configure(
    ENV="OPENFOLD3_OPT_FASTJSON",
    ENV_ROUTE="OPENFOLD3_OPT_FASTJSON_ROUTE",
    PREFIX="[openfold3-opt/fastjson]",
    M_WRITER="openfold3.core.runners.writer",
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
