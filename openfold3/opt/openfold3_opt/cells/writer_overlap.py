"""Overlap OpenFold3's output writing with the next item's featurization and forward pass.

Output files other than `timing.json` are unchanged. Enabled by `OPENFOLD3_OPT_WRITER_OVERLAP=1`.
"""

from . import of3_writer_overlap as _core
from . import fastjson as _fastjson

ENV = "OPENFOLD3_OPT_WRITER_OVERLAP"
ENV_ROUTE = "OPENFOLD3_OPT_WRITER_OVERLAP_ROUTE"


def _fastjson_snapshot() -> dict:
    st = _fastjson.STATE
    return {
        k: (dict(st[k]) if isinstance(st[k], dict) else st[k])
        for k in ("served", "stock", "fallback", "arrays", "bytes", "seconds", "fallback_by")
    }


def _fastjson_merge(delta: dict) -> None:
    st = _fastjson.STATE
    for k, v in delta.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                st[k][kk] = st[k].get(kk, 0) + vv
        else:
            st[k] = st.get(k, 0) + v


_core.configure(ENV=ENV, ENV_ROUTE=ENV_ROUTE, PREFIX="[openfold3-opt/writer_overlap]", M_WRITER="openfold3.core.runners.writer", WRITER_CLASS="OF3OutputWriter",
                DIGESTS={"on_predict_batch_end": ("4c1eaf36b439d73d",)}, CHILD_CENSUS=[("fastjson", _fastjson_snapshot, _fastjson_merge)])

STATE = _core.STATE
VALUES = _core.VALUES
ROUTES = _core.ROUTES
requested, route, install, uninstall, census_line, serving, drain = (
    _core.requested,
    _core.route,
    _core.install,
    _core.uninstall,
    _core.census_line,
    _core.serving,
    _core.drain,
)
