"""Faster version of openfold3.core.data.io.sequence.msa.parse_a3m with identical outputs.

It ends with OpenFold3 0.5.0's own code (`MsaArray.from_parsed`, then `truncate`).
"""

from .cells import of3_hostfeat as _core

ENV = "OPENFOLD3_OB0_OPT_HOSTFEAT"
ENV_PARTS = "OPENFOLD3_OB0_OPT_HOSTFEAT_PARTS"
TARGET = "openfold3.core.data.io.sequence.msa"

_core.configure(
    ENV=ENV,
    ENV_PARTS=ENV_PARTS,
    PREFIX="[openfold3_ob0-opt/hostfeat]",
    PARTS=("a3m",),
    M_MSA_IO=TARGET,
    M_RESIDUES="openfold3.core.data.resources.residues",
    REBIND={"a3m": ("openfold3.core.data.tools.colabfold_msa_server",), "msaidx": ()},
    # Hash of OpenFold3 0.5.0 core/data/io/sequence/msa.py parse_a3m.
    DIGESTS={"parse_a3m": {"1d613d6180b100f5": "v050"}, "map_str_array_to_idx_array": {}},
)

STATE = _core.STATE
VALUES = _core.VALUES
KNOWN_PARTS = _core.KNOWN_PARTS
requested, parts, install, uninstall, census_line, serving = (
    _core.requested,
    _core.parts,
    _core.install,
    _core.uninstall,
    _core.census_line,
    _core.serving,
)
