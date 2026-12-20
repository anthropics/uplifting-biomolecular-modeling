"""Faster host-side MSA featurization for OpenFold3.

Restates two host-side featurization steps of OpenFold3's data pipeline in numpy. They replace
openfold3.core.data.io.sequence.msa.parse_a3m and
openfold3.core.data.resources.residues.map_str_array_to_idx_array with identical outputs.
"""

from . import of3_hostfeat as _core

ENV = "OPENFOLD3_OPT_HOSTFEAT"
ENV_PARTS = "OPENFOLD3_OPT_HOSTFEAT_PARTS"

# `DIGESTS` includes the expected hash of `map_str_array_to_idx_array` in OpenFold3 0.4.1
# core/data/resources/residues.py.
_core.configure(
    ENV=ENV,
    ENV_PARTS=ENV_PARTS,
    PREFIX="[openfold3-opt/hostfeat]",
    PARTS=("a3m", "msaidx"),
    M_MSA_IO="openfold3.core.data.io.sequence.msa",
    M_RESIDUES="openfold3.core.data.resources.residues",
    REBIND={
        "a3m": ("openfold3.core.data.tools.colabfold_msa_server",),
        "msaidx": ("openfold3.core.data.primitives.featurization.msa", "openfold3.core.data.primitives.sequence.msa"),
    },
    # Expected hash of `parse_a3m` in OpenFold3 0.4.1 core/data/io/sequence/msa.py:96-141.
    DIGESTS={"parse_a3m": {"32b3d1f5ca0f391c": "v041"}, "map_str_array_to_idx_array": {"e433a3331b908883": "v041"}},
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
