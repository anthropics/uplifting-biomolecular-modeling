"""Test stub for colabdesign.af.model that records design calls."""

import atexit
import json
import os

from colabdesign.af.design import _af_design
from colabdesign.af.prep import _af_prep
from colabdesign_opt.tests.recipe import DesignSurface, ModelSurface, install_design_methods

CALLS_JSON = os.environ.get("STUB_CALLS_JSON")
_ALL_CALLS = []

install_design_methods(_af_design)
_af_design.EXAMPLE_PDB = os.environ.get("STUB_EXAMPLE_PDB")
_af_design.PLDDT = float(os.environ.get("STUB_PLDDT", DesignSurface.PLDDT))


class mk_af_model(ModelSurface, _af_prep, _af_design):
    def __init__(self, *args, **kwargs):
        ModelSurface.__init__(self, *args, **kwargs)
        _ALL_CALLS.append(self.calls)
        import jax

        for program in ("fn", "grad_fn"):  # Simulate compiling the two functions from ColabDesign's `_get_model`.
            jax._stub_compile(program)


def _dump_calls():
    if CALLS_JSON and _ALL_CALLS:
        with open(CALLS_JSON, "w") as fh:
            json.dump(_ALL_CALLS, fh, default=str)


atexit.register(_dump_calls)
