"""Speed up model construction by skipping init that the checkpoint overwrites."""

import sys
import traceback

_ENABLED = False
_MODEL = "openfold3.projects.of3_all_atom.model"


def enable():
    global _ENABLED
    if _ENABLED:
        return
    import torch
    import openfold3.core.model.primitives.initialization as I
    import openfold3.core.model.primitives.linear as L
    from opt_core.of3_scripts import in_a_script

    script = in_a_script()

    def skipped():  # Layers that user code builds outside the model's constructor still need to be initialized.
        return not script or any(
            (f.f_globals.get("__name__"), f.f_code.co_name) == (_MODEL, "__init__")
            for f, _ in traceback.walk_stack(sys._getframe())
        )

    def skipping(init):
        return lambda weights, *a, **k: weights if skipped() else init(weights, *a, **k)

    names = [
        "trunc_normal_init_",
        "lecun_normal_init_",
        "he_normal_init_",
        "glorot_uniform_init_",
        "final_init_",
        "gating_init_",
        "kaiming_normal_init_",
    ]
    for n in names:
        if hasattr(I, n):
            setattr(I, n, skipping(getattr(I, n)))
        if hasattr(L, n):
            setattr(L, n, skipping(getattr(L, n)))
    # Skip default nn.Linear init for OpenFold3 Linear only.
    _orig_reset = torch.nn.Linear.reset_parameters

    def reset_parameters(self):
        if isinstance(self, L.Linear) and skipped():
            return
        return _orig_reset(self)

    torch.nn.Linear.reset_parameters = reset_parameters
    _ENABLED = True
