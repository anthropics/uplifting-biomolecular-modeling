"""Interface to a PyTorch AlphaFold 3 port with optimizations, running OpenFold3-preview2 parameters.

The port is xfold with OpenFold3-layout patches. Featurization, the output writers and the weight
converter come from the `sokrypton/alphafold3` fork.
"""

__version__ = "0.2.16"

VARIANTS = ("p2",)
_LAZY = {
    "enable": ("stack", "activate"),
    "activate": ("stack", "activate"),
    "check": ("stack", "check"),
    "status": ("stack", "status"),
    "ActivationError": ("stack", "ActivationError"),
    "MODES": ("modes", "MODES"),
    "DEFAULT_MODE": ("modes", "DEFAULT_MODE"),
    "UnsupportedMode": ("modes", "UnsupportedMode"),
}

__all__ = [
    "enable", "activate", "check", "status", "ActivationError", "UnsupportedMode", "MODES", "DEFAULT_MODE",
    "VARIANTS", "__version__",
]


def __getattr__(name):  # Import lazily so importing this package does not load opt_core.
    if name in _LAZY:
        import importlib
        from ._core_gate import gate

        gate(__file__, tag="af3-torch-opt")  # Check the opt_core version pin before importing opt_core.
        from ._producers import refuse_if_missing

        refuse_if_missing(argv=())
        mod, attr = _LAZY[name]
        value = getattr(importlib.import_module(f"{__name__}.{mod}"), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
