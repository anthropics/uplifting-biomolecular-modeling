"""Interface to the AlphaFold 3 inference optimizations, loaded on first use."""

__version__ = "0.3.39"
__all__ = [
    "enable", "activate", "check", "status", "ActivationError", "MODES", "DEFAULT_MODE", "VARIANTS",
    "CORE_MISSING", "__version__",
]

_NAMES = {
    "enable": ("stack", "activate"),
    "activate": ("stack", "activate"),
    "check": ("stack", "check"),
    "status": ("stack", "status"),
    "ActivationError": ("stack", "ActivationError"),
    "MODES": ("modes", "MODES"),
    "DEFAULT_MODE": ("modes", "DEFAULT_MODE"),
    "VARIANTS": ("variants", "VARIANTS"),
}
_RESOLVED = {}


def _core_missing_interface(missing):
    """Return entry points that report that opt_core is missing."""

    class ActivationError(RuntimeError):
        """Raised by enable() and check() when opt_core lacks a needed module."""

    def enable(*args, **kwargs):
        from ._autoload import TAG as _TAG
        from ._core_gate import gate as _gate

        _gate(__file__, tag=_TAG)
        raise ActivationError(
            f"NOT ACTIVE reason=core_missing:{missing} (the installed opt_core is missing this module. Reinstall it "
            "with: pip install -e common/opt_core -e af3_jax/opt)"
        )

    def status():
        return None

    return {
        "enable": enable,
        "activate": enable,
        "check": enable,
        "status": status,
        "ActivationError": ActivationError,
        "MODES": (),
        "DEFAULT_MODE": None,
        "VARIANTS": (),
        "CORE_MISSING": missing,
    }


def _resolve():
    if _RESOLVED:
        return _RESOLVED
    import importlib

    try:
        vals = {
            name: getattr(importlib.import_module(f"{__name__}.{mod}"), attr) for name, (mod, attr) in _NAMES.items()
        }
        vals["CORE_MISSING"] = None
    except ImportError as _e:  # Fall back to stubs when opt_core is missing.
        from ._autoload import core_missing as _core_missing

        missing = _core_missing(_e)
        if not missing:
            raise
        vals = _core_missing_interface(missing)
    _RESOLVED.update(vals)
    return _RESOLVED


def __getattr__(name: str):
    if name in _NAMES or name == "CORE_MISSING":
        return _resolve()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
