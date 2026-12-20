"""Shared code for the optimization kits.

Submodules are imported lazily through PEP 562, since a kit's .pth file may import this package at
interpreter start.
"""

__version__ = "0.5.228.2"


def lazy_getattr(package: str, exports=None):
    """Return a PEP 562 `__getattr__` that lazily imports a package's exports and submodules.

    `exports` maps a public name to the submodule that defines it.
    """
    exports = {} if exports is None else exports

    def __getattr__(name: str):
        import importlib, sys

        sub = exports.get(name)
        if sub is not None:
            value = getattr(importlib.import_module("." + sub, package), name)
            setattr(sys.modules[package], name, value)
            return value
        if name.startswith("__"):
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        try:
            return importlib.import_module("." + name, package)
        except ModuleNotFoundError as e:
            if e.name == package + "." + name:
                raise AttributeError(f"module {package!r} has no attribute {name!r}") from None
            raise

    return __getattr__


LAZY_EXPORTS = {"warm_imports": "warm", "auto_warm": "warm", "cell_census_dump": "cell_census"}
__getattr__ = lazy_getattr(__name__, LAZY_EXPORTS)
