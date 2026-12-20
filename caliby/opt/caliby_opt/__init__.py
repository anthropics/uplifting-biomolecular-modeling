"""Public interface to the Caliby and SolubleCaliby inference optimizations."""

__version__ = "0.3.2"
__all__ = [
    "enable", "status", "check", "MODES", "VARIANTS", "ActivationError", "registry", "modes", "stack", "tree",
    "overlay", "manifest", "settings",
]

# Import submodules lazily, since a .pth file imports this package at every interpreter start.
import importlib as _importlib


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def enable(
    mode: str,
    variant: str = None,
    *,
    clean_workers: int = None,
    strict: bool = False,
    trigger: str = None,
    ckpt: str = None,
) -> dict:
    """Activate `mode` for `variant` in this process, before `caliby` is imported."""
    from .stack import core_gate

    core_gate()
    from . import activate

    return activate.enable(mode, variant, clean_workers=clean_workers, strict=strict, trigger=trigger, ckpt=ckpt)


def status() -> dict:
    """Return the last activation report."""
    from .stack import core_gate

    core_gate()
    from . import activate

    return activate.status()


def check(
    mode: str,
    variant: str = None,
    clean_workers: int = None,
    need_gpu: bool = True,
    *,
    env: dict = None,
    ckpt: str = None,
) -> dict:
    from .stack import core_gate

    core_gate()
    from . import activate

    return activate.check(mode, variant, clean_workers, need_gpu=need_gpu, env=env, ckpt=ckpt)


def __getattr__(name):
    if name in ("MODES", "VARIANTS", "KIT_MODE_OF", "DEFAULT_VARIANT"):
        return getattr(_importlib.import_module(".modes", __name__), name)
    if name in ("registry", "modes", "stack", "tree", "overlay", "manifest", "settings", "activate", "report", "cli"):
        return _importlib.import_module("." + name, __name__)
    raise AttributeError(name)
