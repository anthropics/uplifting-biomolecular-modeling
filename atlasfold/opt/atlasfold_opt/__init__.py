"""Inference optimizations for AtlasFold.

Enable a mode with `enable(mode)` or the ATLASFOLD_OPT environment variable.
"""

__version__ = "0.2.44"
TAG = "atlasfold-opt"
ENV = "ATLASFOLD_OPT"
STOCK = {"name": "atlasfold", "tag": "v1.0.0", "commit": "992067e67df29b665c501e0d2e9ead9dd4ba9b69", "version": "1.0.0"}
from .hooks import LeverAborted  # noqa: E402

__all__ = [
    "enable", "status", "MODES", "ActivationError", "LeverAborted", "registry", "modes", "stack", "TAG", "ENV", "STOCK",
]


class ActivationError(RuntimeError):
    """Raised when a different mode or `det` setting is already active."""


def _refuse_without_core() -> None:
    from . import _core

    _core.gate()


def enable(
    mode: str,
    *,
    strict: bool = False,
    trigger: str = None,
    det: int = None,
    n_gpu: int = 1,
    allow_partial: bool = None,
    inputs: dict = None,
) -> dict:
    _refuse_without_core()
    from . import _autoload, stack

    _autoload.disarm()
    now = stack.status()
    if "mode" in now and (mode != now["mode"] or det not in (None, now["det"])):
        raise ActivationError(
            f"mode {now['mode']} with det={now['det']} is already active. Start a new process to change the mode or det"
        )
    return stack.activate(
        mode, strict=strict, trigger=trigger, det=det, n_gpu=n_gpu, allow_partial=allow_partial, inputs=inputs
    )


def status() -> dict:
    _refuse_without_core()
    from . import stack

    return stack.status()


def __getattr__(name):  # Import `modes`, `registry` and `stack` on first access, not at package import.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in ("registry", "modes", "stack"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)
