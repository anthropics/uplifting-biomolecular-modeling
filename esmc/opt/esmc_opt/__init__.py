"""Optional ESM C inference optimizations.

Enable them with `enable()` or the `ESMC_OPT` environment variable. Keep imports lazy, since a .pth
hook loads this module at interpreter start.
"""

import os
import re

__version__ = "0.4.0"
__all__ = [
    "enable", "status", "MODES", "VARIANTS", "REGIMES", "ActivationError", "registry", "modes", "stack", "kernels",
]


class ActivationError(RuntimeError):
    """Raised by `enable(strict=True)` when a mode cannot be activated."""


def enable(mode: str, variant: str = None, regime: str = None, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` for ESM C in this process and return the activation report."""
    from . import stack

    if stack._STATE.get("enabling"):  # With `ESMC_OPT` set, looking up esm during activation calls enable() again.
        return stack.status()
    stack._STATE["enabling"] = True
    try:
        rep = stack.activate(mode, variant, regime, strict=strict, trigger=trigger or "explicit")
    except stack.ActivationError as e:
        raise ActivationError(str(e)) from None
    finally:
        stack._STATE["enabling"] = False
    if strict:
        stack._STATE["strict"] = True
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        from .kits.stock_faults import warn

        warn(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. "
            "On those GPUs, request a whole GPU."
        )
    if rep["mode"] != "off" and not stack.status()["active"]:
        from .kits.stock_faults import warn

        if not stack.off_was_asked():
            stack.watch_stock_faults()
        lost = "the speedups"
        if not rep.get("pins", {}).get("esm", {}).get("pinned"):
            lost += ", and possibly without the fix for its gradients or the warning about SAEs"
        warn(f"running the original ESM C, without {lost}. Cause: {rep['reason']}")
    return rep


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):
    if name in ("MODES", "VARIANTS", "REGIMES"):
        from . import modes

        return getattr(modes, name)
    if name in ("registry", "modes", "stack", "report", "kernels"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)
