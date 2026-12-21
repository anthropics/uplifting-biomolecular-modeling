"""Enable ColabFold inference optimizations in the current process.

Without code changes, run `COLABFOLD_OPT=fast colabfold_batch <args>`.
"""

from __future__ import annotations

from typing import Optional

__version__ = "0.2.23"
__all__ = ["enable", "status", "check", "ActivationError", "UnsupportedMode", "__version__"]
_LAZY = {"UnsupportedMode": "modes", "ActivationError": "stack"}


def __getattr__(name: str):
    """Resolve exception classes lazily, because this module loads at interpreter start."""
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _package():
    from ._autoload import core_missing, gate_core

    gate_core()  # Check the pinned opt_core version before importing any module that uses it.
    try:
        from . import modes as _modes, stack as _stack
    except ImportError as e:
        raise SystemExit(core_missing(e)) from None
    return _modes, _stack


def enable(mode: Optional[str] = None, queries=None, strict: bool = False) -> dict:
    """Activate `mode` in this process and return a status report.

    Without `queries`, optimizations are not applied until `colabfold.batch.run` is called.
    """
    _modes, _stack = _package()
    first = _stack.process_mode()
    mode = (first or _modes.DEFAULT_MODE) if mode is None else mode
    if mode not in _modes.MODES:
        _modes.resolve(mode)
    if first not in (None, mode):
        raise _stack.ActivationError(
            f"mode {first} was already set by {_modes.ENV} or an earlier enable() call. To use mode {mode}, start a "
            "new process and set only that mode"
        )
    _stack.gate_servers(mode)
    if mode == "off" or queries is not None:
        if mode != "off":  # Hook run() as well, so the server check can see its arguments.
            _stack.hook_run_once_imported()
        return _stack.activate(mode, queries=queries, strict=strict, route="in-process")
    _stack.hook_run(mode, strict=strict, trigger=None)
    rep = _stack.status()
    if rep.get("active") or rep.get("mode") == mode:
        return rep
    return {
        "active": False,
        "mode": mode,
        "hooked": True,
        "reason": (
            f"the mode will be checked and activated when {_stack.TRIGGER_MODULE}.{_stack.RUN_FUNCTION} is called"
        ),
    }


def status() -> dict:
    _modes, _stack = _package()
    return _stack.status()


def check(mode: Optional[str] = None, data_dir: Optional[str] = None, n_gpu: Optional[int] = None) -> dict:
    _modes, _stack = _package()
    return _stack.check(_modes.DEFAULT_MODE if mode is None else mode, data_dir=data_dir, n_gpu=n_gpu)
