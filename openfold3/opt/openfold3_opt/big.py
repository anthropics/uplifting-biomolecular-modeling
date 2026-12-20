"""Activate and report the memory-saving `big` mode inside a running process."""

from __future__ import annotations

import os
import sys
from typing import Mapping, Optional

from . import ActivationError
from . import env as _env
from . import hooks as _hooks
from . import modes
from . import stack as _stack

MODE = "big"


def resolution(environ: Optional[Mapping[str, str]] = None, home: Optional[str] = None, n_gpu=None) -> modes.Resolution:
    """Resolve the configuration for `big` mode."""
    home = home or _env.tree_home(environ)
    return modes.resolve(MODE, home, environ=environ, n_gpu=n_gpu)


def apply(environ: Optional[Mapping[str, str]] = None, home: Optional[str] = None, n_gpu=None) -> dict:
    """Activate the `big` mode in this process.

    Call before importing openfold3's model module.
    """
    res = resolution(environ, home, n_gpu)
    if res.conflicts:
        raise ActivationError("big.apply: " + "; ".join(res.conflicts))
    attach = next((h for h in res.hooks if h in modes.PORTS), None)
    if attach is None:
        raise ActivationError(
            f"hook chain {'>'.join(res.hooks) or '(empty)'} must include one of the hooks in modes.PORTS "
            f"({', '.join(modes.PORTS)})"
        )
    imported = _hooks.targets_imported()
    if imported:
        raise ActivationError(
            f"big.apply: the hook targets are already imported ({', '.join(imported)}). Call apply() before importing "
            "the openfold3 model module."
        )
    for k, v in res.exports.items():
        os.environ[k] = v
    for k in res.unsets:
        os.environ.pop(k, None)
    _hooks.put_on_sys_path(res.hook_dirs)
    run = _hooks.run(res.entry_hook, res.hooks[0])
    return {
        "mode": res.mode,
        "line": res.line,
        "attach": attach,
        "hook_dirs": list(res.hook_dirs),
        "entry_hook": run["file"],
        "exports": dict(res.exports),
        "unsets": list(res.unsets),
        "finders": [f["cls"] for f in _hooks.installed(home)],
        "tier": res.tier,
    }


def report() -> dict:
    return {"census": _stack.offload_census(), "tp": _stack.tp_state(), "levers": _stack.levers_record()}
