"""Enable PyTorch's expandable-segments CUDA allocator through opt_core.

Torch reads the setting at CUDA init, so export it first.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

NAME = "alloc"
POLICY = "expandable"
CORE_MODULE = "opt_core.mem.torch_alloc"


class LeverUnavailable(RuntimeError):
    """Raised when the allocator setting cannot be applied."""


def core():
    from ._core import ensure_importable

    ensure_importable()
    try:
        import importlib

        return importlib.import_module(CORE_MODULE)
    except ImportError as e:
        import opt_core

        raise LeverUnavailable(
            f"optional optimization {NAME} requires {CORE_MODULE}, which is not found in the installed opt_core "
            f"{getattr(opt_core, '__version__', '?')}: {e}"
        ) from None


def env_row() -> Dict[str, str]:
    return core().env_row(POLICY)


def export(environ=None) -> Dict[str, object]:
    """Export the allocator setting into `environ` and return its status."""
    ta = core()
    from opt_core.oom import is_oom

    try:
        return ta.export(
            POLICY, env_row() if applied(environ) else environ, lever=NAME, graphs_on=True, allow_with_graphs=True
        )
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701
        raise LeverUnavailable(f"optional optimization {NAME}: {e}") from None


def applied(environ=None) -> bool:
    env = os.environ if environ is None else environ
    try:
        want = core().conf_for(POLICY)
    except LeverUnavailable:
        return False
    return want in env.get(core().variable(env), "").split(",")


def tally_fields() -> list:
    """Return log fields reporting whether the allocator setting took effect."""
    if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        return []
    try:
        f = core().facts(POLICY)
    except LeverUnavailable:
        return ["alloc_effective=unreadable", "alloc_source=core_missing"]
    return [f"alloc_effective={f['alloc_effective']}", f"alloc_source={f['alloc_source']}"]
