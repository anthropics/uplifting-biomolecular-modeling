"""Settings for af2ig's memory-saving `big` mode."""

from __future__ import annotations

from . import modes

TRIMUL_ROWS, TRIMUL_MIN_RESIDUES = modes.TRIMUL_ROWS, modes.TRIMUL_MIN_RESIDUES
ENV_MEM_FRACTION, MEM_FRACTION = modes.ENV_MEM_FRACTION, modes.MEM_FRACTION
trimul_flag_value = modes.trimul_flag_value


def child_env(levers=None) -> dict:
    """Return the XLA memory fraction setting for the model subprocess, if enabled."""
    from . import registry

    return {ENV_MEM_FRACTION: MEM_FRACTION} if levers is None or registry.MEMF in levers else {}
