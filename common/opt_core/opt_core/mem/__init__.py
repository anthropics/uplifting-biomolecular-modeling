"""Memory optimizations for the `big` mode, which lets models run larger inputs.

`big` builds on a kit's `fast` or `exact` mode and adds optimizations such as host offload and chunking.
"""

from __future__ import annotations

from .. import lazy_getattr
from .primitives import Ledger, MemLeverRefused, env_flag, env_int, evidence_line, parse_levers, row_blocks

LAZY_EXPORTS = {  # Public names and the submodules that define them, imported on first access.
    **dict.fromkeys(("apply", "census", "undo", "Refused"), "mode"),
    **dict.fromkeys(
        ("compose_big", "BigLine", "base_for", "BASE_RULE", "select_line", "DEFAULT_LINE", "AUTO"), "compose"
    ),
    **dict.fromkeys(("AppliedRecord", "UnitRecord", "compose_exact", "PROCESS_UNIT"), "record"),
    **dict.fromkeys(
        (
            "Ctx", "Lever", "LEVERS", "register", "unregister", "get", "names", "table", "discover", "selection",
            "Selection", "Applied", "Refusal", "RefusalError", "HookMissing", "RegistryError", "off_ref", "setting_ref",
            "switch_value", "framework", "NAME_RE", "refusal_from", "refuse", "BIG", "FAMILIES", "EXACT_LABELS",
            "FRAMEWORKS", "LEVER_MODULES", "OPT_OUT", "SCOPES",
        ),
        "registry",
    ),
}

__all__ = [
    "MemLeverRefused", "row_blocks", "Ledger", "evidence_line", "env_int", "env_flag", "parse_levers", "apply",
    "refuse", "census", "undo", "Refused", "compose_big", "BigLine", "base_for", "BASE_RULE", "AppliedRecord",
    "UnitRecord", "compose_exact", "PROCESS_UNIT", "Ctx", "Lever", "LEVERS", "register", "unregister", "get", "names",
    "table", "discover", "selection", "Selection", "Applied", "Refusal", "RefusalError", "HookMissing", "RegistryError",
    "off_ref", "setting_ref", "switch_value", "framework", "NAME_RE", "refusal_from", "select_line", "DEFAULT_LINE",
    "AUTO", "BIG", "FAMILIES", "EXACT_LABELS", "FRAMEWORKS", "LEVER_MODULES", "OPT_OUT", "SCOPES",
]

__getattr__ = lazy_getattr(__name__, LAZY_EXPORTS)
