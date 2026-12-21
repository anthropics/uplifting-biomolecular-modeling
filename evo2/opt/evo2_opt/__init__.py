"""Evo 2 inference optimizations as a drop-in for the `evo2` package.

Set `EVO2_OPT=exact` before Python starts, or call `evo2_opt.enable()` at the start of the program.

Names are loaded lazily so that with `EVO2_OPT=off` no optimization code is imported.
"""

import os

__version__ = "0.5.1"
__all__ = ["enable", "status", "Evo2OptRefused", "__version__"]


def is_verbose() -> bool:
    """Return whether verbose output is enabled."""
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def without_secrets(text: str) -> str:
    """Hide logins and queries in URLs, bearer tokens and Hugging Face tokens."""
    import re

    secret = r"(?<=://)[^/\s]+(?=@)|(?<=\S\?)[\w.-]+=[^\s'\")]*|(?<=Bearer )\S+|\bhf_[A-Za-z0-9]{20,}"
    return re.sub(secret, "***", text)


def __getattr__(name):
    if name in ("enable", "status", "Evo2OptRefused", "check"):
        from evo2_opt import activation

        return getattr(activation, name)
    raise AttributeError(name)
