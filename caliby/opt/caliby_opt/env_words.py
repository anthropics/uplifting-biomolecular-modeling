"""Parse optimization environment variables, rejecting malformed values."""

import os
from typing import Optional, Sequence


class UsageError(ValueError):
    """Raised for a malformed environment variable value."""


def int_word(name: str, default: int = 0, minimum: int = 0) -> int:
    """Read an integer environment variable, or `default` if unset or empty."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise UsageError(
            f"[{name}] malformed value {raw!r}: expected an integer >= {minimum} (unset = {default})"
        ) from None
    if value < minimum:
        raise UsageError(f"[{name}] malformed value {raw!r}: expected an integer >= {minimum} (unset = {default})")
    return value


def choice_word(name: str, allowed: Sequence[str], default: Optional[str] = None) -> Optional[str]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if raw not in allowed:
        raise UsageError(f"[{name}] malformed value {raw!r}: expected one of {'|'.join(allowed)} (unset = {default})")
    return raw
