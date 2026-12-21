"""Select the pair-bias attention kernel for the DiT and trunk attention optimizations."""

from __future__ import annotations

import os
import sys
from typing import Optional

from opt_core.of3_sampler import dit_rows as DR

PREFIX = "[openfold3_ob0-opt/apb_word]"
ENV_TIER = "OPENFOLD3_OB0_OPT_APB_TIER"
ENV_WORD = "OPENFOLD3_OB0_OPT_APB_WORD"  # Kernel or mode name that overrides `ENV_TIER`.
TIER_VALUES = ("fast", "big")
STATE = {"word": None, "source": "none", "bound": False, "error": None}


def word(environ=None) -> Optional[str]:
    environ = os.environ if environ is None else environ
    w = (environ.get(ENV_WORD) or "").strip().lower()
    if w:
        return w
    t = (environ.get(ENV_TIER) or "").strip().lower()
    return t or None


def requested(environ=None) -> bool:
    """Return True if a kernel is requested, validating the setting."""
    environ = os.environ if environ is None else environ
    t = (environ.get(ENV_TIER) or "").strip().lower()
    if t and t not in TIER_VALUES:
        raise ValueError(f"{ENV_TIER}={t!r} is not one of {'|'.join(TIER_VALUES)}")
    w = (environ.get(ENV_WORD) or "").strip().lower()
    if w:
        try:
            (DR.provider_word if hasattr(DR, "provider_word") else str)(w)
        except ValueError as e:
            raise ValueError(f"{ENV_WORD}={w!r}: {e}") from None
    return bool(t or w)


def bind(environ=None) -> Optional[str]:
    """Bind the kernel or mode name once per process, and return it or None.

    Call this before `dit_rows.resolve_apb_core` picks the backend.
    """
    environ = os.environ if environ is None else environ
    if STATE["bound"]:
        return STATE["word"]
    STATE["bound"] = True
    if not requested(environ):
        return None
    w = word(environ)
    src = "caller" if (environ.get(ENV_WORD) or "").strip() else "tier"
    if not hasattr(DR, "set_apb_word"):
        STATE.update(error="core_without_word_door")
        sys.stderr.write(
            f"{PREFIX} this opt_core version does not support kernel selection (dit_rows.set_apb_word not "
            f"found). Ignoring {w!r}.\n"
        )
        return None
    DR.set_apb_word(w, source=src)
    STATE.update(word=w, source=src)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(f"{PREFIX} pair-bias attention dispatcher set to {w} (source={src})\n")
    return w


def census_word() -> str:
    return f"word={STATE['word'] or 'none'} word_source={STATE['source']}"
