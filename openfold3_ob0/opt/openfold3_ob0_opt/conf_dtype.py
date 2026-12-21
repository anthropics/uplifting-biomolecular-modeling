"""Optionally run OpenFold3's confidence heads under bf16 autocast.

Upstream runs them in fp32. Coordinates are unaffected, but confidence scores differ slightly. Log
lines start with `[openfold3_ob0-opt/conf_dtype]`.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
from typing import Optional, Tuple

TAG = "openfold3_ob0-opt/conf_dtype"
PREFIX = f"[{TAG}]"
ENV = "OPENFOLD3_OB0_OPT_CONF_DTYPE"
ENV_SOURCE = "OPENFOLD3_OB0_OPT_CONF_DTYPE_SOURCE"
WORDS: Tuple[str, ...] = ("bf16", "fp32")
SOURCES: Tuple[str, ...] = ("mode", "env")
UPSTREAM = "fp32"
TARGET = "openfold3.core.model.heads.head_modules"
ATTR = "AuxiliaryHeadsAllAtom.forward"

STATE: dict = {"installed": False, "word": None, "source": None, "calls": 0, "explicit": 0, "errors": []}
_LOCK = threading.Lock()
PATCH = None


def check_word(value: str) -> str:
    w = (value or "").strip().lower()
    if w not in WORDS:
        raise ValueError(f"{ENV}={value!r}: expected one of {'|'.join(WORDS)}")
    return w


def setting(environ=None) -> Tuple[Optional[str], Optional[str]]:
    """Return (dtype, source) from the environment, or (None, None) if unset."""
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV)
    if raw in (None, ""):
        return None, None
    src = (environ.get(ENV_SOURCE) or "env").strip().lower()
    return check_word(raw), (src if src in SOURCES else "env")


def torch_dtype(word: Optional[str] = None):
    """Return the torch dtype for `word`, or for the current setting if None."""
    import torch

    w = STATE["word"] if word is None else word
    return torch.bfloat16 if w == "bf16" else torch.float32


def head_dtypes(default_cast):
    """Return (cast_dtype, pairformer_dtype) for the confidence heads."""
    import torch

    with _LOCK:
        STATE["calls"] += 1
    if STATE["word"] == "bf16":
        return torch.bfloat16, torch.bfloat16
    return default_cast, torch.float32


def fragment(word: Optional[str], source: Optional[str]) -> Optional[str]:
    return None if word is None else f"conf_dtype={word} source={source}"


def _make_forward(orig):
    """Wrap `AuxiliaryHeadsAllAtom.forward` to run under bf16 autocast when gradients are off."""
    import torch

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(
            f"{PREFIX} installed: {ATTR} under torch.autocast(cuda, bfloat16) with pairformer_dtype=bfloat16 "
            f"(dtype=bf16 source={STATE['source']})\n"
        )

    def forward(self, *args, **kwargs):
        if torch.is_grad_enabled():
            return orig(self, *args, **kwargs)
        with _LOCK:
            STATE["calls"] += 1
            if kwargs.get("pairformer_dtype") is not None:
                STATE["explicit"] += 1
        if kwargs.get("pairformer_dtype") is None:
            kwargs["pairformer_dtype"] = torch.bfloat16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(self, *args, **kwargs)

    forward._of3ob0_conf_dtype = True
    forward.__wrapped__ = orig
    return forward


def install(environ=None) -> dict:
    """Patch the confidence heads if bf16 is configured, and return STATE."""
    global PATCH
    word, source = setting(environ)
    with _LOCK:
        STATE["word"], STATE["source"] = word or UPSTREAM, source or "-"
    if word == "bf16" and not STATE["installed"]:
        from opt_core import autoload as _core_autoload

        PATCH = _core_autoload.patch_attr_at_import(TARGET, ATTR, _make_forward, tag=TAG, name="conf_dtype")
        with _LOCK:
            STATE["installed"] = True
        from opt_core.report import print_status

        atexit.register(lambda: print_status(census_line()))
    return STATE


def uninstall() -> None:
    global PATCH
    if PATCH is not None:
        try:
            if PATCH.state == "installed" and PATCH.original is not None:
                mod = sys.modules.get(TARGET)
                owner = getattr(mod, ATTR.split(".")[0], None) if mod is not None else None
                if owner is not None:
                    setattr(owner, ATTR.split(".")[1], PATCH.original)
            PATCH.state = "disarmed"
        finally:
            from opt_core import autoload as _core_autoload

            _core_autoload._PATCHES.pop((TARGET, ATTR), None)
            PATCH = None
    with _LOCK:
        STATE.update(installed=False, word=None, source=None, calls=0, explicit=0, errors=[])


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=conf_dtype state={'on' if STATE['installed'] else 'off'} "
        f"dtype={STATE['word'] or UPSTREAM} source={STATE['source'] or '-'} calls={STATE['calls']} "
        f"explicit={STATE['explicit']}"
    )


def fallbacks() -> dict:
    return {}
