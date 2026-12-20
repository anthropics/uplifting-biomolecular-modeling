"""Hand the trunk's `s` and `z` to diffusion and confidence in bf16 rather than fp32.

Follows OpenFold3 0.4.1, as in projects/of3_all_atom/model.py 0.4.1 `run_trunk`. Coordinates can
differ slightly from upstream 0.5.0. In fp32 mode, `handoff` is upstream's code. Log lines start
with [openfold3_ob0-opt/z_dtype].
"""

from __future__ import annotations

import atexit
import functools
import os
import sys
import threading
from typing import Optional, Tuple

from . import conf_dtype as _CD

TAG = "openfold3_ob0-opt/z_dtype"
PREFIX = f"[{TAG}]"
ENV = "OPENFOLD3_OB0_OPT_Z_DTYPE"
ENV_SOURCE = "OPENFOLD3_OB0_OPT_Z_DTYPE_SOURCE"
WORDS: Tuple[str, ...] = _CD.WORDS
SOURCES: Tuple[str, ...] = _CD.SOURCES
UPSTREAM = "fp32"
OF3_041 = "bf16"
TARGET = "openfold3.projects.of3_all_atom.model"
ATTR = "OpenFold3.run_trunk"

STATE: dict = {"installed": False, "word": None, "source": None, "handoffs": 0, "in": None, "out": None, "errors": []}
_LOCK = threading.Lock()
PATCH = None


def check_word(value: str) -> str:
    w = (value or "").strip().lower()
    if w not in WORDS:
        raise ValueError(f"{ENV}={value!r}: expected one of {'|'.join(WORDS)}")
    return w


def setting(environ=None) -> Tuple[Optional[str], Optional[str]]:
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV)
    if raw in (None, ""):
        return None, None
    src = (environ.get(ENV_SOURCE) or "env").strip().lower()
    return check_word(raw), (src if src in SOURCES else "env")


def word() -> str:
    w = STATE["word"]
    if w is None:
        w = setting()[0]
    return w or UPSTREAM


def fragment(word_: Optional[str], source: Optional[str]) -> Optional[str]:
    return None if word_ is None else f"z_dtype={word_} source={source}"


def _dt(t) -> str:
    return str(getattr(t, "dtype", None)).rsplit(".", 1)[-1]


def handoff(s_input, s, z):
    """Return the trunk outputs unchanged in bf16 mode, or cast to fp32 otherwise."""
    w = word()
    out = (s_input, s, z) if w == "bf16" else (s_input.float(), s.float(), z.float())
    with _LOCK:
        STATE["handoffs"] += 1
        STATE["in"] = _dt(z)
        STATE["out"] = _dt(out[2])
    return out


def for_atoms(s):
    """Upcast bf16 `s` for the atom encoder.

    Without the upcast, bf16 rounding changes the predicted bond lengths.
    """
    return s.float() if _dt(s) == "bfloat16" else s


def _patch_atom_encoder() -> None:
    if embedder := getattr(
        sys.modules.get("openfold3.core.model.layers.sequence_local_atom_attention"), "NoisyPositionEmbedder", None
    ):

        @functools.wraps(orig := embedder.forward)
        def forward(*args, **kwargs):
            return orig(*args, **{name: for_atoms(x) if name == "si_trunk" else x for name, x in kwargs.items()})

        embedder.forward = forward


def _make_run_trunk(orig):
    """Wrap `OpenFold3.run_trunk` to cast `s` and `z` to bf16 when grad mode is off."""
    import torch

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(
            f"{PREFIX} installed: {ATTR} passes s and z to the diffusion sampler in bfloat16, as OpenFold3 0.4.1 "
            f"does (dtype=bf16 source={STATE['source']})\n"
        )

    def run_trunk(self, *args, **kwargs):
        if torch.is_grad_enabled():
            return orig(self, *args, **kwargs)
        s_input, s, z = orig(self, *args, **kwargs)
        # Keep `s_input` in fp32 because the noise schedule uses its dtype.
        out = (s_input, s.to(torch.bfloat16), z.to(torch.bfloat16))
        with _LOCK:
            STATE["handoffs"] += 1
            STATE["in"] = _dt(z)
            STATE["out"] = _dt(out[2])
        return out

    run_trunk._of3ob0_z_dtype = True
    run_trunk.__wrapped__ = orig
    _patch_atom_encoder()
    return run_trunk


def install(environ=None) -> dict:
    """Patch `OpenFold3.run_trunk` if `OPENFOLD3_OB0_OPT_Z_DTYPE` is bf16, and return STATE.

    Idempotent.
    """
    global PATCH
    w, source = setting(environ)
    with _LOCK:
        STATE["word"], STATE["source"] = w or UPSTREAM, source or "-"
    if w == "bf16" and not STATE["installed"]:
        from opt_core import autoload as _core_autoload

        prior = _core_autoload._PATCHES.get((TARGET, ATTR))
        # Drop the old patch if the model module was unloaded, so a re-import gets patched again.
        if prior is not None and prior.state == "installed" and sys.modules.get(TARGET) is None:
            _core_autoload._PATCHES.pop((TARGET, ATTR), None)
        PATCH = _core_autoload.patch_attr_at_import(TARGET, ATTR, _make_run_trunk, tag=TAG, name="z_dtype")
        with _LOCK:
            STATE["installed"] = True
        from opt_core.report import print_status

        atexit.register(lambda: print_status(census_line()))
    return STATE


def uninstall() -> None:
    global PATCH
    if PATCH is not None:
        try:
            if PATCH.state == "installed" and sys.modules.get(TARGET) is not None:
                PATCH.restore()
            else:
                PATCH.disarm()
            PATCH.state = "disarmed"
        finally:
            from opt_core import autoload as _core_autoload

            _core_autoload._PATCHES.pop((TARGET, ATTR), None)
            PATCH = None
    with _LOCK:
        STATE.update(installed=False, word=None, source=None, handoffs=0, **{"in": None, "out": None}, errors=[])


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=z_dtype state={'on' if STATE['installed'] else 'off'} dtype={STATE['word'] or UPSTREAM} "
        f"source={STATE['source'] or '-'} handoffs={STATE['handoffs']} in={STATE['in'] or '-'} "
        f"out={STATE['out'] or '-'}"
    )


def fallbacks() -> dict:
    return {}
