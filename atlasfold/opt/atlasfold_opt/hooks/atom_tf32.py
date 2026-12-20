"""Use TF32 matmuls in the atom-attention encoder and decoder of the diffusion module.

Set AFO_ATOM_TF32=0 to disable. CUDA graphs keep the TF32 setting they were captured with.
"""

from __future__ import annotations

import contextlib
import os

import torch

from . import Installed, rebind, size_gated

NAME = "LOCAL.atlasfold.atom_tf32"
ENV = "AFO_ATOM_TF32"
TARGET = "atlasfold.model.network.atom_attention"
PRODUCER = "atlasfold.model.network.rel_pos_encoding"
EXPECTED = ("disabled", "cpu", "cc<8")
# `override` is True or False to force this optimization on or off, or None to read AFO_ATOM_TF32.
_STATE = {"depth": 0, "override": None}


def enabled() -> bool:
    if _STATE["override"] is not None:
        return bool(_STATE["override"])
    return os.environ.get(ENV, "1") != "0"


@contextlib.contextmanager
def window(on: bool = True):
    """Set allow_tf32 to `on` for the body, then restore the previous value."""
    M = torch.backends.cuda.matmul
    prev = M.allow_tf32
    M.allow_tf32 = bool(on)
    _STATE["depth"] += 1 if on else 0
    try:
        yield prev
    finally:
        if on:
            _STATE["depth"] -= 1
        M.allow_tf32 = prev


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    from opt_core.counters import Ledger

    try:
        AA = importlib.import_module(TARGET)
        RP = importlib.import_module(PRODUCER)
    except Exception as e:  # noqa: BLE001
        return Installed("atom_tf32", False, reason=f"import:{type(e).__name__}")
    cc_ok = bool(torch.cuda.is_available()) and torch.cuda.get_device_capability(0)[0] >= 8
    ledger = Ledger(NAME, impl="cublas.allow_tf32(AtomAttentionStack.forward)", origin="kit", expected=EXPECTED)
    cls = AA.AtomAttentionStack
    stock = cls.forward

    def forward(self, batch, q, *args, **kwargs):
        if not enabled():
            ledger.fallback("disabled")
            return stock(self, batch, q, *args, **kwargs)
        if q.device.type != "cuda":
            ledger.fallback("cpu")
            return stock(self, batch, q, *args, **kwargs)
        if not cc_ok:
            ledger.fallback("cc<8")
            return stock(self, batch, q, *args, **kwargs)
        already = getattr(matmul := torch.backends.cuda.matmul, "fp32_precision", None) == "tf32" or matmul.allow_tf32
        # Setting allow_tf32 again could change float32_matmul_precision from 'medium' to 'high'.
        with contextlib.nullcontext() if already else window(True):
            out = stock(self, batch, q, *args, **kwargs)
        ledger.serve("capture" if torch.cuda.is_current_stream_capturing() else "eager")
        return out

    forward.__qualname__ = "AtomAttentionStack.forward[atlasfold_opt:atom_tf32]"
    rebind(cls, "forward", forward, stock)

    rp_cls = RP.AtomRelativePositionEncoding
    rp_stock = rp_cls.forward

    def rp_forward(self, *args, **kwargs):
        # Disable TF32 for the relative position encoding if atom attention enabled it.
        if _STATE["depth"] > 0 and torch.backends.cuda.matmul.allow_tf32:
            ledger.count("guard_relpos")
            with window(False):
                return rp_stock(self, *args, **kwargs)
        return rp_stock(self, *args, **kwargs)

    rp_forward.__qualname__ = "AtomRelativePositionEncoding.forward[atlasfold_opt:atom_tf32.guard]"
    rebind(rp_cls, "forward", rp_forward, rp_stock)
    return Installed(
        "atom_tf32",
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[size_gated(ledger)],
        facts={
            "impl": getattr(ledger, "impl", None),
            "env": os.environ.get(ENV, "1"),
            "cc_ok": cc_ok,
            "ledger": ledger,
        },
    )
