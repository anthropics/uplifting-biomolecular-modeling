"""Run the denoiser's atom attention encoder and decoder under 16-bit autocast.

The autocast dtype comes from diffusion_fp16. The relative position encoding runs with autocast off.
Set AFO_ATOM_BF16=0 to disable. Install after atom_tf32, atom_sdpa, atom_kdedup and sampler_hoist,
so hoisted work also runs under autocast.
"""

from __future__ import annotations

import contextlib
import os

import torch

from . import Installed, rebind, size_gated

NAME = "LOCAL.atlasfold.atom_bf16"
ENV = "AFO_ATOM_BF16"
TARGET = "atlasfold.model.network.atom_attention"
PRODUCER = "atlasfold.model.network.rel_pos_encoding"
EXPECTED = ("disabled", "cpu")
_STATE = {"depth": 0, "override": None, "dtype": None}  # `dtype` is set by diffusion_fp16 while it samples.


def enabled() -> bool:
    if _STATE["override"] is not None:
        return bool(_STATE["override"])
    return os.environ.get(ENV, "1") != "0"


@contextlib.contextmanager
def window(device_type: str = "cuda"):
    """Enter 16-bit autocast, tracking depth for the relative position guard."""
    _STATE["depth"] += 1
    try:
        with torch.autocast(device_type=device_type, dtype=_STATE["dtype"]):
            yield
    finally:
        _STATE["depth"] -= 1


def _device_of(args, kwargs, default: str = "cuda") -> str:
    """Return the device type of the first tensor argument, searching dicts too."""
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, torch.Tensor):
            return a.device.type
        if isinstance(a, dict):
            for v in a.values():
                if isinstance(v, torch.Tensor):
                    return v.device.type
    return default


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    from opt_core.counters import Ledger

    try:
        AA = importlib.import_module(TARGET)
        RP = importlib.import_module(PRODUCER)
    except Exception as e:  # noqa: BLE001
        return Installed("atom_bf16", False, reason=f"import:{type(e).__name__}")
    ledger = Ledger(NAME, impl="autocast(AtomAttentionStack.forward)", origin="kit", expected=EXPECTED)
    ledger.set("guard_relpos", 0)
    cls = AA.AtomAttentionStack
    stock = cls.forward

    def forward(self, batch, q, *args, **kwargs):
        if not enabled() or (q.is_cuda and not _STATE["dtype"]):
            ledger.fallback("disabled")
            return stock(self, batch, q, *args, **kwargs)
        if q.device.type != "cuda":
            ledger.fallback("cpu")
            return stock(self, batch, q, *args, **kwargs)
        with window(q.device.type):
            out = stock(self, batch, q, *args, **kwargs)
        ledger.serve("capture" if torch.cuda.is_current_stream_capturing() else "eager")
        return out if out.dtype == q.dtype else out.to(q.dtype)

    forward.__qualname__ = "AtomAttentionStack.forward[atlasfold_opt:atom_bf16]"
    rebind(cls, "forward", forward, stock)

    rp_cls = RP.AtomRelativePositionEncoding
    rp_stock = rp_cls.forward

    def rp_forward(self, *args, **kwargs):
        # Keep coordinate-derived atom offsets at the caller's precision, with autocast off.
        if _STATE["depth"] > 0:
            dev = _device_of(args, kwargs)
            if torch.is_autocast_enabled(dev):
                ledger.count("guard_relpos")
                with torch.autocast(device_type=dev, enabled=False):
                    return rp_stock(self, *args, **kwargs)
        return rp_stock(self, *args, **kwargs)

    rp_forward.__qualname__ = "AtomRelativePositionEncoding.forward[atlasfold_opt:atom_bf16.guard]"
    rebind(rp_cls, "forward", rp_forward, rp_stock)

    def restore() -> None:
        if getattr(cls.forward, "__wrapped_stock__", None) is stock:
            setattr(cls, "forward", stock)
        if getattr(rp_cls.forward, "__wrapped_stock__", None) is rp_stock:
            setattr(rp_cls, "forward", rp_stock)

    def line():
        ev = {}
        if not enabled():
            ev["switch"] = f"{ENV}=0"
        return ledger.line(tag, **ev)

    return Installed(
        "atom_bf16",
        True,
        lines=[line],
        gates=[size_gated(ledger)],
        facts={
            "impl": getattr(ledger, "impl", None),
            "env": os.environ.get(ENV, "1"),
            "ledger": ledger,
            "restore": restore,
        },
    )
