"""Move distogram logits to host memory as soon as they are produced.

This frees GPU memory during sampling and the confidence head.
"""

from __future__ import annotations

import torch

from opt_core.counters import Ledger

from . import Installed

NAME = "LOCAL.atlasfold.distogram_offload"


def install(mode: str, tag: str, settings: dict):
    from atlasfold.model.network import distogram_head as DH

    ledger = Ledger(NAME, impl="logits.to(cpu,pinned)", origin="kit", expected=("not_cuda",))
    stock = DH.DistogramHead.forward

    def forward(self, z, *a, **k):
        out = stock(self, z, *a, **k)
        lg = out.get("logits") if isinstance(out, dict) else None
        if isinstance(lg, torch.Tensor) and lg.is_cuda:
            # Pin only logits of at most 1 GiB, since torch keeps freed pinned memory until exit.
            host = torch.empty(lg.shape, dtype=lg.dtype, device="cpu", pin_memory=lg.nbytes <= 1 << 30)
            host.copy_(lg, non_blocking=False)
            out["logits"] = host
            del lg
            ledger.serve("L%d" % out["logits"].shape[-2])
        else:
            ledger.fallback("not_cuda")
        return out

    forward.__wrapped_stock__ = stock
    DH.DistogramHead.forward = forward
    return Installed("distogram_offload", True, lines=[lambda: ledger.line(tag)], gates=[ledger.gate])
