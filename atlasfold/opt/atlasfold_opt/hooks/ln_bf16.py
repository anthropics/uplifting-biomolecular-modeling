"""Run bf16 LayerNorm as a single kernel without fp32 casts.

Replaces `atlasfold.model.network.primitives.normalization:LayerNorm.forward` (normalization.py
L31-43). CPU and non-bf16 inputs use upstream. Torch 2.7 rejects bf16 inputs with fp32 weights, so
those calls also use upstream.

With bf16 inputs and weights, torch's CUDA LayerNorm computes the row statistics in fp32 in-kernel,
applies the affine in fp32 and rounds once to bf16, the same arithmetic as upstream. Results are
bit-identical on torch 2.7.1+cu128 (`vectorized_layer_norm_kernel`). This is a property of that
build, not of LayerNorm in general.
"""

from . import Installed, rebind, size_gated

TARGET = "atlasfold.model.network.primitives.normalization"
EXPECTED = ("fp32_input", "fp32_params", "cpu")


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    import torch
    import torch.nn.functional as Fn
    from opt_core.counters import Ledger

    try:
        nm = importlib.import_module(TARGET)
    except Exception as e:  # noqa: BLE001
        return Installed("ln_bf16", False, reason=f"import:{TARGET}:{type(e).__name__}")
    cls = nm.LayerNorm
    stock = cls.forward
    ledger = Ledger(
        "LOCAL.atlasfold.ln_bf16",
        impl=f"F.layer_norm(bf16)@{torch.__version__.split('+')[0]}",
        origin="kit",
        expected=EXPECTED,
    )
    bf16 = torch.bfloat16

    def forward(self, x):
        if not x.is_cuda:
            ledger.fallback("cpu")
            return stock(self, x)
        if x.dtype != bf16:
            ledger.fallback("fp32_input")
            return stock(self, x)
        w, b = self.weight, self.bias
        if (w is not None and w.dtype != bf16) or (b is not None and b.dtype != bf16):
            ledger.fallback("fp32_params")
            return stock(self, x)
        ledger.serve(f"C{self.normalized_shape}")
        with torch.autocast("cuda", enabled=False):  # Keep autocast from upcasting the inputs to fp32.
            return Fn.layer_norm(x, (self.normalized_shape,), w, b, self.eps)

    forward.__qualname__ = "LayerNorm.forward[atlasfold_opt:ln_bf16]"
    rebind(cls, "forward", forward, stock)
    return Installed(
        "ln_bf16",
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[size_gated(ledger)],
        facts={"impl": getattr(ledger, "impl", None)},
    )
