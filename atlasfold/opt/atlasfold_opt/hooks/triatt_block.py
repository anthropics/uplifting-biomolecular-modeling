"""Fused triangle attention for atlasfold.

Patches the forward of atlasfold's TriangleAttentionStartingNode / TriangleAttentionEndingNode
(triangle_update.py L291-399 / L402-515). The fused forward has a LayerNorm and projection prologue,
a flash attention core, and a gated output epilogue. Unsupported calls fall back to upstream.
"""

from typing import Optional

from . import Installed, kernel_error, rebind, trying
from . import pair_cells as PC

LEVER = "triatt_block"
NAME = "LOCAL.atlasfold.triatt_block"
TARGET = "atlasfold.model.network.primitives.triangle_update"
# (class name, is ending node)
CLASSES = (("TriangleAttentionStartingNode", False), ("TriangleAttentionEndingNode", True))
MIN_TOKENS = PC.MIN_TOKENS


def refusal(module, z, mask, kernel_backend: str = "cuequiv") -> Optional[str]:
    """Return why this call uses the upstream forward, or None."""
    import torch

    if kernel_backend != "cuequiv":
        return "backend_torch"
    if module.training:
        return "training"
    if not torch.is_tensor(z):
        return "rank"
    if z.dtype != torch.bfloat16:
        return "dtype:" + str(z.dtype).replace("torch.", "")
    if z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        return "rank"
    if int(module.channel) != PC.TRUNK_C or int(z.shape[-1]) != int(module.channel):
        return f"c:{int(z.shape[-1])}"
    if int(module.num_heads) != PC.TRUNK_H:
        return f"heads:{int(module.num_heads)}"
    N = int(z.shape[-2])
    if N < MIN_TOKENS:
        return "below_min_tokens"
    if not torch.is_tensor(mask) or mask.dim() != z.dim() - 1 or tuple(mask.shape[-2:]) != (N, N):
        return "mask-shape"
    if z.dim() == 4 and int(mask.shape[0]) not in (int(z.shape[0]), 1):
        return "mask-batch"
    if not z.is_cuda:
        return "cpu"
    return None


def weights(module):
    """Pack the module's weights for the fused kernel once and cache them."""
    W = getattr(module, "_afo_triatt_w", None)
    if W is None:
        from opt_core.attn import pair_fused as PF

        for name in ("linear_qkv", "linear_bias", "linear_g", "linear_out"):
            if getattr(getattr(module, name), "bias", None) is not None:
                raise PF.Unsupported("bias:" + name)
        C = int(module.channel)
        w = module.linear_qkv.weight
        W = PF.pack_triattn_weights(
            ln_w=module.layernorm.weight,
            ln_b=module.layernorm.bias,
            w_q=w[0:C],
            w_k=w[C : 2 * C],
            w_v=w[2 * C : 3 * C],
            w_g=module.linear_g.weight,
            w_b=module.linear_bias.weight,
            w_o=module.linear_out.weight,
            b_o=None,
            n_heads=int(module.num_heads),
            head_dim=int(module.channel_hidden),
            eps=float(module.layernorm.eps),
            device=w.device,
        )
        module._afo_triatt_w = W
    return W


def key_mask(m3, ending: bool, ledger=None):
    """Return the key mask, as a contiguous transposed copy for the ending node.

    The attention kernel reads a transposed mask view more slowly.
    """
    if not ending:
        return m3
    if ledger is not None:
        ledger.count("mask_copies")
    return m3.transpose(-1, -2)[:, :, None, None, :].contiguous()


STATE = {"ledger": None}


def note_served(shape: str, ending: bool) -> None:
    """Count a fused call made outside the patched forward."""
    L = STATE["ledger"]
    if L is not None:
        L.serve(shape)
        if ending:
            L.count("feed_strided")


def fused_call(PF, module, z4, m3, ending: bool, residual: bool, ledger, shape: str):
    """Run one fused triangle-attention block.

    With residual=True, the epilogue adds the update to z4 in place. Returns (output, rejection
    reason, exception type name), and output is None if the call was rejected or raised.
    """
    word = err = None
    u = None
    km = key_mask(m3, ending, ledger)
    core = PC.core_pick(module, z4, ending)
    try:
        trying(LEVER, z4.shape)
        u = PF.tri_attn_block(
            z4, weights(module), km, ending=ending, residual=residual, impl=PC.IMPL, core=core, ln=PC.LN
        )
    except PF.Unsupported as e:
        word = e.reason
    except Exception as e:  # noqa: BLE001
        err = kernel_error(LEVER, e)
    if core != PC.CORE and word is None and err is None:
        PC.core_result(core, "served", None, shape)
    return (u if (word is None and err is None) else None), word, err


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        tu = importlib.import_module(TARGET)
        import torch  # noqa: F401
        import opt_core
        from opt_core.attn import pair_fused as PF
        from opt_core.counters import Ledger
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}")
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"])
    PC.route(LEVER)
    cells = PC.verdict(LEVER)
    ledger = Ledger(
        NAME,
        impl=f"opt_core.attn.pair_fused.{PC.IMPL}+{PC.CORE}@{opt_core.__version__}",
        origin="core",
        min_tokens=MIN_TOKENS,
        expected=words,
    )
    PC.record(ledger, cells)
    for k in ("copies", "mask_copies", "feed_strided"):
        ledger.set(k, 0)
    STATE["ledger"] = ledger

    def make(cls_name: str, ending: bool, stock_forward):
        def forward(self, z, mask, kernel_backend: str = "torch"):
            why = refusal(self, z, mask, kernel_backend)
            if why is not None:
                ledger.fallback(why)
                return stock_forward(self, z, mask, kernel_backend=kernel_backend)
            z4 = z if z.dim() == 4 else z.unsqueeze(0)
            if z4.stride(-1) != 1:  # The prologue needs a unit channel stride.
                z4 = z4.contiguous()
                ledger.count("copies")
            m3 = mask if mask.dim() == 3 else mask.unsqueeze(0)
            if m3.shape[0] != z4.shape[0]:
                m3 = m3.expand(z4.shape[0], -1, -1)
            B, N = int(z4.shape[0]), int(z4.shape[-2])
            shape = f"{B}x{N}:{'end' if ending else 'start'}"
            u, word, err = fused_call(PF, self, z4, m3, ending, False, ledger, shape)
            if word is not None or err is not None:
                if word is not None:
                    ledger.fallback(word)
                else:
                    ledger.error(err)
                return stock_forward(self, z, mask, kernel_backend=kernel_backend)
            ledger.serve(shape)
            if ending:
                ledger.count("feed_strided")
            return u if z.dim() == 4 else u[0]

        forward.__qualname__ = f"{cls_name}.forward[atlasfold_opt:{LEVER}]"
        return forward

    for cls_name, ending in CLASSES:
        cls = getattr(tu, cls_name)
        stock = cls.forward
        rebind(cls, "forward", make(cls_name, ending, stock), stock)

    def line():
        served = dict(getattr(PF, "SERVED_CORES", {}) or {})
        ledger.set("cores", ",".join(f"{k}:{n}" for k, n in sorted(served.items())) or "none")
        PC.set_piece_words(ledger, PF)
        return ledger.line(tag)

    return Installed(
        LEVER,
        True,
        lines=[line],
        gates=[PC.gate_for(ledger, words)],
        facts={
            "impl": ledger.impl,
            "min_tokens": MIN_TOKENS,
            "classes": [c for c, _ in CLASSES],
            "ledger": ledger,
            **{k: cells[k] for k in ("served", "cells", "cell_rows", "settings", "reason")},
        },
    )
