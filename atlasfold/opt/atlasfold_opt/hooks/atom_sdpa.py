"""Fused SDPA for the windowed atom attention of the diffusion denoiser.

Wraps Attention.forward (attention.py L42-100) and runs supported rank-5 calls through fused SDPA.
Other calls go to the wrapped forward unchanged. Outputs are close to upstream's but not
bit-identical.
"""

from __future__ import annotations

import os

from . import Installed, kernel_error, rebind, size_gated

NAME = "LOCAL.atlasfold.atom_sdpa"
ENV = "AFO_ATOM_SDPA"
TARGET = "atlasfold.model.network.attention"
EXPECTED = ("disabled", "rank", "high_precision", "kv_lead", "bias_form")
ALIGN = 16  # Pad the bias key dimension to a multiple of this so fused kernels accept its strides.
_STATE = {"override": None}


def enabled() -> bool:
    if _STATE["override"] is not None:
        return bool(_STATE["override"])
    return os.environ.get(ENV, "1") != "0"


PROBE_SHAPE = (8, 2, 56, 168, 48)  # (windows, heads, queries, keys, head_dim)


def probe() -> dict:
    """Report whether a fused SDPA backend accepts the windowed fp32 call."""
    try:
        import torch
        import torch.nn.functional as Fn
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception as e:  # noqa: BLE001
        return {
            "kernel": "sdpa_fused_fp32_window",
            "ok": None,
            "reason": f"torch.nn.attention unavailable: {type(e).__name__}",
        }
    if not torch.cuda.is_available():
        return {"kernel": "sdpa_fused_fp32_window", "ok": None, "routed": None, "resolved": None, "reason": "no_cuda"}
    W, H, Lq, Lk, D = PROBE_SHAPE
    try:
        q = torch.randn(W, H, Lq, D, device="cuda")
        k = torch.randn(W, H, Lk, D, device="cuda")
        v = torch.randn_like(k)
        Lkp = -(-Lk // ALIGN) * ALIGN
        bias = torch.randn(W, H, Lq, Lkp, device="cuda")[..., :Lk]
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        torch.cuda.synchronize()
        return {
            "kernel": "sdpa_fused_fp32_window",
            "ok": True,
            "routed": True,
            "resolved": "torch.sdpa[efficient|cudnn]",
            "reason": None,
        }
    except Exception as e:  # noqa: BLE001
        return {
            "kernel": "sdpa_fused_fp32_window",
            "ok": False,
            "routed": False,
            "resolved": None,
            "reason": f"{type(e).__name__}: {str(e)[:160]}",
        }


def windowed_sdpa(Fn, q6, k6, v6, bias6, pin):
    """Run fused SDPA over the windows.

    q6 [B, N, W, H, Lq, D], k6 and v6 [B, N, W, H, Lk, D]. Returns [B, N, W, Lq, H*D].
    """
    import torch

    B, N, W, H, Lq, D = q6.shape
    Nb = bias6.shape[1]
    rows = []
    with pin:
        for b in range(B):
            outs = [
                Fn.scaled_dot_product_attention(q6[b, n], k6[b, n], v6[b, n], attn_mask=bias6[b, n if Nb == N else 0])
                for n in range(N)
            ]
            rows.append(torch.stack(outs, 0))  # [N, W, H, Lq, D]
    out = rows[0].unsqueeze(0) if B == 1 else torch.stack(rows, 0)  # [B, N, W, H, Lq, D]
    return out.permute(0, 1, 2, 4, 3, 5).reshape(B, N, W, Lq, H * D)


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    import torch
    import torch.nn.functional as Fn
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from opt_core.counters import Ledger

    try:
        att = importlib.import_module(TARGET)
    except Exception as e:  # noqa: BLE001
        return Installed("atom_sdpa", False, reason=f"import:{TARGET}:{type(e).__name__}")
    cls = att.Attention
    stock = cls.forward
    ledger = Ledger(
        NAME, impl=f"torch.sdpa(fused,windowed)@{torch.__version__.split('+')[0]}", origin="kit", expected=EXPECTED
    )
    FUSED = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]

    def forward(self, a_q, a_k, mask, pair_bias):
        if not enabled():
            ledger.fallback("disabled")
            return stock(self, a_q, a_k, mask, pair_bias)
        if a_q.dim() != 5 or a_k.dim() != 5:
            ledger.fallback("rank")
            return stock(self, a_q, a_k, mask, pair_bias)
        if self.use_high_precision:
            ledger.fallback("high_precision")
            return stock(self, a_q, a_k, mask, pair_bias)
        B, N, W, Lq, _ = a_q.shape
        Lk = a_k.shape[-2]
        if tuple(a_k.shape[:3]) != (B, N, W):
            ledger.fallback("kv_lead")
            return stock(self, a_q, a_k, mask, pair_bias)
        H, D = self.num_heads, self.head_dim
        mb = None if mask is None else ((~mask).unsqueeze(-3))
        pb = pair_bias
        ok = (
            (
                mb is None
                or (
                    mb.dim() == 6
                    and mb.shape[0] == B
                    and mb.shape[1] in (1, N)
                    and mb.shape[2] == W
                    and mb.shape[4] in (1, Lq)
                    and mb.shape[5] == Lk
                )
            )
            and (
                pb is None
                or (
                    pb.dim() == 6
                    and pb.shape[0] == B
                    and pb.shape[1] in (1, N)
                    and pb.shape[2] == W
                    and pb.shape[3] in (1, H)
                    and pb.shape[4] in (1, Lq)
                    and pb.shape[5] == Lk
                )
            )
            and not (mb is None and pb is None)
        )
        if not ok:
            ledger.fallback("bias_form")
            return stock(self, a_q, a_k, mask, pair_bias)
        q = self.linear_q(a_q)
        k, v = self.linear_k(a_k), self.linear_v(a_k)
        q6 = q.view(B, N, W, Lq, H, D).permute(0, 1, 2, 4, 3, 5)
        k6 = k.view(B, N, W, Lk, H, D).permute(0, 1, 2, 4, 3, 5)
        v6 = v.view(B, N, W, Lk, H, D).permute(0, 1, 2, 4, 3, 5)
        Nb = max(1 if mb is None else mb.shape[1], 1 if pb is None else pb.shape[1])
        Lkp = -(-Lk // ALIGN) * ALIGN
        buf = torch.empty((B, Nb, W, H, Lq, Lkp), dtype=q.dtype, device=q.device)
        bias6 = buf[..., :Lk]  # Slicing the padded buffer keeps strides aligned for any Lk.
        if mb is not None and pb is not None:
            # Upstream's two bias statements, summed once.
            torch.add(mb.to(q.dtype) * (-self.inf), pb.to(q.dtype), out=bias6)
        elif pb is not None:
            bias6.copy_(pb.to(q.dtype).expand(B, Nb, W, H, Lq, Lk))
        else:
            bias6.copy_((mb.to(q.dtype) * (-self.inf)).expand(B, Nb, W, H, Lq, Lk))
        try:
            out = windowed_sdpa(Fn, q6, k6, v6, bias6, sdpa_kernel(FUSED))
        except RuntimeError as e:
            kernel_error("atom_sdpa", e)
            ledger.fallback("no_fused_backend")
            return stock(self, a_q, a_k, mask, pair_bias)
        ledger.serve(f"W{W}xN{N}x{Lq}x{Lk}")
        return out

    forward.__qualname__ = "Attention.forward[atlasfold_opt:atom_sdpa]"
    rebind(cls, "forward", forward, stock)
    return Installed(
        "atom_sdpa",
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[size_gated(ledger)],
        facts={"impl": getattr(ledger, "impl", None), "env": os.environ.get(ENV, "1"), "ledger": ledger},
    )
