"""Use SDPA in AtlasLM on long sequences when attention logits are requested.

Replaces AtlasLM MultiHeadAttention.forward (atlaslm/layers/attention.py L75-113). The logits are
computed as upstream does. Only softmax(logits) @ v changes, so outputs may differ slightly.
"""

from . import Installed, size_gated, rebind

TARGET = "atlaslm.layers.attention"


MIN_TOKENS = int(__import__('os').environ.get('AFO_LM_SDPA_MIN_TOKENS', '1000'))


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    import torch
    import torch.nn.functional as Fn
    from opt_core.counters import Ledger

    try:
        am = importlib.import_module(TARGET)
    except Exception as e:  # noqa: BLE001
        return Installed("lm_sdpa", False, reason=f"import:{TARGET}:{type(e).__name__}")
    cls = am.MultiHeadAttention
    stock = cls.forward
    ledger = Ledger(
        "LOCAL.atlasfold.lm_sdpa",
        impl=f"torch.sdpa@{torch.__version__.split('+')[0]}",
        origin="kit",
        min_tokens=MIN_TOKENS,
        expected=("no_logits_requested", "below_min_tokens"),
    )

    def forward(self, x, seq_id=None, pos_id=None, return_attn: bool = False, return_attn_logits: bool = False):
        if return_attn or not return_attn_logits:
            ledger.fallback("no_logits_requested")
            return stock(self, x, seq_id, pos_id, return_attn, return_attn_logits)
        B, L, D = x.shape
        if L < MIN_TOKENS:  # Upstream is faster on short sequences.
            ledger.fallback("below_min_tokens")
            return stock(self, x, seq_id, pos_id, return_attn, return_attn_logits)
        H, Dh = self.n_heads, self.d_head
        q, k, v = self.layernorm_qkv(x).chunk(3, dim=-1)
        q, k = self.q_ln(q).to(q.dtype), self.k_ln(k).to(k.dtype)
        q, k, v = map(lambda t: t.view(B, L, H, Dh), (q, k, v))
        q, k = self.rotary(q, k, pos_id)
        q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))
        mask = (seq_id.unsqueeze(-1) == seq_id.unsqueeze(-2)).unsqueeze(1) if seq_id is not None else None
        q = q * Dh**-0.5
        a = torch.matmul(q, k.transpose(-2, -1))  # Same GEMM as upstream, since AtlasFold consumes these logits.
        if mask is not None:
            a.masked_fill_(~mask, float("-inf"))
        # Avoids materializing the [B, H, L, L] probabilities.
        out = Fn.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        ledger.serve(f"L{L}xH{H}xD{Dh}")
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.out_proj(out), a

    forward.__qualname__ = "MultiHeadAttention.forward[atlasfold_opt:lm_sdpa]"
    rebind(cls, "forward", forward, stock)
    return Installed(
        "lm_sdpa",
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[size_gated(ledger)],
        facts={"impl": getattr(ledger, "impl", None)},
    )
