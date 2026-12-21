"""Speed up two attention contractions by using torch.einsum instead of opt_einsum.

By default, apply() first checks that both backends give bit-identical results on sample inputs.
Other torch or opt_einsum versions may choose different kernels, so keep this check.
"""

import torch

ROUTE_TO_TORCH = {"bijh,bkjhd->bikhd", "bsqhd,bskhd->bqkh"}
STATS = dict(torch_routed=0, opt_einsum=0)
_oe = None


def _dispatch(eq, *ops, **kw):
    if eq in ROUTE_TO_TORCH and not kw:
        STATS["torch_routed"] += 1
        return torch.einsum(eq, *ops)
    STATS["opt_einsum"] += 1
    return _oe(eq, *ops, **kw)


def live_check(device="cuda"):
    """Return (ok, rows) from a bitwise comparison of both backends on sample inputs."""
    import rfdiffusion.Attention_module as AM

    oe = AM.einsum if _oe is None else _oe
    rows, ok = [], True
    g = torch.Generator(device=device).manual_seed(0)
    for L in (64, 195, 291):
        a = torch.softmax(torch.randn(1, L, L, 4, device=device, generator=g), dim=-2)
        v = torch.randn(1, L, L, 4, 32, device=device, generator=g)
        r1 = oe("bijh,bkjhd->bikhd", a, v)
        r2 = torch.einsum("bijh,bkjhd->bikhd", a, v)
        q = torch.randn(1, 1, L, 8, 32, device=device, generator=g)
        k = torch.randn(1, 1, L, 8, 32, device=device, generator=g)
        s1 = oe("bsqhd,bskhd->bqkh", q, k)
        s2 = torch.einsum("bsqhd,bskhd->bqkh", q, k)
        b1, b2 = bool(torch.equal(r1, r2)), bool(torch.equal(s1, s2))
        rows.append(dict(L=L, av_bitwise=b1, qk_bitwise=b2))
        ok = ok and b1 and b2
    return ok, rows


def apply(require_live_check=True):
    global _oe
    import rfdiffusion.Attention_module as AM
    from opt_einsum import contract

    if AM.einsum is _dispatch:
        return "already applied"
    assert AM.einsum is contract, "Attention_module.einsum is not opt_einsum.contract (another patch active?)"
    _oe = AM.einsum
    if require_live_check:
        ok, rows = live_check()
        if not ok:
            _oe = None
            raise RuntimeError(
                "torch.einsum and opt_einsum give different results with these package versions "
                f"({rows}). Use --mode off."
            )
    AM.einsum = _dispatch
    return "True"


def stats():
    return dict(STATS)
