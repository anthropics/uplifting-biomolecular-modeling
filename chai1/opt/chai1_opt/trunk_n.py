"""Run the Chai-1 trunk on the unpadded tokens, rounded up to a multiple of 64.

Outputs are zero-padded back to the crop size and differ slightly from upstream's. This relies on
every consumer of the trunk outputs masking the padded positions.
"""

import sys
from typing import Optional

__all__ = ["NAME", "GRID", "STRATEGY", "EXPECTED_FALLBACKS", "new_ledger", "TrunkN", "reclass"]
NAME = "trunk_n"
GRID = 64
STRATEGY = "LOCAL.chai1.trunk_n"
EXPECTED_FALLBACKS = ("no_pad", "layout")
TAG = "[chai1-opt]"
# Token dims of each token-indexed input to `Trunk.forward`.
TOKEN_DIMS = {
    "token_single_trunk_initial_repr": (1,),
    "token_single_trunk_repr": (1,),
    "token_single_mask": (1,),
    "token_pair_trunk_initial_repr": (1, 2),
    "token_pair_trunk_repr": (1, 2),
    "token_pair_mask": (1, 2),
    "msa_input_feats": (2,),
    "msa_mask": (2,),
    "template_input_feats": (2, 3),
    "template_input_masks": (2, 3),
}


def new_ledger(expected=EXPECTED_FALLBACKS):
    from opt_core.counters import Ledger

    class TrunkNLedger(Ledger):  # Let gate() pass even if every call used the full crop size.
        def gate(self, name=None, *, require_served=False):
            return Ledger.gate(self, name, require_served=require_served)

    return TrunkNLedger(STRATEGY, impl="chai1_opt.trunk_n", origin="kit", expected=tuple(expected))


class TrunkN:
    """Decide per trunk call whether to narrow inputs to the unpadded tokens."""

    def __init__(self, ledger, grid: int = GRID):
        self.ledger, self.grid = ledger, int(grid)
        self.calls = {"served": 0, "no_pad": 0, "layout": 0}
        self.last = None
        self._mask_ref = None  # Cache for _live(), to avoid repeated GPU syncs.

    chai1_opt_lever = NAME

    def describe(self) -> dict:
        return {
            "grid": self.grid,
            "last": (f"N{self.last[0]}->{self.last[1]} live={self.last[2]}" if self.last else "none"),
            "calls": dict(self.calls),
        }

    def _live(self, mask):
        ref = self._mask_ref
        if ref is not None and ref[0] is mask:
            return ref[1], ref[2]
        m = mask if mask.dim() == 1 else mask.reshape(-1, mask.shape[-1]).any(0)
        n_live = int(m.sum().item())
        leading = bool(m[:n_live].all().item()) if n_live else True
        self._mask_ref = (mask, n_live, leading)
        return n_live, leading

    def plan(self, kw: dict):
        import torch

        mask = kw.get("token_single_mask")
        pm = kw.get("token_pair_mask")
        if mask is None or pm is None or not torch.is_tensor(mask) or mask.dim() != 2:
            self.ledger.fallback("layout")
            self.calls["layout"] += 1
            return None
        N = int(mask.shape[1])
        n_live, leading = self._live(mask)
        n2 = min(N, max(self.grid, -(-n_live // self.grid) * self.grid))
        if n2 >= N:
            self.ledger.fallback("no_pad")
            self.calls["no_pad"] += 1
            return None
        if not leading:
            self.ledger.fallback("layout")
            self.calls["layout"] += 1
            return None
        for k, dims in TOKEN_DIMS.items():  # Fall back if any token dim differs from the crop size.
            v = kw.get(k)
            if v is None:
                continue
            if not torch.is_tensor(v) or any(d >= v.dim() or int(v.shape[d]) != N for d in dims):
                self.ledger.fallback("layout")
                self.calls["layout"] += 1
                return None
        return _Plan(self, N, n2, n_live)


class _Plan:
    def __init__(self, owner, N, n2, n_live):
        self.owner, self.N, self.n, self.n_live = owner, N, n2, n_live

    def narrow(self, kw: dict) -> dict:
        out = dict(kw)
        for k, dims in TOKEN_DIMS.items():
            v = kw.get(k)
            if v is None:
                continue
            for d in dims:
                v = v.narrow(d, 0, self.n)
            out[k] = v.contiguous()
        return out

    def pad(self, outs):
        import torch.nn.functional as F

        s, z = outs[0], outs[1]
        p = self.N - self.n
        s = F.pad(s, (0, 0, 0, p))
        z = F.pad(z, (0, 0, 0, p, 0, p))
        o = self.owner
        o.ledger.serve(f"N{self.N}->{self.n}")
        o.calls["served"] += 1
        o.last = (self.N, self.n, self.n_live)
        return (s, z) + tuple(outs[2:])


def reclass(tw, impl: TrunkN):
    """Patch the trunk wrapper to narrow its inputs and pad outputs back to the crop."""
    base = type(tw)
    if getattr(base, "_chai1_trunk_n", False):
        return tw

    class TrunkNWrapper(base):
        _chai1_trunk_n = True

        def forward(self, crop_size, *, return_on_cpu=False, move_to_device=None, **kw):
            if move_to_device is not None:
                kw = {k: (v.to(move_to_device) if hasattr(v, "to") else v) for k, v in kw.items()}
            plan = impl.plan(kw)
            if plan is None:
                return base.forward(self, crop_size, return_on_cpu=return_on_cpu, move_to_device=None, **kw)
            out = base.forward(self, crop_size, return_on_cpu=False, move_to_device=None, **plan.narrow(kw))
            out = plan.pad(out)
            return tuple(o.cpu() for o in out) if return_on_cpu else out

    TrunkNWrapper.__name__ = TrunkNWrapper.__qualname__ = "TrunkNWrapper"
    tw.__class__ = TrunkNWrapper
    return tw
