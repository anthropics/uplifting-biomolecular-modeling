"""Fold triangle attention and pair transition residual adds into fused kernel epilogues.

Follows block.py L240-283: `PairBlock.forward`. The single-to-pair, triangle multiplication and
pair-to-single calls are upstream's code verbatim.
"""

from typing import Optional

from . import Installed, LeverAborted, kernel_error, rebind
from . import pair_cells as PC

LEVER = "pair_block_residual"
NAME = "LOCAL.atlasfold.pair_block_residual"
TARGET = "atlasfold.model.network.block"
MIN_TOKENS = PC.MIN_TOKENS


def refusal(block, z, pair_mask, kernel_backend: str) -> Optional[str]:
    """Return why this call needs the upstream forward, or None to use the fused path."""
    import torch
    from . import triatt_block as TB

    if block.training:
        return "training"
    if not getattr(block, "pair_to_pair", False):
        return "no_pair_to_pair"
    if kernel_backend != "cuequiv":
        return "backend_torch"
    if not torch.is_tensor(z):
        return "rank"
    if z.dtype != torch.bfloat16:
        return "dtype:" + str(z.dtype).replace("torch.", "")
    if z.dim() != 4 or z.shape[-2] != z.shape[-3]:
        return "rank"
    if int(z.shape[-1]) != PC.TRUNK_C:
        return f"c:{int(z.shape[-1])}"
    N = int(z.shape[-2])
    if N < MIN_TOKENS:
        return "below_min_tokens"
    if getattr(block, "use_tri_attn", False):
        for m in (block.tri_attn_start, block.tri_attn_end):
            why = TB.refusal(m, z, pair_mask, kernel_backend)
            if why is not None:
                return why
    else:
        if not torch.is_tensor(pair_mask) or pair_mask.dim() != 3 or tuple(pair_mask.shape[-2:]) != (N, N):
            return "mask-shape"
        if int(pair_mask.shape[0]) not in (int(z.shape[0]), 1):
            return "mask-batch"
    if pair_mask.dtype != torch.bool:
        return "mask_dtype"
    from . import pair_transition_fused as HP

    why = HP.refusal(block.transition_z, z)
    if why is not None:
        return why
    if not z.is_cuda:
        return "cpu"
    if not z.is_contiguous():
        return "noncontiguous"
    return None


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        blk = importlib.import_module(TARGET)
        tu = importlib.import_module("atlasfold.model.network.primitives.triangle_update")
        trm = importlib.import_module("atlasfold.model.network.primitives.transition")
        import torch  # noqa: F401
        import opt_core
        from opt_core.attn import pair_fused as PF
        from opt_core.counters import Ledger
        from opt_core.oom import is_oom
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}".replace(" ", "_"))
    from . import triatt_block as TB, pair_transition_fused as HP

    # The triatt_block and pair_transition hooks must be installed, since their kernels are called below.
    for cls_name, _e in TB.CLASSES:
        if "triatt_block" not in str(getattr(getattr(tu, cls_name).forward, "__qualname__", "")):
            return Installed(LEVER, False, reason="requires:triatt_block")
    if "pair_transition" not in str(getattr(trm.Transition.forward, "__qualname__", "")):
        return Installed(LEVER, False, reason="requires:pair_transition")
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"])
    ledger = Ledger(
        NAME,
        impl=f"opt_core.attn.pair_fused.{PC.IMPL}(residual)@{opt_core.__version__}",
        origin="core",
        min_tokens=MIN_TOKENS,
        expected=words,
        max_shapes=16,
    )
    for k in ("triatt_res", "trans_res", "mask_inplace", "degraded"):
        ledger.set(k, 0)
    add = blk.add
    einops = blk.einops

    def tri_attn_residual(block, module, z, pair_mask, ending: bool, kernel_backend: str):
        """Add the triangle attention update to z in place."""
        m3 = pair_mask if pair_mask.dim() == 3 else pair_mask.unsqueeze(0)
        if m3.shape[0] != z.shape[0]:
            m3 = m3.expand(z.shape[0], -1, -1)
        shape = f"{int(z.shape[0])}x{int(z.shape[-2])}:{'end' if ending else 'start'}"
        first_row = z[0, 0].clone()
        try:
            u, word, err = TB.fused_call(PF, module, z, m3, ending, True, TB.STATE["ledger"], shape)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            u, word, err = None, None, kernel_error(LEVER, e)
        if u is not None:
            ledger.count("triatt_res")
            TB.note_served(shape, ending)
            return z
        ledger.count("degraded")
        if err is not None:
            ledger.error(f"triatt:{err}")
        else:
            ledger.set("last_degraded", f"triatt:{word}")
        if not z[0, 0].equal(first_row):
            ledger.error("after_write")
            raise LeverAborted(
                LEVER,
                f"after_write:{err or word}",
                hint := f"{LEVER} failed partway through an update. To run without it, add it to MODEL_OPT_LEVERS_OFF",
                hint,
            )
        drop = block.dropout_columnwise_z if ending else block.dropout_rowwise_z
        return add(z, drop(module(z, pair_mask, kernel_backend=kernel_backend)), inplace=True)

    def transition_residual(block, z):
        """Return z + transition_z(z), fusing the add into the kernel epilogue when possible."""
        word = err = None
        try:
            y = HP.fused(block.transition_z, z, residual=True)
        except PF.Unsupported as e:
            word = e.reason
            y = None
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            err = kernel_error(LEVER, e)
            y = None
        if y is not None:
            ledger.count("trans_res")
            HP.note_served(z)
            return y
        ledger.count("degraded")
        if err is not None:
            ledger.error(f"transition:{err}")
        else:
            ledger.set("last_degraded", f"transition:{word}")
        return add(z, block.transition_z(z), inplace=True)

    stock_forward = blk.PairBlock.forward

    def forward(self, s, z, mask, pair_mask, kernel_backend: str = "torch"):
        why = refusal(self, z, pair_mask, kernel_backend)
        if why is not None:
            ledger.fallback(why)
            return stock_forward(self, s, z, mask, pair_mask, kernel_backend=kernel_backend)
        # Step 1: single to pair repeats upstream's code.
        if self.single_to_pair:
            z = add(z, self.dropout_z(self.pairwise_prod_diff(s)), inplace=True)
        # Step 2: pair to pair
        if self.use_tri_mul:  # The triangle multiplication calls are upstream's code.
            z = add(
                z, self.dropout_rowwise_z(self.tri_mul_out(z, pair_mask, kernel_backend=kernel_backend)), inplace=True
            )
            z = add(
                z, self.dropout_rowwise_z(self.tri_mul_in(z, pair_mask, kernel_backend=kernel_backend)), inplace=True
            )
        if self.use_tri_attn:
            z = tri_attn_residual(self, self.tri_attn_start, z, pair_mask, False, kernel_backend)
            z = tri_attn_residual(self, self.tri_attn_end, z, pair_mask, True, kernel_backend)
        z = transition_residual(self, z)
        # Same values as upstream's mask multiply, but in place.
        z = z.mul_(pair_mask[..., None] if pair_mask.dim() == z.dim() - 1 else pair_mask)
        ledger.count("mask_inplace")
        ledger.serve(f"{int(z.shape[0])}x{int(z.shape[-2])}")
        # Step 3: pair to single runs upstream's code verbatim.
        if self.pair_to_single:
            pair_bias = einops.rearrange(self.pair_to_single_bias(z), "... i j h -> ... h i j")
            s = add(s, self.attention(s, mask, pair_bias=pair_bias), inplace=True)
            s = add(s, self.transition_s(s), inplace=True)
            s = s * mask[..., None]
        return s, z

    forward.__qualname__ = f"PairBlock.forward[atlasfold_opt:{LEVER}]"
    rebind(blk.PairBlock, "forward", forward, stock_forward)
    return Installed(
        LEVER,
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[PC.gate_for(ledger, words)],
        facts={"impl": ledger.impl, "min_tokens": MIN_TOKENS, "ledger": ledger},
    )
