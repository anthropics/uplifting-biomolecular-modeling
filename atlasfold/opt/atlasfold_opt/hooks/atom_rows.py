"""Fused Triton row-wise kernels for the atom blocks' conditioned transition.

The math follows ConditionedTransitionBlock.forward (L54-59) and the AdaLN in normalization.py
L71-76. The modulated LayerNorm, SwiGLU and sigmoid gate each run as one fused kernel around the
upstream GEMMs. Results are close to upstream's but not bit-identical, and are deterministic.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from . import Installed, kernel_error, rebind, size_gated

NAME = "LOCAL.atlasfold.atom_rows"
ENV = "AFO_ATOM_ROWS"
TARGET = "atlasfold.model.network.diffusion_transformer"  # Patches ConditionedTransitionBlock.forward.
T_NORM = "atlasfold.model.network.primitives.normalization"
IMPL = "dtk_kernels(ln_modulate+swiglu+gate_residual)"
EXPECTED = ("disabled", "cpu", "rank")
SOURCE_SHA256 = {
    "ConditionedTransitionBlock.forward": ("5a3598684804a2dc0b11cc8fbb3b16ce8bae62574414f3e186faccc4e291fd15",),
    "AdaLN.forward": ("2365a0ab8c97565094c686043c4e7d46c14b3b9effc10c554c695efbd4b8f680",),
}
_STATE = {"override": None}
_K = {"mod": None, "err": None}


def kernels():
    """Import opt_core's row kernels lazily, on the first CUDA call."""
    if _K["mod"] is None and _K["err"] is None:
        try:
            from opt_core.kernels import dtk_kernels

            _K["mod"] = dtk_kernels
        except Exception as e:  # noqa: BLE001
            _K["err"] = kernel_error("atom_rows", e)
    return _K["mod"]


def enabled() -> bool:
    if _STATE["override"] is not None:
        return bool(_STATE["override"])
    return os.environ.get(ENV, "1") != "0"


def _rollout():
    try:
        from . import sampler_hoist as SH

        return SH._cur()
    except Exception:  # noqa: BLE001
        return None


def _ada_leaves(ada, cond: torch.Tensor, ledger) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the AdaLN (scale, shift) computed from `cond`, cached per sampler rollout when possible."""
    ro = _rollout()
    if ro is not None and "atom_cond" in getattr(ro, "hoists", ()) and id(cond) in getattr(ro, "inv_ids", ()):
        key = ("atom_rows.ada", id(ada), id(cond))
        sb = ro.memo.get(key)
        if sb is None:
            c = ada.layernorm_cond(cond)
            sb = (ada.sigmoid(ada.linear_g(c)).contiguous(), ada.linear_bias(c).contiguous())
            ro.memo[key] = sb
            ro.hold(*sb)
            ledger.count("leaf_memo_miss")
        else:
            ledger.count("leaf_memo_hit")
        return sb
    c = ada.layernorm_cond(cond)
    ledger.count("leaf_per_call")
    return ada.sigmoid(ada.linear_g(c)).contiguous(), ada.linear_bias(c).contiguous()


def source_check() -> Tuple[Optional[str], dict]:
    import importlib
    from opt_core.diffusion_loop.source_guard import source_sha256

    DT = importlib.import_module(TARGET)
    norm = importlib.import_module(T_NORM)
    seen = {}
    cur = DT.ConditionedTransitionBlock.forward
    if hasattr(cur, "__wrapped_stock__"):
        return f"wrapped:{getattr(cur, '__qualname__', '?')}", seen
    ada_f = norm.AdaLN.forward
    while hasattr(ada_f, "__wrapped_stock__"):
        ada_f = ada_f.__wrapped_stock__
    for fn, f in (("ConditionedTransitionBlock.forward", cur), ("AdaLN.forward", ada_f)):
        try:
            d = source_sha256(f)
        except Exception as e:  # noqa: BLE001
            d = f"unreadable:{type(e).__name__}"
        seen[fn] = d
        if d not in SOURCE_SHA256[fn]:
            return f"source:{fn}", seen
    return None, seen


def make_forward(stock, ledger):
    def forward(self, a, cond):
        if not enabled():
            ledger.fallback("disabled")
            return stock(self, a, cond)
        if not isinstance(a, torch.Tensor) or a.device.type != "cuda":
            ledger.fallback("cpu")
            return stock(self, a, cond)
        if a.dim() != 5 or not isinstance(cond, torch.Tensor) or cond.dim() != 5:
            ledger.fallback("rank")
            return stock(self, a, cond)
        K = kernels()
        if K is None:
            ledger.fallback("no_kernels")
            return stock(self, a, cond)
        B, N, W, L, c = (int(x) for x in a.shape)
        Bc, Nc = int(cond.shape[0]), int(cond.shape[1])
        if tuple(int(x) for x in cond.shape[2:4]) != (W, L) or Bc not in (1, B) or Nc not in (1, N):
            ledger.fallback("cond_form")
            return stock(self, a, cond)
        ada = self.adaln
        sig, bias = _ada_leaves(ada, cond, ledger)
        g = self.linear_g(cond)
        if not g.is_contiguous():
            g = g.contiguous()
        ydt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else a.dtype
        a_ = a if a.is_contiguous() else a.contiguous()
        R1 = N * W * L
        P = W * L if Nc == 1 else R1  # The conditioning repeats every P rows. With Nc == 1, all N samples share it.
        eps = float(getattr(ada.layernorm, "eps", 1e-5))
        outs = []
        try:
            for b in range(B):  # Each batch element can have its own conditioning.
                xb = a_[b].reshape(R1, c)
                cb = b if Bc == B else 0
                scb, shb, gb = sig[cb].reshape(-1, c), bias[cb].reshape(-1, c), g[cb].reshape(-1, c)
                # AdaLN as in normalization.py L71-76, fused into one pass.
                y = K.ln_modulate(xb, scale=scb, shift=shb, eps=eps, out_dtype=ydt, sigmoid_scale=False, mod_period=P)
                # SwiGLU as in activation.py L13-15: the GEMM, then a fused silu(x1) * x2.
                ab = self.swiglu.linear(y)
                h = K.swiglu(ab.reshape(R1, -1))
                o = self.linear_out(h)
                outs.append(
                    K.gate_residual(o.reshape(R1, c), gate=gb, gate_period=P, sigmoid_gate=True).view(N, W, L, c)
                )
        except Exception as e:  # noqa: BLE001
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            _K.update(mod=None, err=kernel_error("atom_rows", e))  # Don't try these kernels again.
            ledger.error(_K["err"])
            return stock(self, a, cond)
        out = outs[0].unsqueeze(0) if B == 1 else torch.stack(outs, 0)
        ledger.serve(f"W{W}xN{N}x{L}")
        return out

    forward.__qualname__ = "ConditionedTransitionBlock.forward[atlasfold_opt:atom_rows]"
    return forward


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    from opt_core.counters import Ledger

    try:
        DT = importlib.import_module(TARGET)
        importlib.import_module(T_NORM)
    except Exception as e:  # noqa: BLE001
        return Installed("atom_rows", False, reason=f"import:{type(e).__name__}")
    why, seen = source_check()
    if why is not None:
        return Installed("atom_rows", False, reason=why, facts={"digests": seen})
    ledger = Ledger(NAME, impl=IMPL, origin="kit", expected=EXPECTED)
    for k in ("leaf_memo_hit", "leaf_memo_miss", "leaf_per_call"):
        ledger.set(k, 0)
    cls = DT.ConditionedTransitionBlock
    stock = cls.forward
    rebind(cls, "forward", make_forward(stock, ledger), stock)

    def restore() -> None:
        if getattr(cls.forward, "__wrapped_stock__", None) is stock:
            setattr(cls, "forward", stock)

    def line():
        ev = {}
        if not enabled():
            ev["switch"] = f"{ENV}=0"
        return ledger.line(tag, **ev)

    return Installed(
        "atom_rows",
        True,
        lines=[line],
        gates=[size_gated(ledger)],
        facts={"impl": IMPL, "env": os.environ.get(ENV, "1"), "digests": seen, "ledger": ledger, "restore": restore},
    )
