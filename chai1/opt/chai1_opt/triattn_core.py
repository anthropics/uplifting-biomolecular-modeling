"""Chai-1 triangle attention using opt_core's triangle-attention kernels, chosen by mode.

The dispatcher picks a kernel per GPU, dtype, head dim, head count, token count, call form and
strides. Falls back to the module's own implementation when no kernel applies or a kernel fails.
Each batch entry gets its own kernel call.

The `exact` mode accepts only kernels verified to match upstream's SDPA bit for bit. opt_core's
exact kernels reproduce the cuEquivariance op's output bit for bit (exact_vs=cueq), so
`decide(tier="exact")` returns the `stock_statement` fallback. The kit does not enable this
optimization in `exact` mode.
"""

import os
import sys
from typing import Any, Dict, Optional, Tuple

LEVER = "triattn"
TAG = "chai1-opt"
STRATEGY = "F1.flash_triatt"
PROVIDER = "opt_core.kernels.triattn"
CORE_FLOOR = "0.5.37.2"  # Minimum opt_core version for passing `form`, `position_stride` and `stack`.
DTYPE_WORD = "bf16"
FORM = "bias_only"  # One additive pair bias per head, with no key mask.
TIERS = ("exact", "fast", "big")
REFERENCE = "sdpa"
EXPECTED_FALLBACKS = ("stock_statement", "no_cell", "row_error")
_ANNOUNCED: Dict[str, bool] = {}


def cc_word(cc) -> str:
    if isinstance(cc, (tuple, list)):
        return f"{int(cc[0])}.{int(cc[1])}"
    return str(cc)


def word_for(tier: str, provider=None) -> str:
    if tier not in TIERS:
        raise LookupError(f"triattn: unknown mode {tier!r}, expected one of {TIERS}")
    return tier


def position_stride(dh: int, heads: int) -> int:
    return int(heads) * 4 * int(dh)


def launch_word(config: Optional[Dict[str, Any]]) -> str:
    """Return a short label for a kernel launch config, or '' for the default."""
    if not config:
        return ""
    c = dict(config)
    w = (
        f"m{c.get('BLOCK_M', '?')}n{c.get('BLOCK_N', '?')}R{c.get('ROWS', '?')}w"
        f"{c.get('num_warps', '?')}s{c.get('num_stages', '?')}"
    )
    if c.get("ORDER"):
        w += f"o{c['ORDER']}"
    if c.get("MAXNREG"):
        w += f"r{c['MAXNREG']}"
    return w


def decide(cc, dh: int, heads: int, n_tokens: int, tier: str = "fast", select=None, stack: Optional[str] = None):
    """Return (selection, fallback_reason, mode) for one call shape."""
    from opt_core.kernels import triattn as T

    sel_fn = T.select if select is None else select
    word = word_for(tier, T)
    try:
        sel = sel_fn(
            cc_word(cc),
            DTYPE_WORD,
            int(dh),
            int(heads),
            int(n_tokens),
            word=word,
            position_stride=position_stride(dh, heads),
            stack=stack,
            form=FORM,
        )
    except T.Refusal as e:
        kind = str(getattr(e, "kind", e))
        if kind.startswith(("no_cell", "no_row")):
            return None, "no_cell", word
        return None, f"refused:{kind}", word
    row = getattr(sel, "row", None)
    if row in tuple(getattr(T, "STOCK_ROWS", ())) or row is None:
        return None, "stock_statement", word
    if tier == "exact" and (getattr(sel, "cls", None) != "exact" or str(getattr(sel, "exact_vs", "cueq")) != REFERENCE):
        # The `exact` mode requires a kernel verified as bit-identical to torch SDPA.
        return None, "stock_statement", word
    return sel, None, word


def coverage(
    cc,
    dh: int = 64,
    heads: int = 4,
    tier: str = "fast",
    sizes=(256, 384, 512, 768, 1024, 1536, 2048),
    select=None,
    stack: Optional[str] = None,
) -> Dict[int, str]:
    out = {}
    for n in sizes:
        sel, fb, word = decide(cc, dh, heads, n, tier, select=select, stack=stack)
        if sel is None:
            out[n] = f"{fb} ({word})"
        else:
            lw = launch_word(getattr(sel, "config", None))
            out[n] = f"{word} -> {sel.row}{(' ' + lw) if lw else ''} (core {sel.cell})"
    return out


def new_ledger(expected=EXPECTED_FALLBACKS):
    from opt_core.counters import Ledger

    class TriattnLedger(Ledger):
        def gate(self, name=None, *, require_served=False):
            return Ledger.gate(self, name, require_served=require_served)

    return TriattnLedger(STRATEGY, impl=PROVIDER, origin="core", expected=tuple(expected))


def _announce(key: str, text: str) -> None:
    if not _ANNOUNCED.get(key):
        _ANNOUNCED[key] = True
        sys.stderr.write(f"{TAG} TRIATTN {text}\n")
        sys.stderr.flush()


def _stack_key() -> Optional[str]:
    try:
        from opt_core.kernels.triattn import cuda_sm90a as _C

        return str(_C.stack_key())
    except Exception:  # pragma: no cover
        return None


def make_impl(TR, ledger, state: Dict[str, Any]):
    """Return the `CFG['triattn_impl']` callable that runs triangle attention."""
    sel_cache: Dict[Tuple, Any] = {}
    tier = state.get("tier", "fast")

    def step_aside(mod, zn, mask):
        prev = state.get("prev")
        if prev is None:
            return NotImplemented
        return prev(mod, zn, mask)

    def triattn_impl(mod, zn, mask):
        if state.get("row_error"):
            ledger.fallback("row_error")
            return step_aside(mod, zn, mask)
        B, N = int(mask.shape[0]), int(mask.shape[1])
        H, dh = int(mod.H), int(mod.dh)
        ck = (dh, H, N)
        ent = sel_cache.get(ck)
        if ent is None:
            cc = state.get("cc")
            if cc is None:
                import torch

                cc = state["cc"] = (
                    tuple(torch.cuda.get_device_capability(zn.device)) if zn.device.type == "cuda" else (0, 0)
                )
            if "stack" not in state:
                state["stack"] = _stack_key()
            ent = sel_cache[ck] = list(decide(cc, dh, H, N, tier, stack=state["stack"]))
            sel, why, word = ent
            if why == "stock_statement":
                _announce(
                    f"stock:{cc}:{dh}:{H}:{N}",
                    f"tier={tier} word={word} form={FORM} statement=line reason=stock_statement cc={cc_word(cc)} "
                    f"D={dh} H={H} N={N} (using the original code for this shape)",
                )
            elif why == "no_cell":
                _announce(
                    f"no_cell:{cc}:{dh}:{H}",
                    f"tier={tier} word={word} form={FORM} statement=line reason=no_cell cc={cc_word(cc)} D={dh} H={H} "
                    "(no tuned kernel for this GPU and head dim, using the original code)",
                )
            elif why is not None and why.startswith("refused:"):
                _announce(
                    f"refused:{cc}:{dh}:{H}:{N}",
                    f"tier={tier} word={word} form={FORM} kernel does not support this call ({why[8:]}) "
                    f"cc={cc_word(cc)} D={dh} H={H} N={N}. Falling back to the original module.",
                )
            if sel is not None:
                lw = launch_word(getattr(sel, "config", None))
                if ledger.get("row") is None:
                    ledger.set("tier", tier)
                    ledger.set("word", word)
                    ledger.set("row", sel.row)
                    ledger.set("core_cell", str(sel.cell))
                    ledger.set("class", str(sel.cls))
                    ledger.set("core_measured", "yes" if getattr(sel, "measured", False) else "no")
                    ledger.set("launch", lw if lw else "row_cell")
                    ledger.set("form", FORM)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _announce(
                        f"cell:{cc}:{dh}:{H}:{N}",
                        f"tier={tier} word={word} form={FORM} row={sel.row} core_cell={sel.cell} class={sel.cls} "
                        f"launch={lw if lw else 'row_cell'} N={N} H={H} D={dh}",
                    )
        sel, why, word = ent
        if sel is None:
            ledger.fallback(why)
            return step_aside(mod, zn, mask)
        import torch
        import torch.nn.functional as F
        from opt_core.kernels import triattn as T

        BF = torch.bfloat16
        bfw = TR.bfw
        zb = zn if zn.dtype == BF else zn.to(BF)
        b = F.linear(zb, bfw(mod.pair2b.weight))
        # Fold the pair mask into the bias, as upstream does.
        b = b.masked_fill(torch.bitwise_not(mask.to(torch.bool)).unsqueeze(-1), -10000)
        bias = b.permute(0, 3, 1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
        del b
        out = torch.empty(B, N, N, 2 * H * dh, dtype=BF, device=zn.device)
        for d, W in enumerate((mod.pair2qkvg1.weight, mod.pair2qkvg2.weight)):
            # For ending-node attention, transpose before projecting so kernel offsets fit in 32 bits.
            zin = zb if d == 0 else zb.transpose(1, 2)
            x = F.linear(zin, bfw(W)).view(B, N, N, H, 4, dh)
            del zin
            # The ending-node output stays transposed, as in `TriangleAttention.forward`.
            tgt = out[..., d * H * dh : (d + 1) * H * dh].view(B, N, N, H, dh)
            for bi in range(B):
                xb = x[bi : bi + 1]
                # [1, N, H, N, dh] strided views, no copies.
                q, k, v, g = (xb[:, :, :, :, i, :].permute(0, 1, 3, 2, 4) for i in range(4))
                try:
                    o = T.triangle_attention(
                        q,
                        k,
                        v,
                        bias[bi : bi + 1, d * H : (d + 1) * H].unsqueeze(1),
                        None,
                        None,
                        word=word,
                        selection=sel,
                        form=FORM,
                    )
                except T.Refusal as e:  # Kernel rejected these tensors, so fall back for this shape.
                    ent[0], ent[1] = None, f"refused:{e.kind}"
                    _announce(
                        f"refused:{state.get('cc')}:{dh}:{H}:{N}",
                        f"tier={tier} word={word} row={sel.row} kernel does not support these inputs ({e.kind}) "
                        f"D={dh} H={H} N={N}. Falling back to the original module for the rest of this process.",
                    )
                    ledger.fallback(ent[1])
                    del x, xb, q, k, v, g, out, bias
                    return step_aside(mod, zn, mask)
                except Exception as e:  # Kernel failed, so fall back for the rest of the process.
                    from opt_core.lost import raise_if_from_a_signal

                    raise_if_from_a_signal(e)
                    state["row_error"] = type(e).__name__
                    if not _ANNOUNCED.get("row_error:traceback"):
                        _ANNOUNCED["row_error:traceback"] = True
                        import traceback

                        traceback.print_exc(file=sys.stderr)
                        from .report import warn

                        warn(
                            "a triangle attention kernel failed to run, falling back to PyTorch "
                            f"({type(e).__name__}: {str(e)[:200]})"
                        )
                    _announce(
                        "row_error",
                        f"tier={tier} word={word} row={sel.row} core_cell={sel.cell} ERROR {type(e).__name__}: "
                        f"{str(e).splitlines()[0][:200] if str(e) else ''} D={dh} H={H} N={N}. Falling back to the "
                        "original module for the rest of this process.",
                    )
                    ledger.set("error", type(e).__name__)
                    ledger.fallback("row_error")
                    del x, xb, q, k, v, g, out, bias
                    return step_aside(mod, zn, mask)
                torch.mul(o.permute(0, 1, 3, 2, 4), torch.sigmoid(g.permute(0, 1, 3, 2, 4)), out=tgt[bi : bi + 1])
                del xb, q, k, v, g, o
            del x
        ledger.serve(f"N{N}xH{H}xD{dh}")
        return out

    triattn_impl.chai1_opt_lever = LEVER
    return triattn_impl


def install(tw, TR, ledger, mode: str = "fast", cc=None) -> str:
    """Install the kernel as `CFG['triattn_impl']`, keeping the previous value as fallback."""
    if not isinstance(getattr(TR, "CFG", None), dict) or "triattn_impl" not in TR.CFG:
        raise LookupError("triattn: the eager trunk module has no CFG['triattn_impl'] entry")
    if not hasattr(tw, "cfg_fn"):
        raise LookupError("triattn: the installed trunk wrapper has no cfg_fn")
    if mode not in TIERS:
        raise LookupError(f"triattn: invalid mode {mode!r}, expected one of {TIERS}")
    state: Dict[str, Any] = {"prev": None, "cc": (tuple(cc) if cc is not None else None), "tier": mode}
    impl = make_impl(TR, ledger, state)
    impl.chai1_opt_state = state
    base_cfg = tw.cfg_fn
    if base_cfg is not None:
        base_cfg()
    cur = TR.CFG.get("triattn_impl")
    # Save the fallback before other optimizations wrap `impl`, to avoid infinite recursion.
    state["prev"] = cur if cur is not impl else None

    def cfg_fn():
        if base_cfg is not None:
            base_cfg()
        TR.CFG["triattn_impl"] = impl

    cfg_fn.chai1_opt_lever = getattr(base_cfg, "chai1_opt_lever", "") + "+" + LEVER
    tw.cfg_fn = cfg_fn
    cfg_fn()
    word = word_for(mode)
    ledger.set("tier", mode)
    ledger.set("word", word)
    return (
        f"CFG[triattn_impl]={PROVIDER} with kernels selected by mode (tier={mode} word={word} form={FORM}; fallback: "
        f"{getattr(state['prev'], '__name__', state['prev'])})"
    )
