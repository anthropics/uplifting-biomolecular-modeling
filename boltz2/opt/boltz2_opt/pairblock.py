"""Patch Boltz-2's TriangleAttention with opt_core's fused triangle-attention block.

Calls the block cannot handle run the original forward, counted by reason.

The mode table sets `BOLTZ_PAIRBLOCK`, which selects the variant: `cueq`, `flash`, `k2b`, `default`
or `core.<name>`. Of these, `cueq` = the block around the STOCK attention core (cuEquivariance's
`triangle_attention`, the kernel the shipped stock runs) — the exact-class construction: the
module's own LayerNorm (fp32 under autocast, as stock), the bf16 cast autocast applies at every
projection applied once, the prologue's projections and bf16-rounded pair bias, the stock core on
the same q/k/v/bias/mask layouts and dtypes stock hands it, the epilogue's gate and output
projection, the update returned in bf16 for the Pairformer's own fp32 residual add (under
`BOLTZ_TRIATTN_EXACT=1`, the exact row, that core is asked of the core's triangle-attention provider
by its `exact` word with the library call as its stock op: boltz2_opt.triattn_exact).

On a card with a served row rule for `cueq` (`CARD_ROWS`, boltz2_opt.rowfloor; compute capability
8.0: [5,857, 3,145,632) rows of the flattened call, and from 1,048,544 rows only when the trailing
piece the card works the call in clears 5,857 rows — outside which the stock projections' own GEMMs
sum in another order) the calls outside it take the original forward, counted `below_min_rows` /
`above_max_rows` / `trailing_piece`; `flash` / `k2b` have no rule in `CARD_ROWS`.
"""

import math
import os
import sys
from typing import Any, Dict, List, Optional


from opt_core.oom import is_oom

from . import rowfloor as RF
from . import exactln as XLN
from . import triattn_exact as TX

TAG = "boltz2-opt"
NAME = "F1.pairblock"
SWITCH = "BOLTZ_PAIRBLOCK"
VARIANTS = ("cueq", "flash", "k2b", "default")
CORE_PREFIX = "core."
EXACT_CORE_WORDS = ("exact_headsplit", "cueq", "exact")
LEVERS_OF = {
    "cueq": ("pairblock",),
    "flash": ("pairblock", "flash_triattn"),
    "k2b": ("pairblock", "flash_triattn"),
    "default": ("pairblock", "flash_triattn"),
}
LN_OF = {"cueq": "stock", "flash": "stock", "k2b": "stock", "default": "stock"}


def core_word(v) -> Optional[str]:
    """Return the opt_core kernel or mode name in a `core.<name>` variant, or None."""
    if not (isinstance(v, str) and v.startswith(CORE_PREFIX) and len(v) > len(CORE_PREFIX)):
        return None
    w = v[len(CORE_PREFIX) :]
    return w if w.split("@")[0] in core_words() else None


def core_words() -> tuple:
    from opt_core.kernels import triattn as KA

    return tuple(KA.ROW_NAMES) + tuple(KA.TIER_WORDS)


def levers_of(v: str) -> tuple:
    if v in LEVERS_OF:
        return LEVERS_OF[v]
    w = core_word(v)
    if w is None:
        return ()
    return ("pairblock",) if w.split("@")[0] in EXACT_CORE_WORDS else ("pairblock", "flash_triattn")


class CoreRefused(Exception):
    def __init__(self, row, kind):
        Exception.__init__(self, f"core:{row}:{kind}")
        self.row, self.kind = row, kind


_CORE_CALLABLES: Dict[str, Any] = {}
_CORE_ADMIT: Dict[tuple, Optional[str]] = {}
_CORE_ROUTES: Dict[str, str] = {}


def _layout(t) -> str:
    try:
        return "contig" if int(t.stride(-2)) == int(t.shape[-1]) else "strided"
    except Exception:  # noqa: BLE001
        return "?"


def _note_route(q, k, v, bias, mask5) -> None:
    key = f"{int(q.shape[-2])}:{call_form(mask5)}:q_{_layout(q)}:bias_{'contig' if bias.is_contiguous() else 'strided'}"
    if key in _CORE_ROUTES:
        return
    try:
        from opt_core.kernels.triattn import triattn_native as CCm

        r = str(CCm.route(q, k, v, bias, mask5))
    except Exception as e:  # noqa: BLE001
        r = f"REFUSED:{getattr(e, 'kind', None) or type(e).__name__}:{str(e)[:80]}"
    _CORE_ROUTES[key] = r.replace(" ", "_")
    sys.stderr.write(f"[{TAG}] {NAME} CORE-ROUTE {key} -> {_CORE_ROUTES[key]}\n")


def core_routes() -> Dict[str, str]:
    return dict(_CORE_ROUTES)


def cueq_stock(q, k, v, bias, mask=None, scale=None):
    return _cueq_core(q, k, v, bias, mask, scale)


def call_form(mask5) -> str:
    return "bias_only" if mask5 is None else "mask_bias"


_FORM_HINT = {"ok": None}


def core_callable(word: str):
    """Return a cached callable that runs opt_core triangle attention with the named kernel or mode."""
    fn = _CORE_CALLABLES.get(word)
    if fn is None:
        from opt_core.kernels import triattn as KA

        def fn(q, k, v, bias, mask5, scale, _word=word):
            if _word.split("@")[0] == "triattn_native":
                _note_route(q, k, v, bias, mask5)
            try:
                if _FORM_HINT["ok"] is not False:
                    try:
                        out = KA.triangle_attention(
                            q, k, v, bias, mask5, scale, word=_word, stock=cueq_stock, form=call_form(mask5)
                        )
                        _FORM_HINT["ok"] = True
                        return out
                    except TypeError:
                        if _FORM_HINT["ok"]:
                            raise
                        _FORM_HINT["ok"] = False
                return KA.triangle_attention(q, k, v, bias, mask5, scale, word=_word, stock=cueq_stock)
            except KA.Refusal as e:
                raise CoreRefused(e.row, str(e.kind).replace(" ", "_")[:120]) from None

        fn.__name__ = f"triattn_core_{word}"
        _CORE_CALLABLES[word] = fn
    return fn


def core_admit(word: str, m, x, n: int) -> Optional[str]:
    """Return why the named kernel or mode can't handle this GPU and shape, or None."""
    key = (word, int(n), str(x.device))
    if key in _CORE_ADMIT:
        return _CORE_ADMIT[key]
    try:
        import torch
        from opt_core.kernels import triattn as KA

        cc = torch.cuda.get_device_capability(x.device)
        stack = None
        if tuple(cc) == (9, 0) and word.split("@")[0] in ("cuda_sm90a", "triattn_native", "fast"):
            from opt_core.kernels.triattn import cuda_sm90a as _C

            stack = _C.stack_key()
        sel = KA.select(cc, "bf16", int(m.mha.c_hidden), int(m.mha.no_heads), int(n), word=word, stack=stack)
        _STATE["core_cells"][f"{int(n)}"] = KA.describe(sel)
        sys.stderr.write(f"[{TAG}] {NAME} CORE-CELL n={int(n)} {KA.describe(sel)}\n")
        out = None
    except Exception as e:  # noqa: BLE001
        row, kind = getattr(e, "row", None), getattr(e, "kind", None)
        out = ("core:" + (f"{row}:{kind}" if kind else f"{type(e).__name__}")).replace(" ", "_")[:160]
    _CORE_ADMIT[key] = out
    return out


IMPL_ENV, IMPLS = "BOLTZ_PAIRBLOCK_IMPL", ("fpf", "lnl", "torch")
IMPL = os.environ.get(IMPL_ENV, "fpf") if os.environ.get(IMPL_ENV, "fpf") in IMPLS else "fpf"
LEVERS = ("pairblock", "flash_triattn", "pairblock_c64")
C64_ENV = "BOLTZ_PAIRBLOCK_C64"  # If `1`, the non-exact variants also handle the 64-channel template Pairformer.
KEYS_BASE = ((128, 4, 32),)  # (channels, heads, head_dim) of the trunk, MSA and confidence pair stacks.
KEY_C64 = (64, 4, 32)  # Template Pairformer.
# Fallback reasons that do not fail `verdict()`.
EXPECTED = (
    "kernels_off",
    "kept_out:64x4x32",
    "no-cell:prologue:64x4x32",
    "exact-rows:below_min_rows",
    "exact-rows:above_max_rows",
) + RF.WORDS
# The per-card served row rule of the bitwise variant `cueq` (the rule and its words: boltz2_opt.rowfloor), from the stock block's own projection
# GEMMs on the card (q|k|v|g|o: 128->128; the pair bias: 128->4; cuBLAS under the pinned torch). 8.0: they sum in another order than at the models'
# row counts from 1,665 to 3,264 and from 5,631 to 5,856 rows (128->128; the bias below 17 rows), and a call of 1,048,544 rows (2**20 - 32) or more is
# worked in pieces of that many rows whose trailing piece (rows mod 1,048,544) meets those bands again when it is under the floor; the block equals
# stock's bits at every other row count measured on A100-80GB (every count to 65,536 and from 1,046,576 up, every N·N to 1,023²) and — end to end,
# every output file of `--mode exact` byte-identical — at pieced calls it serves below the top (N·N rows: N = 1,027 /
# 1,200 / 1,400, two pieces, trailing 6,185 / 391,456 / 911,456; N = 1,451, three pieces, trailing 8,313), and NOT with the block serving a trailing
# piece of 32, 2,081 or 2,513 rows (N = 1,024 / 1,025 / 1,449; 32 is outside every single-call band and differs all the same: a piece is not in
# every respect a call of its own size, so the rule is a FLOOR, never a band list); trailing pieces of 4,132 / 5,412 rows (N = 1,026 / 1,450, between
# the bands) were byte-identical with the block serving them and stay under the floor: 5,857 is the lowest row count from which every larger
# count measured, single or trailing, is equal. So `cueq` serves [5,857, 3,145,632) rows — inputs of 77 to 1,773 tokens — but a pieced call whose
# trailing piece is under 5,857 rows (1,024..1,026 / 1,449 / 1,450 tokens), and the module's original forward serves the rest, by name; the top is
# the measured top (three pieces), not a limit of the rule. flash / k2b have no rule (Tier 2: a summation order is inside their tolerance).
CARD_ROWS: Dict[str, Dict[str, RF.Range]] = {"8.0": {"cueq": (5857, 3 * RF.PIECE_ROWS_SM80, RF.PIECE_ROWS_SM80)}}
_STATE: Dict[str, Any] = {
    "ledger": None,
    "applied": [],
    "patched": [],
    "variant": None,
    "errors": {},
    "served_by": {},
    "rows": None,
    "core_cells": {},
    "keys": None,
}


def variant(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    v = env.get(SWITCH, "").strip().lower()
    if v in VARIANTS:
        return v
    return v if core_word(v) is not None else None


def requested(environ=None) -> bool:
    return variant(environ) is not None


def c64(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(C64_ENV, "").strip() == "1"


TIER2_VARIANTS = ("flash", "k2b", "default")
PF_DEFAULT_CORE = "default"  # Must match opt_core.attn.pair_fused.DEFAULT_CORE.


def tier2(v: Optional[str]) -> bool:
    if v in TIER2_VARIANTS:
        return True
    w = core_word(v) if v else None
    return w is not None and w.split("@")[0] not in EXACT_CORE_WORDS


def keys_for(v: Optional[str], environ=None, cc: Optional[str] = None):
    return KEYS_BASE + ((KEY_C64,) if (tier2(v) and c64(environ)) else ())


def c64_word(v: Optional[str], environ=None, cc: Optional[str] = None) -> str:
    return "kept_out:64x4x32"


def levers_for(v: Optional[str], environ=None, cc: Optional[str] = None):
    base = list(levers_of(v)) if v else []
    if not base:
        return []
    return base + (["pairblock_c64"] if KEY_C64 in keys_for(v, environ, cc) else [])


def weights_of(m):
    a = m.mha
    # Fail rather than silently drop a projection bias.
    for lin in (m.linear, a.linear_q, a.linear_k, a.linear_v, a.linear_g):
        assert lin.bias is None, (
            f"{type(m).__name__}: projection has a bias, which the fused block does not support ({lin})"
        )
    return dict(
        ln_w=m.layer_norm.weight,
        ln_b=m.layer_norm.bias,
        w_q=a.linear_q.weight,
        w_k=a.linear_k.weight,
        w_v=a.linear_v.weight,
        w_g=a.linear_g.weight,
        w_b=m.linear.weight,
        w_o=a.linear_o.weight,
        b_o=a.linear_o.bias,
        n_heads=a.no_heads,
        head_dim=a.c_hidden,
        eps=getattr(m.layer_norm, "eps", 1e-5),
    )


def _reason(r: str) -> str:
    if r.startswith("no-cell:"):
        parts = r.split(":")
        return "no-cell:" + ":".join(parts[2:4]) if len(parts) >= 4 else r
    return r


def _cueq_core(q, k, v, bias, mask5, scale):
    """Call cuEquivariance's triangle_attention, as in Boltz's primitives.kernel_triangular_attn.

    q, k, v: [B, I, H, J, D] bf16. mask5: [B, I, 1, 1, J] bool or None.
    """
    from cuequivariance_torch.primitives.triangle import triangle_attention

    b = bias if bias.dtype == q.dtype else bias.to(q.dtype)
    m = mask5 if mask5 is not None else None
    return triangle_attention(q, k, v, b, mask=m, scale=scale)


def apply(spec: Optional[str] = None) -> List[str]:
    """Patch TriangleAttention.forward class-wide. Idempotent.

    `spec` overrides `BOLTZ_PAIRBLOCK`.
    """
    if _STATE["ledger"] is not None:
        return list(_STATE["applied"])
    v = variant() if spec is None else variant({SWITCH: str(spec)})
    if v is None:
        return []
    import torch
    from opt_core.attn import pair_fused as PF
    import boltz.model.layers.triangular_attention.attention as A

    ln = LN_OF.get(v, "stock")
    cw = core_word(v)
    keys = keys_for(v)
    kept_c64 = c64_word(v)
    L = PF.ledger(NAME, expected=EXPECTED, min_tokens=0)
    rule_v = "cueq" if (cw is not None and cw.split("@")[0] in EXACT_CORE_WORDS) else v
    rng = RF.range_for(CARD_ROWS, rule_v, RF.card_cc())
    _STATE["rows"] = rng
    for k_, n_ in RF.facts(rng).items():
        L.set(k_, n_)
    orig = A.TriangleAttention.forward

    def _weights(m, device):
        W = getattr(m, "_opt_pairblock_W", None)
        if W is None:
            w = weights_of(m)
            W = PF.pack_triattn_weights(
                ln_w=w["ln_w"],
                ln_b=w["ln_b"],
                w_q=w["w_q"],
                w_k=w["w_k"],
                w_v=w["w_v"],
                w_g=w["w_g"],
                w_b=w["w_b"],
                w_o=w["w_o"],
                b_o=w["b_o"],
                n_heads=w["n_heads"],
                head_dim=w["head_dim"],
                eps=w["eps"],
                device=device,
            )
            # Don't cache weights packed during graph capture, since they have no values until replay.
            if not torch.cuda.is_current_stream_capturing():
                m._opt_pairblock_W = W
        return W

    def forward(self, x, mask=None, chunk_size=None, use_kernels: bool = False):
        if not use_kernels:
            L.fallback("kernels_off")
            return orig(self, x, mask, chunk_size, use_kernels)
        if not (
            x.is_cuda
            and torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.dtype in (torch.float32, torch.bfloat16)
        ):
            L.fallback("autocast_off")
            return orig(self, x, mask, chunk_size, use_kernels)
        key = (int(x.shape[-1]), int(self.mha.no_heads), int(self.mha.c_hidden))
        if key not in keys:
            L.fallback(kept_c64 if key == KEY_C64 else "kept_out:%dx%dx%d" % key)
            return orig(self, x, mask, chunk_size, use_kernels)
        rows = RF.rows_of(x)
        for k_, n_ in RF.call_facts(rows, rng).items():
            L.set(k_, n_)
        word = RF.outside(rows, rng)
        if word is not None:
            L.fallback(word)
            return orig(self, x, mask, chunk_size, use_kernels)
        n = int(x.shape[-2])
        ending = not self.starting
        core = v
        refused = None  # Fall back outside the except block so the exception doesn't keep tensors alive.
        try:
            W = _weights(self, x.device)
            if cw is not None and core != "cueq":
                refused = core_admit(cw, self, x, n)
                core_arg = core_callable(cw)
            else:
                core_arg = {"flash": "flash_triattn", "k2b": "k2b", "default": PF_DEFAULT_CORE}.get(
                    core, TX.core_for(_cueq_core)
                )
            ok, reason = (
                (False, refused)
                if refused is not None
                else PF.supported_triattn(x, W, mask, impl=IMPL, core=core_arg, ending=ending, ln=ln, residual=False)
            )
            if not ok:
                refused = _reason(reason)
            else:
                x_ln = None
                if ln == "stock":
                    # Bitwise equal to self.layer_norm(...).to(torch.bfloat16) for fp32 input.
                    x_ln = XLN.ln_to_bf16(self.layer_norm, x.transpose(-2, -3) if ending else x)
                    if not x_ln.is_contiguous():
                        x_ln = x_ln.contiguous()
                u = PF.tri_attn_block(
                    x,
                    W,
                    mask=mask,
                    ending=ending,
                    residual=False,
                    impl=IMPL,
                    core=core_arg,
                    ln=ln,
                    x_ln=x_ln,
                    scale=1.0 / math.sqrt(self.mha.c_hidden),
                )
        except PF.Unsupported as e:
            refused = _reason(e.reason)
        except CoreRefused as e:
            refused = f"core:{e.row}:{e.kind}"
        except Exception as e:  # noqa: BLE001
            if is_oom(e): raise
            k = type(e).__name__
            _STATE["errors"][k] = _STATE["errors"].get(k, 0) + 1
            L.error(e)
            if _STATE["errors"][k] <= 2:
                print(
                    f"[{TAG}] {NAME} kernel error {k}: {str(e)[:300]}. Falling back to the "
                    "original forward for this call.",
                    file=sys.stderr,
                    flush=True,
                )
            refused = "error:" + k
        if refused is not None:
            if not refused.startswith("error:"):
                L.fallback(refused)
            return orig(self, x, mask, chunk_size, use_kernels)
        kind = core
        L.serve(f"{n}x{int(x.shape[-1])}/{'end' if ending else 'start'}", impl=kind)
        _STATE["served_by"][kind] = _STATE["served_by"].get(kind, 0) + 1
        return u

    A.TriangleAttention.forward = forward
    _STATE.update(ledger=L, applied=levers_for(v), patched=["TriangleAttention.forward"], variant=v, keys=list(keys))
    try:
        from opt_core import report as _report

        _report.register_exit_tally(TAG + "/" + NAME, line)
    except Exception:  # noqa: BLE001
        pass
    sys.stderr.write(line() + "\n")
    return levers_for(v)


def line() -> Optional[str]:
    L = _STATE["ledger"]
    if L is None:
        return None
    from opt_core.attn import pair_fused as PF

    return PF.emit_line(
        L,
        TAG,
        variant=_STATE["variant"],
        impl=IMPL,
        ln=LN_OF.get(_STATE["variant"] or "", "stock"),
        pf_cores=pf_cores_word(),
        kit_served=",".join(f"{k}:{n}" for k, n in sorted(_STATE["served_by"].items())) or "-",
        core_cells=";".join(f"{k}={str(t).replace(' ', '_')}" for k, t in sorted(_STATE["core_cells"].items())) or "-",
        c64=int(KEY_C64 in (_STATE.get("keys") or [])),
    )


IDLE = (
    "idle: every triangle-attention call used the original code path (kernels off), so the "
    "fused kernel handled no calls"
)


def verdict() -> Dict[str, Any]:
    """Return the block's check result as `{ok, idle, reason}`.

    Fails on kernel errors or unexpected fallbacks. Passes as idle if every call took an
    expected fallback.
    """
    L = _STATE["ledger"]
    if L is None:
        return {"ok": False, "idle": False, "reason": "not applied"}
    if L.calls > 0 and L.served == 0 and not L.errors and not L.unexpected():
        return {"ok": True, "idle": True, "reason": IDLE}
    g = L.gate(NAME)
    return {"ok": bool(g.ok), "idle": False, "reason": getattr(g, "reason", None)}


def pf_cores() -> Dict[str, int]:
    try:
        from opt_core.attn import pair_fused as PF

        return dict(getattr(PF, "SERVED_CORES", {}) or {})
    except Exception:  # noqa: BLE001
        return {}


def pf_cores_word() -> str:
    c = pf_cores()
    return ",".join(f"{k}:{n}" for k, n in sorted(c.items())) or "-"


def census() -> Dict[str, Any]:
    L = _STATE["ledger"]
    return (
        None
        if L is None
        else {
            "served": dict(_STATE["served_by"]),
            "served_total": L.served,
            "fallback": L.fallbacks,
            "errors": L.errors,
            "shapes": L.shapes,
            "calls": L.calls,
        }
    )


def report() -> Dict[str, Any]:
    L = _STATE["ledger"]
    if L is None:
        return {"applied": [], "disabled": {}, "line": None, "census": None, "gate": None, "patched": []}
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "line": line(),
        "census": census(),
        "gate": verdict(),
        "patched": list(_STATE["patched"]),
        "variant": _STATE["variant"],
        "impl": IMPL,
        "min_tokens": 0,
        "expected": list(EXPECTED),
        "pf_cores": pf_cores(),
        "core_cells": dict(_STATE["core_cells"]),
        "core_routes": dict(_CORE_ROUTES),
        "form_hint": _FORM_HINT["ok"],
        "keys": ["%dx%dx%d" % k for k in (_STATE.get("keys") or [])],
        "c64": int(KEY_C64 in (_STATE.get("keys") or [])),
        **RF.facts(_STATE.get("rows")),
        **{k_: L.get(k_) for k_ in ("pieces", "trailing") if L.get(k_) is not None},
    }
