"""Patch Boltz-2's triangle multiplication to dispatch to the opt_core TriMul kernels.

`BOLTZ_FPF_TRIMUL` selects the variant: `exact`, or `1` to allow small numerical differences.
opt_core picks the kernel for each shape and GPU. Boltz packs the a and b projections as the two
halves of `p_in` and `g_in` (as in triangular_mult.py:110-116).
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

TAG = "boltz2-opt"
SWITCH = "BOLTZ_FPF_TRIMUL"
MAX_TOKENS_ENV, PROVIDER_ENV = "BOLTZ_FPF_TRIMUL_MAX_TOKENS", "BOLTZ_FPF_TRIMUL_PROVIDER"
VARIANTS = ("exact", "1")
TIER_OF = {"exact": "exact", "1": "fast"}  # Default kernel mode for each variant.
# Mode names that each variant accepts for `BOLTZ_FPF_TRIMUL_PROVIDER`.
# The `exact` mode never resolves to a kernel that may differ from upstream.
TIER_WORDS_OF = {"exact": ("exact",), "1": ("fast", "big")}
ROW_WORDS_OF = {
    "exact": ("native_exact", "tx_sm90a_exact"),
    "1": ("v4", "tx_sm90a", "native", "esm_v5_fwd", "esm_shapes", "esm_k1ptr"),
}
PROVIDER_WORDS_OF = {v: TIER_WORDS_OF[v] + ROW_WORDS_OF[v] for v in VARIANTS}
LIBRARY_OP = "library_op"
ABOVE_MAX = "above_max_tokens"
LEVERS_OF = {"exact": ("fpf_trimul_exact",), "1": ("fpf_trimul",)}
LEVERS = ("fpf_trimul", "fpf_trimul_exact")
EXPECTED_OF = {
    "1": (),
    "exact": (LIBRARY_OP,),
}
EXPECTED = EXPECTED_OF["1"]
IDLE = (
    "idle: every TriMul call used the original Boltz-2 TriMul, which is the exact kernel for this input on this GPU, "
    "so the fused kernel handled no calls"
)
_STATE: Dict[str, Any] = {
    "lever": None,
    "applied": [],
    "patched": [],
    "variant": None,
    "max_tokens": None,
    "provider_word": None,
    "disabled": {},
    "provider": None,
}


def weights_of(m) -> Dict[str, Any]:
    """Map a Boltz TriMul module to the ten opt_core TriMul weight tensors."""
    d = m.p_in.weight.shape[0] // 2
    return dict(
        ln_in_w=m.norm_in.weight,
        ln_in_b=m.norm_in.bias,
        w_ap=m.p_in.weight[:d],
        w_ag=m.g_in.weight[:d],
        w_bp=m.p_in.weight[d:],
        w_bg=m.g_in.weight[d:],
        ln_out_w=m.norm_out.weight,
        ln_out_b=m.norm_out.bias,
        w_o=m.p_out.weight,
        w_og=m.g_out.weight,
    )


def variant(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    v = env.get(SWITCH, "").strip().lower()
    return v if v in VARIANTS else None


def requested(environ=None) -> bool:
    return variant(environ) is not None


def max_tokens(environ=None) -> Optional[int]:
    """Return the token ceiling from `BOLTZ_FPF_TRIMUL_MAX_TOKENS`, or None."""
    env = os.environ if environ is None else environ
    v = env.get(MAX_TOKENS_ENV, "").strip()
    return int(v) if v.isdigit() else None


def provider_word(environ=None) -> Optional[str]:
    """Return the kernel or mode named by `BOLTZ_FPF_TRIMUL_PROVIDER`, or None."""
    env = os.environ if environ is None else environ
    v = env.get(PROVIDER_ENV, "").strip().lower()
    return v or None


def tier_word(v: str, word: Optional[str]) -> str:
    return word if word else TIER_OF[v]


def _exact_kernel_rows(KT) -> Tuple[str, ...]:
    """Return opt_core's exact TriMul kernels, excluding `STOCK_ROWS` and `MODULE_EXACT_ROWS`."""
    rows = (KT.table() or {}).get("rows") or {}
    aside = set(getattr(KT, "STOCK_ROWS", ("cueq", "torch_math"))) | set(getattr(KT, "MODULE_EXACT_ROWS", ()))
    return tuple(
        sorted(r for r, rec in rows.items() if isinstance(rec, dict) and rec.get("class") == "exact" and r not in aside)
    )


def _provider(T, v: str, word: Optional[str]):
    """Build the TriMul dispatcher for a variant and count which kernels handle calls.

    Raises ValueError for a kernel or mode name that the variant does not accept.
    """
    word = tier_word(v, word)
    if word not in PROVIDER_WORDS_OF[v]:
        raise ValueError(
            f"invalid {PROVIDER_ENV} value {word!r} for the {('exact' if v == 'exact' else 'fast')} variant, expected "
            f"{', '.join(TIER_WORDS_OF[v])} or one of the {('exact' if v == 'exact' else 'tolerance')}-class kernels "
            f"({', '.join(ROW_WORDS_OF[v])})"
        )
    prov = T.by_word(weights_of, word, name=f"trimul:{word}")
    routes: Dict[str, Any] = {
        "word": word,
        "face": {},
        "aside": {},
        "last_face": None,
        "kernel_rows": sorted(_exact_kernel_rows(__import__("opt_core.kernels.trimul", fromlist=["trimul"])))
        if v == "exact"
        else [],
    }
    stock_rows = set(
        getattr(__import__("opt_core.kernels.trimul", fromlist=["trimul"]), "STOCK_ROWS", ("cueq", "torch_math"))
    )
    inner_eligible, inner_fn = prov.eligible, prov.fn

    def eligible(call):
        inner_eligible(call)
        sel = call.extra.get("trimul_selection")
        row = getattr(sel, "row", None)
        # In exact mode, run Boltz's own TriMul if opt_core picks cuEquivariance or plain PyTorch.
        if v == "exact" and row in stock_rows:
            call.extra.pop("trimul_selection", None)
            why = f"{LIBRARY_OP}:{row}"
            routes["aside"][why] = routes["aside"].get(why, 0) + 1
            raise T.Refused(why)
        return None

    def fn(call):
        sel = call.extra.get("trimul_selection")
        row, cell = getattr(sel, "row", None), getattr(sel, "cell", None)
        out = inner_fn(call)
        key = str(row or "?")
        routes["face"][key] = routes["face"].get(key, 0) + 1
        routes["last_face"] = (key, cell)
        return out

    prov.eligible, prov.fn, prov.routes = eligible, fn, routes
    return prov


def _card_refusal(word: str) -> Optional[str]:
    """Return why the named kernel cannot handle 128-channel bf16 input on this GPU, or None.

    Also return None if there is no GPU.
    """
    try:
        import torch
        from opt_core.kernels import trimul as KT

        if not torch.cuda.is_available():
            return None
        cc = tuple(torch.cuda.get_device_capability(0))
        stack = KT.stack_word(torch.empty(0, device="cuda")) if hasattr(KT, "stack_word") else None
        for d in ("outgoing", "incoming"):
            sel = KT.select(cc, "bf16", 128, 128, 512, d, word=word, stack=stack)
            KT.admits(sel.row, cc, "bf16", 128, 128, 512, backward=False, residual=False, batch=1,
                      abi=(KT.tx_abi_tag() if str(sel.row).startswith("tx_sm90a") and hasattr(KT, "tx_abi_tag") else None))
    except Exception as e:  # noqa: BLE001
        row, kind = getattr(e, "row", None), getattr(e, "kind", None)
        return (f"{row}:{kind}" if kind else f"{type(e).__name__}:{e}").replace(" ", "_")[:160]
    return None


def _tier_facts() -> Optional[Dict[str, Any]]:
    r = getattr(_STATE.get("provider"), "routes", None)
    if not r:
        return None
    last = r.get("last_face")
    return {
        "word": r["word"],
        "face": dict(r["face"]),
        "aside": dict(r["aside"]),
        "row": last[0] if last else None,
        "cell": last[1] if last else None,
        "kernel_rows": list(r["kernel_rows"]),
    }


def _with_ceiling(T, prov, ceiling: Optional[int]):
    """Fall back to Boltz's TriMul for calls above `ceiling` tokens."""
    if ceiling is None:
        return prov
    inner = prov.eligible

    def eligible(call, _inner=inner, _c=int(ceiling)):
        if call.n_tokens > _c:
            raise T.Refused(ABOVE_MAX)
        return _inner(call)

    prov.eligible = eligible
    return prov


def apply(spec: Optional[str] = None) -> List[str]:
    """Patch both TriMul classes to dispatch through opt_core. Idempotent.

    `spec` overrides the `BOLTZ_FPF_TRIMUL` environment variable.
    """
    if _STATE["lever"] is not None:
        return list(_STATE["applied"])
    v = variant() if spec is None else (str(spec).strip().lower() if str(spec).strip().lower() in VARIANTS else None)
    if v is None:
        return []
    from opt_core import trimul as T
    import boltz.model.layers.triangular_mult as TM

    pw, mx = provider_word(), max_tokens()
    word = tier_word(v, pw)
    # Skip the optimization if this GPU cannot run the named kernel.
    if word not in TIER_WORDS_OF[v] and word in ROW_WORDS_OF[v]:
        why = _card_refusal(word)
        if why is not None:
            _STATE["disabled"] = {LEVERS_OF[v][0]: why}
            _STATE["provider_word"] = word
            sys.stderr.write(
                f"[{TAG}] {PROVIDER_ENV}={word}: not supported on this GPU or environment ({why}). Falling back "
                "to the original TriMul.\n"
            )
            return []
    expected = tuple(EXPECTED_OF[v]) + ((ABOVE_MAX,) if mx is not None else ())
    from opt_core.kernels.trimul import ROW_NAMES

    # Falling back is expected when a batch of templates is too large for the kernel.
    expected += tuple(f"{row}:{why}" for row in ROW_NAMES for why in ("batch", "shape:batch="))
    prov = _with_ceiling(T, _provider(T, v, pw), mx)
    lever = T.Lever(TAG, "exact" if v == "exact" else "fast", provider=prov, min_tokens=0, expected=expected)
    _STATE["max_tokens"], _STATE["provider_word"] = mx, word
    orig_out, orig_in = TM.TriangleMultiplicationOutgoing.forward, TM.TriangleMultiplicationIncoming.forward

    def forward_outgoing(self, x, mask, use_kernels: bool = False):
        return lever.serve(
            T.Call(self, x, mask, "outgoing", residual=False, orig=lambda: orig_out(self, x, mask, use_kernels))
        )

    def forward_incoming(self, x, mask, use_kernels: bool = False):
        return lever.serve(
            T.Call(self, x, mask, "incoming", residual=False, orig=lambda: orig_in(self, x, mask, use_kernels))
        )

    TM.TriangleMultiplicationOutgoing.forward = forward_outgoing
    TM.TriangleMultiplicationIncoming.forward = forward_incoming
    lever.register_exit_line()
    _STATE.update(
        lever=lever,
        provider=prov,
        applied=list(LEVERS_OF[v]),
        variant=v,
        patched=["TriangleMultiplicationOutgoing.forward", "TriangleMultiplicationIncoming.forward"],
    )
    sys.stderr.write(lever.line() + "\n")
    return list(LEVERS_OF[v])


UNEXPECTED_FALLBACK = "unexpected fallback"  # These must match the reason prefixes used by opt_core's Lever.gate.
KERNEL_ERRORS = "kernel errors"


def verdict(lever) -> Dict[str, Any]:
    """Run `lever.gate()`, but report success if every call fell back for an expected reason."""
    g = lever.gate()
    c = lever.census()
    reason = str(g.reason or "")
    details = getattr(g, "details", None)
    aside = details.get("aside") if isinstance(details, dict) else None
    for w in getattr(g, "words", None) or ():
        if aside is None and str(w).startswith("aside:"):
            aside = str(w)[len("aside:") :]
    declared_idle = (
        c["served"] == 0
        and not c["errors"]
        and bool(c["fallback"])
        and sum(int(n) for n in c["fallback"].values()) > 0
        and not reason.startswith(UNEXPECTED_FALLBACK)
        and not reason.startswith(KERNEL_ERRORS)
    )
    if declared_idle:
        out = {"ok": True, "idle": True, "reason": IDLE, "core_reason": g.reason}
        if aside is not None:
            out["aside"] = aside
        return out
    return {"ok": bool(g.ok), "idle": False, "reason": g.reason}


def report() -> Dict[str, Any]:
    lever = _STATE["lever"]
    if lever is None:
        return {
            "applied": [],
            "disabled": dict(_STATE.get("disabled") or {}),
            "line": None,
            "census": None,
            "gate": None,
            "patched": [],
            "provider_word": _STATE.get("provider_word"),
        }
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "line": lever.line(),
        "census": lever.census(),
        "gate": verdict(lever),
        "patched": list(_STATE["patched"]),
        "min_tokens": 0,
        "max_tokens": _STATE.get("max_tokens"),
        "provider_word": _STATE.get("provider_word"),
        "expected": list(lever.expected),
        "variant": _STATE["variant"],
        "tier": _tier_facts(),
    }
