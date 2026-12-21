"""Fused Boltz-2 pair stacks that update one copy of the pair tensor z in place.

Configured by BOLTZ_PAIRFUSE="<residency>[,<site>=<impl>...]", where the residency is the dtype of
the copy. With bf16 residency, z is rounded to bf16 after each pair sub-layer. The f16 residency
needs `trimul=v4` and `transition=core.<name>`, and values above 65,504 become infinity. A
Triton kernel replaces AttentionPairBias.proj_z in the sequence track. msal_forward follows upstream's
MSALayer.forward (trunkv2.py: its four statements verbatim), except that the last one, the pair
layer, runs on the copy. Unsupported stacks run the original forward.

After one eager call with the same shape and mask tensor, a fused stack makes no host syncs, so CUDA
graphs can capture it.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import time
import weakref
from typing import Any, Dict, List, Optional

import torch

TAG = "boltz2-opt"
NAME = "LOCAL.boltz2.pairfuse"
RESIDENCIES = {"bf16": torch.bfloat16, "f16": torch.float16, "fp32": torch.float32}
# Implementation names and descriptions for each site in BOLTZ_PAIRFUSE.
PROVIDERS = {
    "trimul": {
        "v4": "Triangle multiplication with the opt_core fpf_trimul_v4 kernel, with the residual added in place."
    },
    "triatt": {
        "k2b": "Triangle attention block from opt_core.attn.pair_fused with the k2b attention core.",
        "flash": "The same block with the flash_triattn attention core.",
        "core.<word>": (
            "The same block with the attention core chosen by opt_core.kernels.triattn from a mode or kernel name "
            "(core.fast, core.big, core.exact, core.k2b, ...)."
        ),
        "default": "The same block with its own default attention core from opt_core.attn.pair_fused.",
    },
    "transition": {
        "fpf": "Pair transition from opt_core.attn.pair_fused with fused LayerNorm, with the residual added in place.",
        "core.<word>": (
            "Pair transition from opt_core.kernels.transition, chosen by mode or kernel name "
            "(core.fast, core.v2:fast, core.v1:lnfused, ...), with the residual added in place."
        ),
    },
    "pairbias": {
        "pf": (
            "Triton kernel that computes the sequence-attention pair bias (LayerNorm and projection in "
            "fp32) in one pass over z."
        )
    },
}
# `core.<name>` selects an opt_core kernel or mode. Unknown names raise when parsed.
CORE_PREFIX = "core."
# Triangle attention kernels to accept when opt_core suggests a fallback.
HANDABLE_ROWS = ("k2b", "flash", "k2", "cuda_sm90a", "triattn_native", "exact_headsplit")
PICK_ENV = {"triatt": "BOLTZ_PAIRFUSE_TRIATT", "trimul": "BOLTZ_PAIRFUSE_TRIMUL"}
TIER_PICK_WORDS = ("exact", "fast", "big")  # Mode names that all CORE_SITES accept after `core.`.
CORE_SITES = ("trimul", "triatt", "transition")
# Default kernel for each site.
DEFAULT_PICKS = {"trimul": "v4", "triatt": "core.fast", "transition": "fpf", "pairbias": "pf"}
RESIDENCY_PICKS = {"bf16": {"triatt": "core.fast"}}  # Per-residency overrides of DEFAULT_PICKS.
PF_DEFAULT_CORE = "default"  # Must match opt_core.attn.pair_fused.DEFAULT_CORE.


def default_picks(residency=None) -> dict:
    d = dict(DEFAULT_PICKS)
    d.update(RESIDENCY_PICKS.get(str(residency or "").strip().lower(), {}))
    return d


def core_word(pick) -> Optional[str]:
    """Return the name after the `core.` prefix, or None if there is none."""
    return (
        pick[len(CORE_PREFIX) :]
        if isinstance(pick, str) and pick.startswith(CORE_PREFIX) and len(pick) > len(CORE_PREFIX)
        else None
    )


def core_words(site: str) -> tuple:
    if site == "triatt":
        from opt_core.kernels import triattn as KA

        return tuple(KA.ROW_NAMES) + tuple(KA.TIER_WORDS)
    if site == "trimul":
        from opt_core.kernels import trimul as KT

        return tuple(KT.ROW_NAMES) + tuple(KT.TIER_WORDS)
    if site == "transition":
        from opt_core.kernels import transition as KX

        return tuple(KX.ROW_NAMES) + tuple(KX.TIER_WORDS)
    return ()


FP32_ROWS_ADMITTED = False  # fp32 residency needs pair_fused kernels that are not enabled.


def parse_word(word: str, environ=None):
    """Parse a BOLTZ_PAIRFUSE value into (residency, picks).

    Picks may also come from the variables in PICK_ENV.
    """
    toks = [t.strip().lower() for t in str(word).split(",") if t.strip()]
    if not toks or toks[0] not in RESIDENCIES:
        raise ValueError(
            f"{NAME}: invalid residency {toks[0] if toks else word!r}, expected one of {tuple(RESIDENCIES)}"
        )
    env = os.environ if environ is None else environ
    for site, key in PICK_ENV.items():  # Explicit `<site>=<impl>` tokens override PICK_ENV variables.
        v = str(env.get(key, "")).strip().lower()
        if v and not any(t.startswith(site + "=") for t in toks[1:]):
            toks.append(f"{site}={v}")
    picks = default_picks(toks[0])
    for t in toks[1:]:
        if "=" not in t:
            raise ValueError(f"{NAME}: invalid option {t!r}, expected <site>=<impl>")
        site, impl = t.split("=", 1)
        if site not in PROVIDERS:
            raise ValueError(f"{NAME}: unknown site {site!r} (sites: {sorted(PROVIDERS)})")
        if impl not in PROVIDERS[site]:
            w = core_word(impl) if site in CORE_SITES else None
            if w is None or (w.split("@")[0] not in TIER_PICK_WORDS and w.split("@")[0] not in core_words(site)):
                raise ValueError(
                    f"{NAME}: implementation {impl!r} not supported for site {site} (supported: "
                    f"{sorted(PROVIDERS[site])}"
                    + (f", core.<{'|'.join(core_words(site))}>" if site in CORE_SITES else "")
                    + ")"
                )
        picks[site] = impl
    return toks[0], picks


NMIN = 128  # Token counts below this run the original forward.
C_SERVED = (128,)

_STATE: Dict[str, Any] = {
    "applied": False,
    "residency": None,
    "picks": {},
    "orig": {},
    "t_apply": None,
    "proj_z_patched": [],
    "word": None,
    "handed_triatt": {},
}
TRIATT_SITE_WORDS = {
    "cueq": "triatt_cueq",
    "k2b": "triatt_k2b",
    "flash": "triatt_flash",
    "default": "triatt_default",
    "core": "triatt_core",
}
SITE_WORDS = (
    ("trimul", "trimul_core") + tuple(TRIATT_SITE_WORDS.values()) + ("transition", "pair_bias", "pair_bias_stock")
)
STATS: Dict[str, Any] = {
    "stack_calls": 0,
    "stack_served": 0,
    "served_by": {},
    "fallback": {},
    "layers": 0,
    "noseq_layers": 0,
    "sites": {w: 0 for w in SITE_WORDS},
    "core_cells": {},
    "handed": {},
    "mask_trivial": 0,
    "mask_real": 0,
    "mask_pred_synced": 0,
    "mask_pred_cached": 0,
    "mask_pred_given": 0,
    "host_syncs": 0,
    "errors": {},
    "shapes": {},
    "alloc": {},
    "first_served": None,
}


def _count(d: dict, k: str, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


_PB = {"kernel": None}


def _pair_bias_kernel():
    if _PB["kernel"] is not None:
        return _PB["kernel"]
    import triton
    import triton.language as tl

    @triton.jit
    def _pb_kernel(
        z_ptr, lnw_ptr, lnb_ptr, w_ptr, out_ptr, M, stride_zr, eps, C: tl.constexpr, H: tl.constexpr, BM: tl.constexpr
    ):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < M
        cols = tl.arange(0, C)
        r64 = rows.to(tl.int64)
        # [BM, C], cast to fp32 in registers.
        x = tl.load(z_ptr + r64[:, None] * stride_zr + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=1) / C
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / C
        rstd = 1.0 / tl.sqrt(var + eps)
        lnw = tl.load(lnw_ptr + cols).to(tl.float32)
        lnb = tl.load(lnb_ptr + cols).to(tl.float32)
        y = xc * rstd[:, None] * lnw[None, :] + lnb[None, :]
        hh = tl.arange(0, H)
        acc = tl.zeros([BM, H], dtype=tl.float32)
        for h in tl.static_range(H):  # Project with fp32 FMA reductions, avoiding tensor cores and TF32.
            w_h = tl.load(w_ptr + h * C + cols).to(tl.float32)
            col = tl.sum(y * w_h[None, :], axis=1)
            acc = tl.where(hh[None, :] == h, col[:, None], acc)
        # Store as out[h, row], folding in the 'b i j h -> b h i j' rearrange.
        optr = out_ptr + hh[None, :].to(tl.int64) * M + r64[:, None]
        tl.store(optr, acc, mask=rmask[:, None])

    _PB["kernel"] = _pb_kernel
    return _pb_kernel


def pair_bias(
    z: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor, w: torch.Tensor, eps: float = 1e-5, BM: int = 64
) -> torch.Tensor:
    """Compute AttentionPairBias.proj_z in one pass over z, returning [B, H, N, N] fp32.

    z is [B, N, N, C] with a contiguous last dim. w is [H, C].
    """
    import triton

    assert z.dim() == 4 and z.stride(-1) == 1
    B, N, N2, C = z.shape
    H = int(w.shape[0])
    out = torch.empty((B, H, N, N2), dtype=torch.float32, device=z.device)
    k = _pair_bias_kernel()
    M = N * N2
    w32 = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    lw = ln_w if ln_w.dtype == torch.float32 else ln_w.float()
    lb = ln_b if ln_b.dtype == torch.float32 else ln_b.float()
    for b in range(B):
        zb = z[b]
        if not (zb.stride(1) == C and zb.stride(0) == N2 * C):
            zb = zb.contiguous()
        grid = (triton.cdiv(M, BM),)
        k[grid](zb, lw, lb, w32, out[b], M, C, float(eps), C=C, H=H, BM=BM, num_warps=4)
    return out


class FusedProjZ(torch.nn.Module):
    """Replace one AttentionPairBias.proj_z with the Triton pair_bias kernel.

    Unsupported inputs run the original module on z.float(). An fp32 z also runs the original, so
    that its result does not depend on whether an earlier call installed this module.
    """

    def __init__(self, orig: torch.nn.Sequential):
        super().__init__()
        self.orig = orig
        ln, lin = orig[0], orig[1]
        self.eps = float(ln.eps)
        self.ok = (
            isinstance(ln, torch.nn.LayerNorm)
            and isinstance(lin, torch.nn.Linear)
            and lin.bias is None
            and ln.weight is not None
            and int(lin.weight.shape[1]) in (64, 128, 256)
            and int(lin.weight.shape[0]) in (4, 8, 16, 32, 64)
        )

    def forward(self, z):
        if (
            self.ok
            and torch.is_tensor(z)
            and z.is_cuda
            and z.dim() == 4
            and z.dtype in (torch.bfloat16, torch.float16)
            and z.shape[-1] == self.orig[1].weight.shape[1]
        ):
            _count(STATS["sites"], "pair_bias")
            return pair_bias(z, self.orig[0].weight, self.orig[0].bias, self.orig[1].weight, self.eps)
        _count(STATS["sites"], "pair_bias_stock")
        return self.orig(z.float() if torch.is_tensor(z) and z.dtype != torch.float32 else z)


class SiteRefused(Exception):
    def __init__(self, site: str, reason: str):
        super().__init__(f"{site}:{reason}")
        self.site, self.reason = site, reason


def _trimul_weights(m):
    w = getattr(m, "_pairfuse_w", None)
    if w is None:
        from opt_core.kernels.fpf_trimul_v4 import generic as G
        from boltz2_opt.trimul import weights_of
        import torch

        w = G.pack_weights(**weights_of(m))
        # Don't cache weights packed during CUDA graph capture, which have no values until replay.
        if not (torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()):
            m._pairfuse_w = w
    return w


def _trimul_pick() -> str:
    return (_STATE.get("picks") or DEFAULT_PICKS).get("trimul", "v4")


def trimul_site(m, z4: torch.Tensor, *, outgoing: bool, mask, res_out: torch.Tensor) -> torch.Tensor:
    """Run triangle multiplication with the configured kernel."""
    pick = _trimul_pick()
    w = core_word(pick)
    if w is not None:
        return _trimul_site_core(m, z4, outgoing=outgoing, mask=mask, res_out=res_out, word=w)
    return _trimul_site_v4(m, z4, outgoing=outgoing, mask=mask, res_out=res_out)


_CORE_TRIMUL_CACHE: Dict[Any, Any] = {}  # One process-wide cache, shared by all modules.


def _core_trimul_weights(m):
    w = getattr(m, "_pairfuse_core_w", None)
    if w is None:
        from boltz2_opt.trimul import weights_of

        w = m._pairfuse_core_w = dict(weights_of(m))
    return w, _CORE_TRIMUL_CACHE


def _note_core_cell(site: str, N: int, text: str) -> None:
    key = f"{site}@{int(N)}"
    if key not in STATS["core_cells"]:
        STATS["core_cells"][key] = str(text)
        print(f"[{TAG}] {NAME} CORE-CELL site={site} n={int(N)} {text}", file=sys.stderr, flush=True)


def _trimul_site_core(m, z4: torch.Tensor, *, outgoing: bool, mask, res_out: torch.Tensor, word: str) -> torch.Tensor:
    """Compute z + TriMul(z) with opt_core.kernels.trimul into `res_out`."""
    from opt_core.kernels import trimul as KT

    w, cache = _core_trimul_weights(m)
    try:
        out = KT.triangle_multiplication(
            z4, mask, direction="outgoing" if outgoing else "incoming", weights=w, word=word, residual=True, cache=cache
        )
    except KT.Refusal as e:
        raise SiteRefused(
            "trimul", (f"{e.row}:{e.kind}" if getattr(e, "row", None) else str(e.kind)).replace(" ", "_")[:120]
        )
    if out.data_ptr() != res_out.data_ptr() or out.dtype != res_out.dtype or tuple(out.shape) != tuple(res_out.shape):
        res_out.copy_(out.reshape(res_out.shape))
    _count(STATS["sites"], "trimul_core")
    return res_out


def _float16_kw(z: torch.Tensor) -> dict:
    """Return `float16=True` kwargs for opt_core kernels when z is float16."""
    return {"float16": True} if z.dtype == torch.float16 else {}


def _trimul_site_v4(m, z4: torch.Tensor, *, outgoing: bool, mask, res_out: torch.Tensor) -> torch.Tensor:
    """Write z + TriMul(z) into `res_out` with the fpf_trimul_v4 kernel.

    `res_out` may alias z4.
    """
    from opt_core.kernels.fpf_trimul_v4 import generic as G, kernels as GK

    w = _trimul_weights(m)
    try:
        cfg = G._check(z4, mask, w, None, None, **_float16_kw(z4))
        pk = (str(z4.device), int(w["C"]), int(w["D"]), bool(w.get("has_bias")), z4.dtype == torch.float32)
        if pk not in G._PROBES:
            STATS["host_syncs"] += 1  # The probe synchronizes with the host.
            if G.probe(z4.device, pk[1], pk[2], pk[3], pk[4]) is not None:
                cfg = G._check(z4, mask, w, None, None, **_float16_kw(z4))
    except G.TrimulUnsupported as e:
        raise SiteRefused("trimul", e.reason)
    G.COUNTS["generic_calls"] += 1
    out = G.CELLS.run(
        lambda cc_: GK.trimul_v4_forward(
            z4, bool(outgoing), mask, w, cc_, eps=1e-5, residual=True, stock_round=G._STOCK_ROUND, pad=16, out=res_out
        ),
        cfg,
        z4.device,
    )
    G.COUNTS["generic_served"] += 1
    _count(STATS["sites"], "trimul")
    return out


def _triatt_weights(m, device):
    W = getattr(m, "_opt_pairblock_W", None)  # Shared with boltz2_opt.pairblock.
    if W is None:
        from opt_core.attn import pair_fused as PF
        from boltz2_opt.pairblock import weights_of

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
        m._opt_pairblock_W = W
    return W


def _triatt_pick() -> str:
    return (_STATE.get("picks") or DEFAULT_PICKS).get("triatt", DEFAULT_PICKS["triatt"])


def _core_for(n_tokens: int):
    """Return (attention core, counter name) for this token count."""
    pick = _triatt_pick()
    handed = _STATE["handed_triatt"].get(int(n_tokens))
    if handed is not None:
        pick = handed if handed in ("k2b", "flash", "default") else CORE_PREFIX + handed
    if pick == "flash":
        return "flash_triattn", TRIATT_SITE_WORDS["flash"]
    if pick == "default":
        return PF_DEFAULT_CORE, TRIATT_SITE_WORDS["default"]
    w = core_word(pick)
    if w is not None:
        from boltz2_opt.pairblock import core_callable

        return core_callable(w), TRIATT_SITE_WORDS["core"]
    return "k2b", TRIATT_SITE_WORDS["k2b"]


def triatt_site(m, z4: torch.Tensor, *, ending: bool, mask, inplace: bool):
    """Run triangle attention for the starting or ending node.

    With inplace=True, add the update to z4 and return z4. Otherwise return the bf16 update.
    """
    from opt_core.attn import pair_fused as PF

    W = _triatt_weights(m, z4.device)
    core, word = _core_for(int(z4.shape[-2]))
    scale = 1.0 / math.sqrt(m.mha.c_hidden)
    try:
        r = PF.tri_attn_block(
            z4,
            W,
            mask=mask,
            ending=ending,
            residual=inplace,
            impl="fpf",
            core=core,
            ln="fused",
            scale=scale,
            **_float16_kw(z4),
        )
    except PF.Unsupported as e:
        raise SiteRefused("triatt", e.reason)
    except Exception as e:
        if type(e).__name__ == "CoreRefused":
            raise SiteRefused("triatt", f"core:{getattr(e, 'row', '?')}:{getattr(e, 'kind', '?')}") from None
        raise
    _count(STATS["sites"], word)
    return r


def _transition_weights(m, device):
    T = getattr(m, "_opt_transition_T", None)
    if T is None:
        from opt_core.attn import pair_fused as PF
        from boltz2_opt.transition import weights_of

        w = weights_of(m)
        T = PF.pack_transition_weights(
            ln_w=w["ln_w"], ln_b=w["ln_b"], w_a=w["w_a"], w_b=w["w_b"], w_out=w["w_out"], eps=w["eps"], device=device
        )
        m._opt_transition_T = T
    return T


def _core_transition_weights(m, device):
    W = getattr(m, "_opt_transition_W", None)
    if W is None:
        from opt_core.kernels import transition as KT
        from boltz2_opt.transition import weights_of

        w = weights_of(m)
        W = KT.pack(
            w_a=w["w_a"], w_b=w["w_b"], w_o=w["w_out"], ln_w=w["ln_w"], ln_b=w["ln_b"], eps=w["eps"], device=device
        )
        m._opt_transition_W = W
    return W


def transition_pick() -> str:
    return (_STATE.get("picks") or DEFAULT_PICKS).get("transition", "fpf")


def transition_site(m, z4: torch.Tensor, *, inplace: bool):
    """Run the pair transition in place, or return its bf16 update."""
    from opt_core.attn import pair_fused as PF

    pick = transition_pick()
    if pick.startswith("core."):
        from opt_core.kernels import transition as KT

        W = _core_transition_weights(m, z4.device)
        try:
            r, sel = KT.transition(
                z4,
                W,
                word=pick[5:],
                residual=bool(inplace),
                out=(z4 if inplace else None),
                n_tokens=int(z4.shape[-2]),
                family="pair",
                **_float16_kw(z4),
            )
        except KT.Refusal as e:
            raise SiteRefused(
                "transition", "core:%s:%s" % (getattr(e, "row", None) or pick[5:], str(getattr(e, "kind", e))[:60])
            )
        rw = (
            sel.row
            + ((":" + sel.variant) if getattr(sel, "variant", None) else "")
            + (
                ("@" + "".join(f"{k.lower()}{v}" for k, v in sel.cfg.items()))
                if isinstance(getattr(sel, "cfg", None), dict)
                else (("@" + str(sel.cfg)) if getattr(sel, "cfg", None) else "")
            )
        )
        STATS.setdefault("transition_rows", {})
        STATS["transition_rows"][rw] = STATS["transition_rows"].get(rw, 0) + 1
        _count(STATS["sites"], "transition")
        return r
    T = _transition_weights(m, z4.device)
    try:
        if inplace:
            r = PF.transition(z4, T, residual=True, ln="fused", out=z4)
        else:
            r = PF.transition(z4, T, residual=False, ln="fused")
    except PF.Unsupported as e:
        raise SiteRefused("transition", e.reason)
    _count(STATS["sites"], "transition")
    return r


def _autocast_bf16(z) -> bool:
    return bool(z.is_cuda and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16)


def _stack_word(first_layer, z, use_kernels: bool, training: bool) -> Optional[str]:
    """Return None if the fused path supports this stack, else the fallback reason."""
    if training:
        return "training"
    if not use_kernels:
        return "kernels_off"
    if not (torch.is_tensor(z) and z.dim() == 4 and z.dtype in (torch.float32, torch.bfloat16) and _autocast_bf16(z)):
        return "autocast_off"
    C, N = int(z.shape[-1]), int(z.shape[-2])
    if C not in C_SERVED:
        return f"c:{C}"
    if N < NMIN:
        return "below_min_tokens"
    key = (N, str(z.device), _STATE["residency"])
    cache = getattr(first_layer, "_pairfuse_elig", None)
    if cache is None:
        cache = first_layer._pairfuse_elig = {}
    if key in cache:
        return cache[key] or None
    word = _probe_sites(first_layer, z)
    cache[key] = word or ""
    return word


def _probe_core_triatt(mod, zp, word: str):
    """Check the requested triangle attention kernel and select a fallback if needed.

    Returns (ok, reason).
    """
    try:
        from opt_core.kernels import triattn as KA

        cc = torch.cuda.get_device_capability(zp.device)
        N = int(zp.shape[-2])
        D = int(mod.mha.c_hidden)
        H = int(mod.mha.no_heads)
        stack = None
        if tuple(cc) == (9, 0) and (word.split("@")[0] in ("cuda_sm90a", "triattn_native") or word in TIER_PICK_WORDS):
            from opt_core.kernels.triattn import cuda_sm90a as _C

            stack = _C.stack_key()  # Lets select() rule out CUDA kernels with no matching prebuilt binary.
        sel = KA.select(cc, "bf16", D, H, N, word=word, stack=stack)
    except Exception as e:  # noqa: BLE001
        row, kind, fb = getattr(e, "row", None), getattr(e, "kind", None), getattr(e, "fallback", None)
        reason = (f"{row}:{kind}" if kind else f"{type(e).__name__}:{e}").replace(" ", "_")[:160]
        if kind and str(kind).startswith("unknown_word") and word in TIER_PICK_WORDS and word != "fast":
            _STATE["handed_triatt"][N] = "fast"
            _note_core_cell("triatt", N, f"handed {word}->fast (core_word_absent:{word})")
            _count(STATS["handed"], f"triatt@{N}:{word}->fast:core_word_absent")
            return _probe_core_triatt(mod, zp, "fast")
        if kind and isinstance(fb, str) and fb in HANDABLE_ROWS:
            _STATE["handed_triatt"][N] = fb
            _note_core_cell("triatt", N, f"handed {word}->{fb} ({reason})")
            _count(STATS["handed"], f"triatt@{N}:{word}->{fb}:{kind}".replace(" ", "_")[:200])
            if fb in ("k2b", "flash"):
                return True, ""
            return _probe_core_triatt(mod, zp, fb)
        if kind and str(kind).startswith("no_cell"):
            _STATE["handed_triatt"][N] = "default"
            _note_core_cell("triatt", N, f"handed {word}->default ({reason})")
            _count(STATS["handed"], f"triatt@{N}:{word}->default:{kind}".replace(" ", "_")[:200])
            return True, ""
        return False, reason
    _note_core_cell("triatt", N, KA.describe(sel))
    return True, ""


def _probe_core_trimul(mod, zp, word: str):
    try:
        from opt_core.kernels import trimul as KT

        w, _cache = _core_trimul_weights(mod)
        cc = KT._device_cc(zp)
        prec, _cdt = KT.call_precision(zp)
        dt = prec.split("_")[-1] if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
        res = "fp32" if prec.startswith("f32z_") else None
        N, C, D = int(zp.shape[-2]), int(zp.shape[-1]), int(w["w_ap"].shape[0])
        # Selecting again would erase opt_core's record of a fallback and its warning.
        if f"trimul@{N}" in STATS["core_cells"]:
            return True, ""
        sels = []
        for d in ("outgoing", "incoming"):
            sel = KT.select(
                cc, dt, C, D, N, d, word=word, residency=res, stack=KT.stack_word(zp), tf32=(prec == "tf32")
            )
            KT.admits(
                sel.row,
                cc,
                dt,
                C,
                D,
                N,
                residency=res,
                backward=False,
                residual=True,
                batch=int(zp.shape[0]),
                abi=(KT.tx_abi_tag() if str(sel.row).startswith("tx_sm90a") else None),
            )
            sels.append(sel)
    except Exception as e:  # noqa: BLE001
        row, kind = getattr(e, "row", None), getattr(e, "kind", None)
        return False, (f"{row}:{kind}" if kind else f"{type(e).__name__}:{e}").replace(" ", "_")[:160]
    _note_core_cell("trimul", N, " | ".join(KT.describe(s) for s in sels))
    return True, ""


def _probe_sites(layer, z) -> Optional[str]:
    """Return None if the pair sub-layer kernels support this shape, else a fallback reason."""
    res_dt = RESIDENCIES[_STATE["residency"]]
    N = int(z.shape[-2])
    dev = z.device
    # Probe tensor of the resident dtype. Its values are never read.
    zp = torch.empty((1, N, N, int(z.shape[-1])), dtype=res_dt, device=dev)
    try:
        try:
            from opt_core.kernels.fpf_trimul_v4 import generic as G
            from opt_core.attn import pair_fused as PF
        except ImportError as e:
            return "import:" + getattr(e, "name", None) or "import"
        if core_word(_trimul_pick()) is not None:
            ok, reason = _probe_core_trimul(layer.tri_mul_out, zp, core_word(_trimul_pick()))
        else:
            ok, reason = G.supported(zp, None, weights=_trimul_weights(layer.tri_mul_out), **_float16_kw(zp))
        if not ok:
            return _no_cell_word("trimul", reason) or ("trimul:" + str(reason))
        if core_word(_triatt_pick()) is not None:
            ok, reason = _probe_core_triatt(layer.tri_att_start, zp, core_word(_triatt_pick()))
            if not ok:
                return "triatt:" + str(reason)
        core, _ = _core_for(N)
        inplace = _STATE["residency"] != "fp32"
        for mod, ending in ((layer.tri_att_start, False), (layer.tri_att_end, True)):
            ok, reason = PF.supported_triattn(
                zp,
                _triatt_weights(mod, dev),
                None,
                impl="fpf",
                core=core,
                ending=ending,
                ln="fused",
                residual=inplace,
                **_float16_kw(zp),
            )
            if not ok:
                return "triatt:" + _short(reason)
        if transition_pick().startswith("core."):
            from opt_core.kernels import transition as KT

            Wc = _core_transition_weights(layer.transition_z, dev)
            try:
                sel = KT.select(
                    transition_pick()[5:],
                    c=int(zp.shape[-1]),
                    hidden=Wc.hidden,
                    n_tokens=N,
                    dtype="bf16",
                    family="pair",
                    residual=inplace,
                    mask=False,
                    device=dev,
                    rows_count=int(zp.numel() // zp.shape[-1]),
                )
            except KT.Refusal as e:
                nc = _no_cell_word("transition", str(getattr(e, "kind", "") or ""))
                if nc:
                    return nc
                return "transition:core:%s:%s" % (
                    getattr(e, "row", None) or transition_pick()[5:],
                    _short(str(getattr(e, "kind", e))),
                )
            if sel.row in getattr(KT, "STOCK_ROWS", ("torch_swiglu", "engine_module", "compile")):
                return f"{NO_CELL}:transition:stock:{sel.row}"  # Reported as an expected fallback, not an error.
        else:
            ok, reason = PF.supported_transition(
                zp, _transition_weights(layer.transition_z, dev), impl="fpf", ln="fused", residual=inplace
            )
            if not ok:
                return "transition:" + _short(reason)
    finally:
        del zp
    return None


NO_CELL = "no_cell"


def _no_cell_word(site: str, reason) -> Optional[str]:
    r = str(reason or "")
    if "no_cell" not in r:
        return None
    detail = r[r.index("no_cell") + len("no_cell") :].lstrip(":").split(" ")[0][:60]
    return f"{NO_CELL}:{site}:{detail}" if detail else f"{NO_CELL}:{site}"


def _short(r: str) -> str:
    if r.startswith("no-cell:"):
        parts = r.split(":")
        return ":".join(parts[:4])
    return r.split(" ")[0][:60]


def _draw(device, columnwise: bool, B: int, N: int) -> None:
    """Make the same torch.rand draw as get_dropout_mask, so later CUDA RNG draws match upstream."""
    shape = (B, 1, N, 1) if columnwise else (B, N, 1, 1)
    torch.rand(shape, dtype=torch.float32, device=device)


class _Ctx:
    __slots__ = ("mask_trimul", "mask_att", "inplace", "B", "N")


# Cached results of mask_is_trivial(), and the override set by mask_predicate().
_MASK_PRED: List[Any] = []  # [(weakref(tensor), version, value)], most recent first, at most 8.
_MASK_GIVEN: Dict[str, Any] = {"value": None}


def _mask_ver(t) -> int:
    """Return the tensor's version counter, or -1 for inference tensors, which have none."""
    try:
        return -1 if t.is_inference() else int(t._version)
    except RuntimeError:
        return -1


def _mask_pred_lookup(pair_mask) -> Optional[bool]:
    ver = _mask_ver(pair_mask)
    for i, (ref, v, val) in enumerate(_MASK_PRED):
        if ref() is pair_mask and v == ver:
            if i:
                _MASK_PRED.insert(0, _MASK_PRED.pop(i))
            return val
    return None


def _mask_pred_store(pair_mask, val: bool) -> None:
    _MASK_PRED[:] = [e for e in _MASK_PRED if e[0]() is not None]
    _MASK_PRED.insert(0, (weakref.ref(pair_mask), _mask_ver(pair_mask), val))
    del _MASK_PRED[8:]


def mask_is_trivial(pair_mask) -> bool:
    """Return True if pair_mask is None or all ones, caching the result per tensor."""
    if pair_mask is None:
        return True
    given = _MASK_GIVEN["value"]
    if given is not None:
        STATS["mask_pred_given"] += 1
        return bool(given)
    val = _mask_pred_lookup(pair_mask)
    if val is not None:
        STATS["mask_pred_cached"] += 1
        return val
    val = bool((pair_mask == 1).all())
    STATS["mask_pred_synced"] += 1
    STATS["host_syncs"] += 1
    _mask_pred_store(pair_mask, val)
    return val


@contextlib.contextmanager
def mask_predicate(trivial: Optional[bool]):
    """Declare whether pair masks inside this context are all ones, instead of checking them.

    A CUDA graph captured with trivial=True must not be replayed for a padded input.
    """
    prev = _MASK_GIVEN["value"]
    _MASK_GIVEN["value"] = trivial
    try:
        yield
    finally:
        _MASK_GIVEN["value"] = prev


def primed(module, z, pair_mask=None) -> Dict[str, Any]:
    """Report whether a fused-path call would run without host syncs or first-call setup.

    Returns {'ok': bool, 'missing': [...]}. Issues no GPU work.
    """
    missing: List[str] = []
    layers = getattr(module, "layers", None)
    first = layers[0] if layers is not None and len(layers) else getattr(module, "pairformer_layer", None)
    if first is None:
        return {"ok": False, "missing": ["module kind not supported"]}
    if torch.is_tensor(z) and z.dim() == 4:
        key = (int(z.shape[-2]), str(z.device), _STATE["residency"])
        if key not in (getattr(first, "_pairfuse_elig", None) or {}):
            missing.append(f"eligibility not cached for N={key[0]} (no eager call of this shape yet)")
    else:
        missing.append("z is not a [B,N,N,C] tensor")
    if pair_mask is not None and _MASK_GIVEN["value"] is None and _mask_pred_lookup(pair_mask) is None:
        missing.append(
            "mask predicate neither given (mask_predicate) nor cached for this tensor: the call "
            "would issue one host sync"
        )
    if _trimul_pick() == "v4":
        try:
            from opt_core.kernels.fpf_trimul_v4 import generic as G

            want_fp32 = _STATE["residency"] == "fp32"
            if not any(len(pk) >= 5 and pk[1] == 128 and bool(pk[4]) == want_fp32 for pk in G._PROBES):
                missing.append("trimul v4 warm probe has not run for this dtype")
        except Exception as e:  # Diagnostic only, so never raise.
            missing.append("trimul probe state unreadable: " + type(e).__name__)
    return {"ok": not missing, "missing": missing}


def _make_ctx(zr: torch.Tensor, pair_mask) -> _Ctx:
    ctx = _Ctx()
    ctx.B, ctx.N = int(zr.shape[0]), int(zr.shape[1])
    ctx.inplace = _STATE["residency"] != "fp32"
    trivial = mask_is_trivial(pair_mask)
    if trivial:
        STATS["mask_trivial"] += 1
        ctx.mask_trimul = None
        ctx.mask_att = None
    else:
        STATS["mask_real"] += 1
        pm = pair_mask if pair_mask.dim() == 3 else pair_mask.unsqueeze(0)
        pm = pm.to(dtype=torch.float32).contiguous()
        ctx.mask_trimul = pm if ctx.B > 1 else pm[0]
        ctx.mask_att = pm
    return ctx


def _pair_sublayers(layer, zr: torch.Tensor, ctx: _Ctx) -> torch.Tensor:
    """Run the five pair statements of PairformerLayer / PairformerNoSeqLayer on zr in place."""
    dev = zr.device
    B, N = ctx.B, ctx.N
    # z = z + dropout * self.tri_mul_out(z, mask=pair_mask)
    _draw(dev, False, B, N)
    trimul_site(layer.tri_mul_out, zr, outgoing=True, mask=ctx.mask_trimul, res_out=zr)
    # z = z + dropout * self.tri_mul_in(z, mask=pair_mask)
    _draw(dev, False, B, N)
    trimul_site(layer.tri_mul_in, zr, outgoing=False, mask=ctx.mask_trimul, res_out=zr)
    # z = z + dropout * self.tri_att_start(z, mask=pair_mask, ...)
    _draw(dev, False, B, N)
    if ctx.inplace:
        triatt_site(layer.tri_att_start, zr, ending=False, mask=ctx.mask_att, inplace=True)
    else:
        zr.add_(triatt_site(layer.tri_att_start, zr, ending=False, mask=ctx.mask_att, inplace=False))
    # z = z + dropout * self.tri_att_end(z, mask=pair_mask, ...)   (column-wise draw)
    _draw(dev, True, B, N)
    if ctx.inplace:
        triatt_site(layer.tri_att_end, zr, ending=True, mask=ctx.mask_att, inplace=True)
    else:
        zr.add_(triatt_site(layer.tri_att_end, zr, ending=True, mask=ctx.mask_att, inplace=False))
    # z = z + self.transition_z(z)
    if ctx.inplace:
        transition_site(layer.transition_z, zr, inplace=True)
    else:
        zr.add_(transition_site(layer.transition_z, zr, inplace=False))
    return zr


def _seq_sublayers(layer, s: torch.Tensor, zr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Run PairformerLayer's sequence-track code, verbatim except `z=z.float()` -> `z=zr`."""
    att = layer.attention
    if not isinstance(att.proj_z, FusedProjZ):
        if isinstance(att.proj_z, torch.nn.Sequential) and len(att.proj_z) == 3:
            att.proj_z = FusedProjZ(att.proj_z)
            _STATE["proj_z_patched"].append(att)
    zin = zr if isinstance(att.proj_z, FusedProjZ) else zr.float()
    with torch.autocast("cuda", enabled=False):
        s_normed = layer.pre_norm_s(s.float())
        s = s.float() + layer.attention(s=s_normed, z=zin, mask=mask.float(), k_in=s_normed)
        s = s + layer.transition_s(s)
        s = layer.s_post_norm(s)
    return s


def _enter(z: torch.Tensor) -> torch.Tensor:
    """Return an owned copy of z in the resident dtype."""
    res_dt = RESIDENCIES[_STATE["residency"]]
    return z.to(dtype=res_dt, memory_format=torch.contiguous_format, copy=True)


def _exit(zr: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return zr if zr.dtype == like.dtype else zr.to(like.dtype)


def _alloc_snapshot(tag: str) -> None:
    try:
        st = torch.cuda.memory_stats()
        STATS["alloc"][tag] = {
            "segments": st.get("segment.all.current"),
            "num_alloc_retries": st.get("num_alloc_retries"),
            "reserved_gib": round(st.get("reserved_bytes.all.current", 0) / 2**30, 3),
        }
    except Exception:
        pass


def _served_stack(module_name: str, layers, s, z, mask, pair_mask):
    """Run all layers of one pair stack on a copy of z and return (s, z_out)."""
    STATS["stack_served"] += 1
    _count(STATS["served_by"], module_name)
    zr = _enter(z)
    ctx = _make_ctx(zr, pair_mask)
    _count(STATS["shapes"], f"{module_name}:{ctx.N}x{int(zr.shape[-1])}")
    first = STATS["first_served"] is None
    if first:
        _alloc_snapshot("before_first_stack")
    for i, layer in enumerate(layers):
        try:
            zr = _pair_sublayers(layer, zr, ctx)
        except SiteRefused as e:
            _count(STATS["errors"], f"refused_mid_stack:{e.site}:{e.reason}")
            raise RuntimeError(
                f"[{TAG}] {NAME}: {e.site} not supported at layer {i} of {module_name} ({e.reason}). Cannot fall back "
                "to the original code partway through a layer."
            ) from None
        except Exception as e:  # No fallback here: zr may already be partly updated in place.
            _count(STATS["errors"], type(e).__name__)
            raise
        if s is not None:
            s = _seq_sublayers(layer, s, zr, mask)
            STATS["layers"] += 1
        else:
            STATS["noseq_layers"] += 1
        if first and i == 0:
            _alloc_snapshot("after_first_layer")
    if first:
        _alloc_snapshot("after_first_stack")
        STATS["first_served"] = {
            "stack": module_name,
            "N": ctx.N,
            "B": ctx.B,
            "layers": len(layers),
            "residency": _STATE["residency"],
            "mask": "trivial" if ctx.mask_att is None else "real",
            "core": _core_for(ctx.N)[1],
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(f"[{TAG}] {NAME} FIRST STACK completed: {STATS['first_served']}", file=sys.stderr, flush=True)
    return s, _exit(zr, z)


def _fallback(reason: str) -> None:
    _count(STATS["fallback"], reason)
    if STATS["fallback"][reason] == 1:
        print(
            f"[{TAG}] {NAME} fallback:{reason}: falling back to the original forward for this pair stack",
            file=sys.stderr,
            flush=True,
        )


def pfm_forward(self, s, z, mask, pair_mask, use_kernels: bool = False):
    """Run a fused version of PairformerModule.forward, or fall back to the original."""
    STATS["stack_calls"] += 1
    word = _stack_word(self.layers[0], z, use_kernels, self.training) if len(self.layers) else "empty"
    if word is not None:
        _fallback(word)
        return _STATE["orig"]["pfm_fwd"](self, s, z, mask, pair_mask, use_kernels)
    return _served_stack("PairformerModule", self.layers, s, z, mask, pair_mask)


def pfnm_forward(self, z, pair_mask, use_kernels: bool = False):
    """Run a fused version of PairformerNoSeqModule.forward, or fall back to the original."""
    STATS["stack_calls"] += 1
    word = _stack_word(self.layers[0], z, use_kernels, self.training) if len(self.layers) else "empty"
    if word is not None:
        _fallback(word)
        return _STATE["orig"]["pfnm_fwd"](self, z, pair_mask, use_kernels)
    _, z_out = _served_stack("PairformerNoSeqModule", self.layers, None, z, None, pair_mask)
    return z_out


def msal_forward(
    self,
    z,
    m,
    token_mask,
    msa_mask,
    chunk_heads_pwa: bool = False,
    chunk_size_transition_z: int = None,
    chunk_size_transition_msa: int = None,
    chunk_size_outer_product: int = None,
    chunk_size_tri_attn: int = None,
    use_kernels: bool = False,
):
    """Run MSALayer.forward with the pair layer on the resident z when supported.

    Repeats upstream's four steps in MSALayer.forward (trunkv2.py:714-758) verbatim.
    """
    from boltz.model.layers.dropout import get_dropout_mask
    # Communication to MSA stack
    msa_dropout = get_dropout_mask(self.msa_dropout, m, self.training)
    m = m + msa_dropout * self.pair_weighted_averaging(m, z, token_mask, chunk_heads_pwa)
    m = m + self.msa_transition(m, chunk_size_transition_msa)
    z = z + self.outer_product_mean(m, msa_mask, chunk_size_outer_product)
    # Compute pairwise stack
    STATS["stack_calls"] += 1
    layer = self.pairformer_layer
    word = _stack_word(layer, z, use_kernels, self.training)
    if word is not None:
        _fallback(word)
        z = layer(z, token_mask, chunk_size_tri_attn, use_kernels=use_kernels)
    else:
        _, z = _served_stack("MSALayer", (layer,), None, z, None, token_mask)
    return z, m


def apply(word: str) -> List[str]:
    if _STATE["applied"]:
        return [NAME]
    r, picks = parse_word(word)
    if r == "fp32" and not FP32_ROWS_ADMITTED:
        raise RuntimeError(f"{NAME}: fp32 residency is not supported")
    from boltz.model.layers import pairformer as PFM
    from boltz.model.modules import trunkv2 as TR

    _STATE["orig"] = {
        "pfm_fwd": PFM.PairformerModule.forward,
        "pfnm_fwd": PFM.PairformerNoSeqModule.forward,
        "msal_fwd": TR.MSALayer.forward,
    }
    PFM.PairformerModule.forward = pfm_forward
    PFM.PairformerNoSeqModule.forward = pfnm_forward
    TR.MSALayer.forward = msal_forward
    _STATE["residency"] = r
    _STATE["picks"] = picks
    _STATE["word"] = str(word)
    _STATE["applied"] = True
    _STATE["t_apply"] = time.time()
    print(
        f"[{TAG}] {NAME} APPLIED residency={r} providers={providers_word()} "
        "hooks=PairformerModule.forward,PairformerNoSeqModule.forward,MSALayer.forward "
        "proj_z=instance(FusedProjZ, on first served layer)",
        file=sys.stderr,
        flush=True,
    )
    return [NAME]


def pf_cores_word() -> str:
    try:
        from boltz2_opt.pairblock import pf_cores_word as _w

        return _w()
    except Exception:  # noqa: BLE001
        return "-"


def providers_word() -> str:
    p = _STATE.get("picks") or DEFAULT_PICKS
    out = ",".join(f"{k}:{p[k]}" for k in ("trimul", "triatt", "transition", "pairbias"))
    tr = STATS.get("transition_rows") or {}
    if tr:
        out += "[" + ";".join(f"{k}={n}" for k, n in sorted(tr.items())) + "]"
    return out


def remove() -> None:
    _MASK_PRED.clear()
    _MASK_GIVEN["value"] = None
    if not _STATE["applied"]:
        return
    from boltz.model.layers import pairformer as PFM
    from boltz.model.modules import trunkv2 as TR

    O = _STATE["orig"]
    PFM.PairformerModule.forward = O["pfm_fwd"]
    PFM.PairformerNoSeqModule.forward = O["pfnm_fwd"]
    TR.MSALayer.forward = O["msal_fwd"]
    for att in _STATE["proj_z_patched"]:
        if isinstance(att.proj_z, FusedProjZ):
            att.proj_z = att.proj_z.orig
    _STATE["proj_z_patched"].clear()
    _STATE["applied"] = False


def composed_ok() -> Optional[str]:
    from boltz.model.layers import pairformer as PFM
    from boltz.model.modules import trunkv2 as TR

    cur = {
        "pfm_fwd": PFM.PairformerModule.forward,
        "pfnm_fwd": PFM.PairformerNoSeqModule.forward,
        "msal_fwd": TR.MSALayer.forward,
    }
    mine = {"pfm_fwd": pfm_forward, "pfnm_fwd": pfnm_forward, "msal_fwd": msal_forward}
    lev = sys.modules.get("boltz_trunk_levers")
    lev_orig = (getattr(lev, "_STATE", {}) or {}).get("orig", {}) if lev is not None else {}

    def reaches(f, target, hops: int = 16) -> bool:
        while f is not None and hops:
            if f is target:
                return True
            f = getattr(f, "__wrapped__", None)
            hops -= 1
        return False

    bad = []
    for k in mine:
        if reaches(cur[k], mine[k]) or reaches(lev_orig.get(k), mine[k]):
            continue
        bad.append(f"{k}={getattr(cur[k], '__module__', '?')}.{getattr(cur[k], '__qualname__', '?')}")
    return None if not bad else ";".join(bad)


DECLARED = ("kernels_off", "below_min_tokens", "training")


def declared(reason: str) -> bool:
    r = str(reason)
    return r in DECLARED or r.startswith("c:") or r.startswith(NO_CELL + ":")


def gate() -> Dict[str, Any]:
    if not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    disp = composed_ok()
    if disp:
        return {"ok": False, "idle": False, "reason": "displaced:" + disp}
    if STATS["errors"]:
        return {"ok": False, "idle": False, "reason": "errors:" + ",".join(sorted(STATS["errors"]))}
    undeclared = [k for k in STATS["fallback"] if not declared(k)]
    if undeclared:
        return {"ok": False, "idle": False, "reason": "fallback:" + ",".join(sorted(undeclared))}
    if STATS["stack_calls"] > 0 and STATS["stack_served"] == 0:
        return {
            "ok": True,
            "idle": True,
            "reason": "idle: every pair stack in this run used the original code for an expected reason",
        }
    return {"ok": True, "idle": False, "reason": None}


def line() -> str:
    g = gate()
    state = "on" if (g["ok"] and not g["idle"] and STATS["stack_served"] > 0) else ("skipped" if g["ok"] else "refused")
    fb = ",".join(f"{k}:{v}" for k, v in sorted(STATS["fallback"].items())) or "none"
    sites = ",".join(f"{k}:{v}" for k, v in sorted(STATS["sites"].items()) if v) or "none"
    shapes = ",".join(f"{k}:{v}" for k, v in sorted(STATS["shapes"].items())) or "none"
    return (
        f"[{TAG}] LEVER name={NAME} state={state} residency={_STATE['residency']} "
        f"providers={providers_word()} pf_cores={pf_cores_word()} served={STATS['stack_served']} "
        f"calls={STATS['stack_calls']} layers={STATS['layers']} noseq_layers={STATS['noseq_layers']} fallback_by={fb} "
        f"sites={sites} mask=trivial:{STATS['mask_trivial']},real:{STATS['mask_real']} "
        f"host_syncs={STATS['host_syncs']} "
        f"mask_pred=synced:{STATS['mask_pred_synced']},cached:{STATS['mask_pred_cached']},given:"
        f"{STATS['mask_pred_given']} shapes={shapes} core_cells={_core_cells_word()} "
        f"handed={_tokjoin(STATS['handed'])} core_routes={_tokjoin(_core_routes())} "
        f"errors={','.join(sorted(STATS['errors'])) or 'none'} "
        f"gate={'ok' if g['ok'] else 'REFUSED:' + str(g['reason'])}"
    )


def _tokjoin(d) -> str:
    return (";".join(f"{k}={v}" for k, v in sorted((d or {}).items())) or "-").replace(" ", "_")


def _core_routes() -> Dict[str, str]:
    try:
        from boltz2_opt.pairblock import core_routes

        return dict(core_routes())
    except Exception:  # noqa: BLE001
        return {}


def _core_cells_word() -> str:
    cc = STATS.get("core_cells") or {}
    return ";".join(f"{k}={str(v).replace(' ', '_')}" for k, v in sorted(cc.items())) or "-"


def report() -> Dict[str, Any]:
    return {
        "applied": [NAME] if _STATE["applied"] else [],
        "disabled": {},
        "line": line() if _STATE["applied"] else None,
        "gate": gate(),
        "residency": _STATE["residency"],
        "stats": {k: (dict(v) if isinstance(v, dict) else v) for k, v in STATS.items()},
        "patched": [
            "boltz.model.layers.pairformer.PairformerModule.forward",
            "boltz.model.layers.pairformer.PairformerNoSeqModule.forward",
            "boltz.model.modules.trunkv2.MSALayer.forward",
            f"AttentionPairBias.proj_z x{len(_STATE['proj_z_patched'])} (instance)",
        ]
        if _STATE["applied"]
        else [],
        "providers": providers_word(),
        "pf_cores": pf_cores_word(),
        "picks": dict(_STATE.get("picks") or {}),
        "word": _STATE.get("word"),
        "fp32_rows_admitted": FP32_ROWS_ADMITTED,
        "handed": dict(STATS.get("handed") or {}),
        "core_routes": _core_routes(),
        "counting": (
            "body executions (a body captured and replayed as a CUDA graph is counted once here; replays are counted "
            "by the graph optimization)"
        ),
        "torch": torch.__version__,
    }
