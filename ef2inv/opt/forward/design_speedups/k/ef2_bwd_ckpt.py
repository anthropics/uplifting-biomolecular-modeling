"""Plan FoldingTrunk activation checkpointing based on free GPU memory.

Pass memory that will be allocated after enable() as `extra_reserved_bytes`.
"""

from __future__ import annotations

import sys

import torch

import ef2_autograd_kernels as agk

NAME = "ef2_bwd_ckpt"
KIB = 1024.0
GIB = float(2**30)

# Activation bytes per pair position (L * L) for one non-checkpointed block, by kernel set.
KEPT_BYTES_PER_POS = {
    "stock": 11.2 * KIB,
    "agk3": 7.1 * KIB,
    "fused3": 5.0 * KIB,
    "ref3": 19.0 * KIB,
    "refstock": 13.5 * KIB,
}
CKPT_INPUT_BYTES_PER_POS = 512.0
TRANSIENT_KEPT_EQUIV = 1.0
TRANSIENT_CONST_BYTES = 1.0 * GIB
LM_GRAPH_POOL_BYTES = 2.4 * GIB
DEFAULT_RESERVE_FRAC = 0.10


class PlanError(RuntimeError):
    """Raised when the plan cannot be applied, such as when ef2_autograd_kernels is not enabled."""


def kernels_of(model: torch.nn.Module) -> str:
    """Return the memory table's key for the kernels that run the pair blocks."""
    blocks = [m for m in model.modules() if getattr(m, "_agk_cfg", None) is not None]
    if not blocks:
        raise PlanError(f'{NAME}: ef2_autograd_kernels is not enabled on this model. Call its enable() first')
    return kernel_set(
        blocks[0]._agk_cfg,
        getattr(model, "__dict__", {}).get("_ef2_trimul_handle"),
        cueq=any(_runs_cueq(b) for b in blocks),
    )


def _runs_cueq(block) -> bool:
    if getattr(block, "_kernel_backend", None) == "cuequivariance":
        return True
    tm = getattr(block, "tri_mul_out", None)
    return tm is not None and (
        getattr(tm, "_kernel_backend", None) == "cuequivariance"
        or bool(getattr(getattr(tm, "_engine", None), "_use_kernels", False))
    )


def kernel_set(cfg, trimul_handle=None, cueq: bool = False) -> str:
    """Map an ef2_autograd_kernels config and triangle multiplication backend to a kernel set."""
    lean = getattr(cfg, "transition", None) is not None
    fused = trimul_handle is not None and getattr(trimul_handle, "variant", None) == "fused"
    if lean and fused:
        return "fused3"
    if lean and getattr(cfg, "trimul", None) is not None:
        return "agk3"
    if fused or getattr(cfg, "trimul", None) is not None or cueq:
        return "stock"
    return "ref3" if lean else "refstock"


def n_blocks_of(model: torch.nn.Module, trunks: str = "main") -> int:
    import transformers.models.esmfold2.modeling_esmfold2_common as C

    for name, m in model.named_modules():
        if isinstance(m, C.FoldingTrunk) and not (trunks == "main" and "confidence" in name):
            return len(m.blocks)
    if isinstance(model, C.FoldingTrunk):
        return len(model.blocks)
    raise PlanError(f"{NAME}: no FoldingTrunk in the model")


def estimate_peak_bytes(
    n_tokens: int,
    kept_per_pass: int,
    num_passes: int,
    kernels: str,
    n_blocks: int = 24,
    base_bytes: float = 0.0,
    copies: int = 1,
) -> float:
    """Estimate peak allocated bytes with `kept_per_pass` non-checkpointed blocks per pass.

    Set `copies` > 1 when several resident models each keep activations in their own CUDA graph pool.
    """
    L2 = float(n_tokens) * float(n_tokens)
    kept = KEPT_BYTES_PER_POS[kernels] * L2
    per_pass = kept_per_pass * kept + (n_blocks - kept_per_pass) * CKPT_INPUT_BYTES_PER_POS * L2
    transient = TRANSIENT_KEPT_EQUIV * kept + TRANSIENT_CONST_BYTES
    return base_bytes + copies * num_passes * per_pass + transient


FLOOR_REASON = "memory_floor"


# Extra peak bytes per pair position beyond estimate_peak_bytes, as (gap with no block kept, decrease per kept block).
PEAK_GAP_BYTES_PER_POS = {"fused3": (7.6 * KIB, 1.6 * KIB), "stock": (10.7 * KIB, 1.7 * KIB)}
PEAK_CEILING_FRAC = 0.063  # Fraction of memory kept free at peak.


def peak_gap_bytes(n_tokens: int, kept_per_pass: int, kernels: str) -> float | None:
    pair = PEAK_GAP_BYTES_PER_POS.get(kernels)
    if pair is None:
        return None
    return max(0.0, pair[0] - pair[1] * float(kept_per_pass)) * float(n_tokens) * float(n_tokens)


DESIGN_GAP_BYTES_PER_POS = {"fused3": (8.6 * KIB, 1.0 * KIB), "stock": (13.7 * KIB, 1.3 * KIB)}
DESIGN_GAP_CONST_BYTES = -2.65 * GIB
BINDER_BYTES_PER_RESIDUE = 20.75 * 2**20  # Excludes memory for the rotary gradient fix, which the caller counts.
DESIGN_LEAVES_BYTES = 2.0 * GIB  # Memory kept free at the design run's peak.


def design_gap_bytes(n_tokens: int, kept_per_pass: int, kernels: str, binder_bytes: float | None) -> float | None:
    """Return a design run's peak bytes above estimate_peak_bytes, or None if unknown."""
    pair = DESIGN_GAP_BYTES_PER_POS.get(kernels)
    if pair is None or binder_bytes is None:
        return None
    return (pair[0] - pair[1] * kept_per_pass) * n_tokens**2 + binder_bytes + DESIGN_GAP_CONST_BYTES


def plan(
    n_tokens: int,
    num_passes: int = 2,
    kernels: str = "agk3",
    budget_bytes: float | None = None,
    n_blocks: int = 24,
    base_bytes: float = 0.0,
    copies: int = 1,
    reserve_frac: float = DEFAULT_RESERVE_FRAC,
    total_bytes: float | None = None,
    floor: bool = False,
    binder_bytes: float | None = None,
) -> dict:
    """Choose the policy that checkpoints the fewest blocks within the memory limits.

    Checkpoint every block if `floor` is set or nothing fits.
    """
    if kernels not in KEPT_BYTES_PER_POS:
        raise PlanError(f"{NAME}: unknown kernel set {kernels!r} (known: {sorted(KEPT_BYTES_PER_POS)})")
    if total_bytes is None:
        total_bytes = (
            float(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
            if torch.cuda.is_available()
            else 80 * GIB
        )
    ceiling = None
    if budget_bytes is None:
        budget_bytes = total_bytes * (1.0 - reserve_frac)
        ceiling = total_bytes * (1.0 - PEAK_CEILING_FRAC)
    best = 0
    if not floor:
        for k in range(n_blocks, -1, -1):
            est = estimate_peak_bytes(n_tokens, k, num_passes, kernels, n_blocks, base_bytes, copies)
            gap = peak_gap_bytes(n_tokens, k, kernels) if ceiling is not None else None
            design_gap = design_gap_bytes(n_tokens, k, kernels, binder_bytes) if ceiling is not None else None
            if (
                est <= budget_bytes
                and (gap is None or est + gap <= ceiling)
                and (design_gap is None or est + design_gap <= total_bytes - DESIGN_LEAVES_BYTES)
            ):
                best = k
                break
    policy = "none" if best >= n_blocks else ("block" if best <= 0 else f"ckpt:{n_blocks - best}")
    rec = {
        "policy": policy,
        "kept_per_pass": best,
        "n_blocks": n_blocks,
        "num_passes": num_passes,
        "kernels": kernels,
        "copies": copies,
        "est_peak_bytes": estimate_peak_bytes(n_tokens, best, num_passes, kernels, n_blocks, base_bytes, copies),
        "budget_bytes": budget_bytes,
        "base_bytes": base_bytes,
        "total_bytes": total_bytes,
        "n_tokens": n_tokens,
        "rule": "floor" if floor else "budget",
        "floor": bool(floor),
    }
    if floor:
        rec["reason"] = FLOOR_REASON
    return rec


def device_bytes_in_use() -> float:
    """Return bytes in use on the device, excluding this process's reusable allocator cache.

    Only the default pool's cache counts as reusable, since eager allocations can't use CUDA graph
    private pools.
    """
    free, total = torch.cuda.mem_get_info()
    reusable = 0
    for seg in torch.cuda.memory_snapshot():
        if (
            tuple(seg.get("segment_pool_id", (0, 0))) == (0, 0)
            and seg.get("device", torch.cuda.current_device()) == torch.cuda.current_device()
        ):
            reusable += int(seg["total_size"]) - int(seg.get("allocated_size", seg["total_size"]))
    return float(total - free - reusable)


def enable(
    model: torch.nn.Module,
    n_tokens: int,
    num_passes: int = 2,
    kernels: str | None = None,
    extra_reserved_bytes: float = 0.0,
    copies: int = 1,
    reserve_frac: float = DEFAULT_RESERVE_FRAC,
    budget_bytes: float | None = None,
    policy: str | None = None,
    floor: bool = False,
    verbose: bool = True,
    binder_bytes: float | None = None,
) -> dict:
    """Plan from current device memory and install the checkpoint policy on the model."""
    kern = kernels or kernels_of(model)
    nb = n_blocks_of(model)
    if torch.cuda.is_available():
        base = device_bytes_in_use() + float(extra_reserved_bytes)
        free, total = torch.cuda.mem_get_info()
        others = total - free - torch.cuda.memory_reserved()  # Counted in `base`, but not against this process's cap.
        total = min(total, total * torch.cuda.get_per_process_memory_fraction() + others)
    else:
        total = 80 * GIB
        base = float(extra_reserved_bytes)
    rec = plan(
        n_tokens,
        num_passes,
        kern,
        budget_bytes=budget_bytes,
        n_blocks=nb,
        base_bytes=base,
        copies=copies,
        reserve_frac=reserve_frac,
        total_bytes=float(total),
        floor=floor,
        binder_bytes=binder_bytes,
    )
    if policy is not None:
        agk._ckpt_this_block(policy, 0, nb)  # Validate the forced policy's syntax, raising ValueError if it is invalid.
        rec["policy"] = policy
        rec["forced"] = True
    cfgs = {}
    for m in model.modules():
        cfg = getattr(m, "_agk_cfg", None)
        if cfg is not None:
            cfgs[id(cfg)] = cfg
    if not hasattr(model, "_bwd_ckpt_prev"):
        model._bwd_ckpt_prev = [(cfg, cfg.checkpoint) for cfg in cfgs.values()]
    for cfg in cfgs.values():
        cfg.checkpoint = rec["policy"]
    rec.update(
        {
            "name": NAME,
            "applied": bool(cfgs),
            "configs": len(cfgs),
            "est_peak_gib": round(rec["est_peak_bytes"] / GIB, 2),
            "budget_gib": round(rec["budget_bytes"] / GIB, 2),
            "base_gib": round(base / GIB, 2),
        }
    )
    model._bwd_ckpt = rec
    if verbose:
        print(describe(model), file=sys.stderr, flush=True)
    return rec


def disable(model: torch.nn.Module) -> None:
    for cfg, prev in getattr(model, "_bwd_ckpt_prev", []):
        cfg.checkpoint = prev
    for attr in ("_bwd_ckpt_prev", "_bwd_ckpt"):
        if hasattr(model, attr):
            delattr(model, attr)


def describe(model: torch.nn.Module) -> str:
    rec = getattr(model, "_bwd_ckpt", None)
    if not rec:
        return f"LEVER name={NAME} state=off"
    reason = f" reason={rec['reason']}" if rec.get("reason") else ""
    return (
        f"LEVER name={NAME} state=on policy={rec['policy']}{' (forced)' if rec.get('forced') else ''}{reason} "
        f"kept_per_pass={rec['kept_per_pass']}/{rec['n_blocks']} passes={rec['num_passes']} copies={rec['copies']} "
        f"kernels={rec['kernels']} tokens={rec['n_tokens']} est_peak_gib={rec['est_peak_gib']} "
        f"budget_gib={rec['budget_gib']} base_gib={rec['base_gib']}"
    )
