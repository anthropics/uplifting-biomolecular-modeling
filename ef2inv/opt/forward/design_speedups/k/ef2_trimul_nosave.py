"""Forward-only triangle multiplication for the first pass of checkpointed pair blocks.

That pass needs no autograd graph, since the block is recomputed during backward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import types

import torch
from torch import Tensor

import transformers.models.esmfold2.modeling_esmfold2_common as C

NAME = "ef2_trimul_nosave"
__all__ = ["enable", "disable", "describe", "stats", "extra_bytes", "tier_row", "Handle", "NAME", "ROWS", "TIER_WORD"]

TIER_WORD = "fast"
ROWS = ("tx_sm90a", "esm_v61", "esm_v5_fwd", "v4")  # Kernels to try, in order of preference.
ENGAGE_CC = ((9, 0),)
MIN_TOKENS = 101  # Shorter inputs fall back to the previously installed forward.
CORE_FLOOR = (0, 5, 26)
CANARY_TOKENS = 112
CANARY_TOL = 0.03  # Maximum relative error of the self-test against the module's forward.

try:
    import opt_core as _core
    from opt_core.kernels import trimul as PT

    _CORE_VERSION = tuple(int(x) for x in str(_core.__version__).split(".")[:3])
    _CORE_WHY = "" if _CORE_VERSION >= CORE_FLOOR else "core_too_old:%s" % _core.__version__
except Exception as e:  # noqa: BLE001
    PT = None
    _CORE_VERSION = None
    _CORE_WHY = "core_absent:%s" % type(e).__name__

try:
    import ef2_trimul as _TM
except Exception:  # noqa: BLE001
    _TM = None


@dataclass
class Handle:
    word: str = "fast"
    rows: tuple = ()
    row: Optional[str] = None
    reason: str = ""
    refused: dict = field(default_factory=dict)
    canary: str = ""
    cc: tuple = ()
    stats: dict = field(
        default_factory=lambda: {"served": 0, "inner": 0, "first_pass": 0, "recompute": 0, "refused_calls": 0}
    )
    caches: dict = field(default_factory=dict)
    wcache: dict = field(default_factory=dict)
    n_tmu: int = 0
    ckpt: bool = False
    tier_fast: Optional[str] = None
    n_tokens: Optional[int] = None

    @property
    def on(self) -> bool:
        return self.row is not None and not self.reason


def _w10(engine, h: Handle) -> dict:
    """Return the ten weight tensors the kernel expects, cached by parameter version."""
    key = id(engine)
    ver = tuple(int(p._version) for p in engine.parameters())
    ent = h.wcache.get(key)
    if ent is not None and ent["ver"] == ver:
        return ent["w10"]
    Wb = engine.proj_bundle.weight.detach()
    Cd = int(engine.latent_channels)
    w10 = dict(
        ln_in_w=engine.norm_start.weight.detach(),
        ln_in_b=engine.norm_start.bias.detach(),
        w_ap=Wb[0:Cd],
        w_bp=Wb[Cd : 2 * Cd],
        w_ag=Wb[2 * Cd : 3 * Cd],
        w_bg=Wb[3 * Cd : 4 * Cd],
        ln_out_w=engine.norm_mix.weight.detach(),
        ln_out_b=engine.norm_mix.bias.detach(),
        w_o=engine.proj_emit.weight.detach(),
        w_og=engine.proj_gate.weight.detach(),
    )
    h.wcache[key] = {"ver": ver, "w10": w10, "engine_ref": engine}
    # Drop the kernel's packed weight copies too, since they are stale after a parameter change.
    h.caches.pop(key, None)
    return w10


def _serve(h: Handle, engine, z: Tensor, mask: Optional[Tensor], row: str) -> Tensor:
    """Return z + TriMul(z, mask) using the kernel named by `row`."""
    m = mask
    if m is not None and m.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        m = m.to(torch.float32)
    cache = h.caches.setdefault(id(engine), {})
    return PT.triangle_multiplication(
        z,
        m,
        direction=engine._kernel_flow_direction(),
        weights=_w10(engine, h),
        word=row,
        residual=True,
        cache=cache,
        eps=float(getattr(engine.norm_start, "eps", 1e-5)),
    )


# Keep the kernel call out of torch.compile tracing.
_serve_opaque = torch._dynamo.disable(_serve) if hasattr(torch, "_dynamo") else _serve


def _tmu_forward_nosave(self: "C.TriangleMultiplicativeUpdate", z: Tensor, mask: Tensor | None = None) -> Tensor:
    """Use the selected kernel for eligible calls that need no gradient, and fall back otherwise."""
    h: Handle = self._ef2_nosave_handle
    if h.tier_fast is None and z.dim() == 4:
        _resolve_tier(h, self._engine, int(z.shape[1]))
    if (
        h.row is not None
        and z.is_cuda
        and z.dtype == torch.bfloat16
        and z.dim() == 4
        and z.shape[0] == 1
        and z.shape[1] >= MIN_TOKENS
        and not (torch.is_grad_enabled() and z.requires_grad)
        and not (self.training and getattr(self._ef2_nosave_block.row_drop, "_r", 0.0) > 0)
    ):
        try:
            out = _serve_opaque(h, self._engine, z, mask, h.row)
        except PT.Refusal as e:
            h.stats["refused_calls"] += 1
            h.refused.setdefault(h.row + "@call", e.kind)
        else:
            h.stats["served"] += 1
            if _TM is not None:
                # set_kernel_backend() rebuilds row_drop, so patch it again.
                _TM._patch_row_drop(self._ef2_nosave_block.row_drop)
            out._ef2_trimul_residual_included = True
            return out
    h.stats["inner"] += 1
    return self._ef2_nosave_inner_forward(z, mask=mask)


class _NoSaveCheckpoint(torch.autograd.Function):
    """Checkpoint a block with frozen weights.

    Both passes use enable_grad so the block takes its grad-mode path. The first runs on a detached
    input and records no graph.
    """

    @staticmethod
    def forward(ctx, pair: Tensor, block, mask, h):
        ctx.block, ctx.mask, ctx.h = block, mask, h
        ctx.ac = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        ctx.save_for_backward(pair)
        with torch.enable_grad(), torch.autocast("cuda", dtype=ctx.ac[1], enabled=ctx.ac[0]):
            out = block(pair.detach(), pair_attention_mask=mask)
        h.stats["first_pass"] += 1
        if out.requires_grad:
            out = out.detach()
        return out

    @staticmethod
    def backward(ctx, d_out: Tensor):
        (pair,) = ctx.saved_tensors
        p = pair.detach().requires_grad_(True)
        with torch.enable_grad(), torch.autocast("cuda", dtype=ctx.ac[1], enabled=ctx.ac[0]):
            out = ctx.block(p, pair_attention_mask=ctx.mask)
            (d_pair,) = torch.autograd.grad((out,), (p,), (d_out,), retain_graph=False, allow_unused=False)
        ctx.h.stats["recompute"] += 1
        return d_pair, None, None, None


def _ckpt_fn(h: Handle):
    def nosave_checkpoint(block, pair: Tensor, pair_attention_mask):
        if not pair.requires_grad:
            with torch.enable_grad():
                return block(pair.detach(), pair_attention_mask=pair_attention_mask)
        return _NoSaveCheckpoint.apply(pair, block, pair_attention_mask, h)

    nosave_checkpoint._ef2_nosave = True
    return nosave_checkpoint


def _canary_inputs(dev, Cd: int):
    n = CANARY_TOKENS
    i = torch.arange(n, dtype=torch.float32, device=dev)
    c = torch.arange(Cd, dtype=torch.float32, device=dev)
    z = (
        (
            torch.sin(0.05 * i[:, None, None] + 0.11 * c[None, None, :]) * 1.5
            + torch.cos(0.23 * i[None, :, None] - 0.07 * c[None, None, :])
            + 0.5 * torch.sin(0.013 * (i[:, None, None] * i[None, :, None]) + 0.5 * c[None, None, :])
        )[None]
        .to(torch.bfloat16)
        .contiguous()
    )
    mask = (((i[:, None] * 7 + i[None, :] * 3) % 11) != 0).to(torch.float32)[None].contiguous()
    return z, mask


def _main_trunk(model):
    for name, m in model.named_modules():
        if isinstance(m, C.FoldingTrunk) and "confidence" not in name:
            return m
    return None


def tier_row(cc, c: int, n_tokens: int, direction: str = "outgoing") -> str:
    if PT is None:
        return "unresolved:%s" % (_CORE_WHY or "core_absent")
    try:
        sel = PT.select(tuple(cc), "bf16", int(c), int(c), int(n_tokens), direction, word=TIER_WORD, stack=PT.stack_word(), has_cueq=None)
        return str(sel.row)
    except Exception as e:  # noqa: BLE001
        return "unresolved:%s" % type(e).__name__


def _resolve_tier(h: Handle, engine, n_tokens) -> None:
    if h.tier_fast is None and h.cc and n_tokens:
        try:
            c = int(engine.latent_channels)
        except Exception:  # noqa: BLE001
            c = 256
        h.tier_fast = tier_row(h.cc, c, int(n_tokens))


def _select_row(h: Handle, tmu, dev) -> None:
    """Pick the first kernel that runs and matches the module's forward on a test input."""
    eng = tmu._engine
    z, mask = _canary_inputs(dev, int(eng.latent_channels))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = z + eng(z, visibility=mask)
    known = tuple(getattr(PT, "ROW_NAMES", ()) or ())
    for row in h.rows or ROWS:
        if known and row not in known:
            h.refused[row] = "not_in_core:%s" % getattr(_core, "__version__", "?")
            continue
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = _serve(h, eng, z, mask, row)
        except PT.Refusal as e:
            h.refused[row] = e.kind.split("(")[0].replace(" ", "_")
            continue
        except Exception as e:  # noqa: BLE001
            h.refused[row] = ("%s:%s" % (type(e).__name__, str(e).splitlines()[0][:60] if str(e) else "")).replace(
                " ", "_"
            )
            continue
        d = float((out.float() - ref.float()).abs().max()) / max(float(ref.float().abs().max()), 1e-6)
        if not (d <= CANARY_TOL):
            h.refused[row] = "canary:%.3g" % d
            continue
        h.row, h.canary = row, "pass:%.2g" % d
        break
    torch.cuda.synchronize(dev)
    # Drop caches built by the self-test.
    h.caches.clear()
    h.wcache.clear()


def enable(
    model: torch.nn.Module, word: str = "fast", rows: Optional[tuple] = None, n_tokens: Optional[int] = None
) -> Handle:
    """Enable this optimization on the model's main FoldingTrunk and return a status handle."""
    prev = model.__dict__.get("_ef2_nosave_handle") if hasattr(model, "__dict__") else None
    if prev is not None and prev.on:
        return prev
    h = Handle(word=word, rows=tuple(rows) if rows else ROWS, n_tokens=int(n_tokens) if n_tokens else None)
    trunk = _main_trunk(model)
    dev = next((p.device for p in model.parameters() if p.is_cuda), None)
    if trunk is not None and len(getattr(trunk, "blocks", [])) and dev is not None and not _CORE_WHY:
        h.cc = tuple(torch.cuda.get_device_capability(dev))
        try:
            _resolve_tier(h, trunk.blocks[0].tri_mul_out._engine, h.n_tokens)
        except Exception:  # noqa: BLE001
            pass
    if trunk is None or not len(getattr(trunk, "blocks", [])):
        h.reason = "no_trunk"
    elif dev is None:
        h.reason = "cpu"
    elif _CORE_WHY:
        h.reason = _CORE_WHY
    elif word != "fast":
        h.reason = (
            "word:%s(only the fast class routes a forward-only row; exact keeps the compiled block intact)" % word
        )
    else:
        if h.cc not in ENGAGE_CC:
            h.reason = "cc_no_gain:sm_%d%d" % h.cc
        elif getattr(trunk, "_agk_cfg", None) is None or not hasattr(trunk, "_agk_orig_forward"):
            h.reason = "agk_absent"
        elif any(p.requires_grad for p in trunk.parameters()):
            h.reason = "params_require_grad"
    if h.reason:
        model.__dict__["_ef2_nosave_handle"] = h
        return h
    tmus = [
        (blk, tmu)
        for blk in trunk.blocks
        if isinstance(blk, C.PairUpdateBlock)
        for tmu in (blk.tri_mul_out, blk.tri_mul_in)
    ]
    _select_row(h, tmus[0][1], dev)
    if h.row is None:
        h.reason = "no_row:" + ",".join("%s:%s" % kv for kv in h.refused.items())
        model.__dict__["_ef2_nosave_handle"] = h
        return h
    for blk, tmu in tmus:
        if not hasattr(tmu, "_ef2_nosave_inner_forward"):
            tmu._ef2_nosave_inner_forward = tmu.forward
            tmu.forward = types.MethodType(_tmu_forward_nosave, tmu)
        tmu.__dict__["_ef2_nosave_handle"] = h
        tmu.__dict__["_ef2_nosave_block"] = blk
        h.n_tmu += 1
    trunk.__dict__["_agk_ckpt_fn"] = _ckpt_fn(h)
    h.ckpt = True
    model.__dict__["_ef2_nosave_handle"] = h
    return h


def disable(model: torch.nn.Module) -> None:
    for m in model.modules():
        if hasattr(m, "_ef2_nosave_inner_forward"):
            m.forward = m._ef2_nosave_inner_forward
            del m._ef2_nosave_inner_forward
            for k in ("_ef2_nosave_handle", "_ef2_nosave_block"):
                m.__dict__.pop(k, None)
        if isinstance(m, C.FoldingTrunk) and getattr(m.__dict__.get("_agk_ckpt_fn"), "_ef2_nosave", False):
            m.__dict__.pop("_agk_ckpt_fn", None)
    model.__dict__.pop("_ef2_nosave_handle", None)


def extra_bytes(model, n_tokens: int) -> float:
    """Return extra bytes for one bf16 pair tensor kept alive through the block's backward."""
    h = model.__dict__.get("_ef2_nosave_handle") if hasattr(model, "__dict__") else None
    if h is None or not h.on:
        return 0.0
    d = 256
    trunk = _main_trunk(model)
    try:
        d = int(trunk.blocks[0].tri_mul_out._engine.proj_emit.weight.shape[0])
    except Exception:  # noqa: BLE001
        pass
    return float(int(n_tokens) ** 2 * d * 2)


def stats(model) -> dict:
    h = model.__dict__.get("_ef2_nosave_handle") if hasattr(model, "__dict__") else None
    return (
        {}
        if h is None
        else dict(
            h.stats,
            row=h.row,
            reason=h.reason,
            refused=dict(h.refused),
            canary=h.canary,
            word=h.word,
            tier_fast=h.tier_fast or "unasked",
        )
    )


def describe(h: Optional[Handle]) -> str:
    if h is None:
        return f"LEVER name={NAME} state=off"
    refused = ",".join("%s:%s" % kv for kv in h.refused.items()) or "none"
    tier = f"tier_fast={h.tier_fast or 'unasked'}"
    if not h.on:
        return f"LEVER name={NAME} state=stepped_aside reason={h.reason} refused={refused} {tier}"
    s = h.stats
    return (
        f"LEVER name={NAME} state=on word={h.word} row={h.row} served={s['served']} first_pass={s['first_pass']} "
        f"recompute={s['recompute']} inner={s['inner']} refused_calls={s['refused_calls']} refused={refused} "
        f"canary={h.canary} tmu={h.n_tmu} cc=sm_{h.cc[0]}{h.cc[1]} {tier}"
    )
