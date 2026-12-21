"""Banded sliding-window atom attention for ESMFold2 on multiple GPUs.

Replaces the dense fallback that `SWA3DRoPEAttention.forward` (`modeling_esmfold2_common.py`
@ef32577f: class :547, forward :561-635) uses without flash-attn. That fallback (lines 613-631)
numbers the valid atoms (620), builds [B, N, N] masks (621, 622, 623) and runs attention (624-630).
To save memory, each query block here attends only to the keys its window can reach, with the mask
of lines 621-623.

Band ranges are computed on the host, so do not capture this forward in a CUDA graph.
"""

from __future__ import annotations

import os
import sys
import types
from typing import Dict, List, Mapping, Optional, Tuple

from . import attn as _attn
from opt_core.diffusion_loop.source_guard import source_guard
from opt_core.mem.patchset import PatchSet
from opt_core.mem.rowpair import RowpairRefused

LEVER = "atom_swa"
CLASS_NAME = "SWA3DRoPEAttention"
ENV_QBLOCK = "EF2_ROWPAIR_ATOM_QBLOCK"
ENV_KALIGN = "EF2_ROWPAIR_ATOM_KALIGN"
Q_BLOCK = 2048  # Query rows per block.
KEY_ALIGN = 512  # Aligns key bands to the SDPA kernel's key tiles.
U1_MARK = "_ef2opt_swa"
U1_FORWARD = "_swa_forward_cached"
REPLICATED = ("atoms",)
# Source hash of the upstream forward at ef32577f (:561-635).
FORWARD_SOURCE_SHA256 = ("66dd9ef1e6cf899e34f6e1abe1a56d91467e0ad37320823868ad0460376dd727",)
EXACT = "attended_set=dense (attends to the same keys as dense attention, but results may not be bitwise identical)"
GATES = (
    (
        "atom_count",
        "resolve (none exists)",
        "no atom-count threshold: the path never depends on N",
        "banded at every N",
        "-",
    ),
    (
        "flash_attn_present",
        "install (once, from the model module's FLASH_ATTN_AVAILABLE)",
        "True if flash-attn is installed, False otherwise",
        "banded attention is installed if False and skipped if True (atom_swa=stock_flash)",
        "the original flash-attn code path (no dense mask, O(N) memory)",
    ),
    (
        "valid_from_indices",
        "forward (on every call; copied from common.py:614-619)",
        "mask built from indices if given, otherwise all atoms are valid",
        "same as the original implementation",
        "-",
    ),
    (
        "instance_forward",
        f"install (every {CLASS_NAME} instance's __dict__)",
        f"none | marked {U1_MARK} (the mask-caching forward from fast mode) | unrecognized",
        (
            f"instances with no forward override or marked {U1_MARK} use the banded forward (other "
            "overrides are not supported)"
        ),
        "an instance-level forward would override the class patch and use cached dense [B,N,N] masks",
    ),
)

PATCHES = PatchSet(LEVER)
INSTANCE_PATCHES = PatchSet(LEVER + ":instances")
STATE: dict = {"installed": False, "path": "dense_stock"}
_MODEL_MODULE = {"cmn": None}


def dense_transient_bytes(n_atoms: int, b: int = 1) -> int:
    """Return the bytes used by the dense mask's temporaries (two int64, one bool)."""
    return 17 * int(b) * int(n_atoms) * int(n_atoms)


def banded_transient_bytes(q_block: int, band: int, b: int = 1) -> int:
    return 17 * int(b) * int(q_block) * int(band)


def band_width_bound(q_block: int, half_window: int, key_align: int, pad: int = 0) -> int:
    """Return an upper bound on the key band width of one query block."""
    q_block, hw, ka, pad = int(q_block), int(half_window), int(key_align), int(pad)
    return q_block + 2 * hw + pad + 2 * (ka - 1)


def band_bounds(rank, i0: int, i1: int, hw: int, N: int, key_align: int) -> Tuple[int, int]:
    """Return the tile-aligned key range [klo, khi) reachable by queries [i0, i1)."""
    import torch

    B = rank.shape[0]
    lo = rank[:, i0].min() - hw
    hi = rank[:, i1 - 1].max() + hw
    klo, khi = N, 0
    for b in range(B):
        rb = rank[b].contiguous()
        klo = min(klo, int(torch.searchsorted(rb, lo.reshape(1), right=False).item()))
        khi = max(khi, int(torch.searchsorted(rb, hi.reshape(1), right=True).item()))
    klo = min(klo, i0)
    khi = max(khi, i1)
    klo = (klo // key_align) * key_align
    khi = min(N, -(-khi // key_align) * key_align)
    return klo, khi


def band_plan(rank, hw: int, q_block: int, key_align: int) -> List[Tuple[int, int, int, int]]:
    """Return (i0, i1, klo, khi) for each query block, planned on the host."""
    rank_h = rank.detach().to("cpu")
    N = int(rank_h.shape[1])
    plan = []
    for i0 in range(0, N, int(q_block)):
        i1 = min(i0 + int(q_block), N)
        klo, khi = band_bounds(rank_h, i0, i1, int(hw), N, int(key_align))
        plan.append((i0, i1, klo, khi))
    return plan


def allowed_block(rank, valid, i0: int, i1: int, klo: int, khi: int, hw: int):
    """Build the window mask for one block, as in common.py:621-623.

    Returns bool [B, i1 - i0, khi - klo].
    """
    import torch

    rq = rank[:, i0:i1]
    rk = rank[:, klo:khi]
    within = (rq.unsqueeze(2) - rk.unsqueeze(1)).abs() <= hw
    allowed = within & valid[:, klo:khi].unsqueeze(1) & valid[:, i0:i1].unsqueeze(2)
    qi = torch.arange(i0, i1, device=valid.device)
    kj = torch.arange(klo, khi, device=valid.device)
    allowed |= qi.unsqueeze(1) == kj.unsqueeze(0)
    return allowed


def banded_window_attention(
    q, k, v, valid, hw: int, scale: float, *, q_block: Optional[int] = None, key_align: Optional[int] = None
):
    """Compute windowed attention over key bands, as in common.py:624-630.

    q, k, v are [B, N, H, hd] and valid is [B, N]. The output is not multiplied by `valid`.
    """
    import torch
    import torch.nn.functional as F

    q_block = int(q_block or STATE.get("q_block") or Q_BLOCK)
    key_align = int(key_align or STATE.get("key_align") or KEY_ALIGN)
    rank = torch.cumsum(valid, dim=1) - 1  # Follows common.py:620.
    out = torch.empty_like(q)
    for i0, i1, klo, khi in band_plan(rank, hw, q_block, key_align):
        allowed = allowed_block(rank, valid, i0, i1, klo, khi, hw)
        o = F.scaled_dot_product_attention(
            q[:, i0:i1].transpose(1, 2),
            k[:, klo:khi].transpose(1, 2),
            v[:, klo:khi].transpose(1, 2),
            attn_mask=allowed.unsqueeze(1),
            scale=scale,
        ).transpose(1, 2)
        out[:, i0:i1] = o
        del allowed, o
    return out


def assert_band_covers(valid, hw: int, q_block: int = Q_BLOCK, key_align: int = KEY_ALIGN) -> int:
    """Check the banded masks against the dense mask built as in common.py:620-623.

    Returns the largest band width.
    """
    import torch

    B, N = valid.shape
    rank = torch.cumsum(valid, dim=1) - 1
    within = (rank.unsqueeze(2) - rank.unsqueeze(1)).abs() <= hw
    allowed = within & valid.unsqueeze(1) & valid.unsqueeze(2)
    allowed |= torch.eye(N, dtype=torch.bool, device=valid.device)
    maxw = 0
    for i0, i1, klo, khi in band_plan(rank, hw, q_block, key_align):
        blk = allowed[:, i0:i1]
        outside = blk.clone()
        outside[:, :, klo:khi] = False
        assert not bool(outside.any()), f"allowed key outside band for query block [{i0},{i1}): band [{klo},{khi})"
        inside = allowed_block(rank, valid, i0, i1, klo, khi, hw)
        assert torch.equal(inside, blk[:, :, klo:khi]), (
            f"banded mask block != dense mask block for query block [{i0},{i1})"
        )
        maxw = max(maxw, khi - klo)
    return maxw


def _forward_banded(self, x, attention_params: tuple):
    """Run `SWA3DRoPEAttention.forward` (common.py:561-635) with a banded attention fallback.

    Lines 613-631 run on key bands. The flash-attn branches are omitted, since this forward is only
    used without flash-attn. All other lines are unchanged.
    """
    import torch

    CMN = _MODEL_MODULE["cmn"] or sys.modules[type(self).__module__]
    B, N = x.shape[:2]
    cos, sin = attention_params[0], attention_params[1]

    x_input = x
    qkv = self.Wqkv(x)
    qkv = qkv.view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 1, 3, 4)
    q, k, v = qkv.unbind(0)
    q, k = CMN.qk_norm(q), CMN.qk_norm(k)

    q = CMN.apply_rotary_emb_3d(q, cos, sin)
    k = CMN.apply_rotary_emb_3d(k, cos, sin)

    input_dtype = q.dtype
    if q.dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()

    if len(attention_params) > 2:  # Follows common.py:614-619.
        valid = torch.zeros(B * N, dtype=torch.bool, device=q.device)
        valid[attention_params[2]] = True
        valid = valid.view(B, N)
    else:
        valid = torch.ones(B, N, dtype=torch.bool, device=q.device)
    # Follows common.py:620-630, evaluated on key bands.
    out = banded_window_attention(q, k, v, valid, self.half_window, self.scale)
    out = out * valid.unsqueeze(-1).unsqueeze(-1)  # Follows common.py:631.

    out = out.to(input_dtype).reshape(B, N, -1)  # Follows common.py:633-635.
    out = out * torch.sigmoid(self.gate_proj(x_input))
    return self.out_proj(out)


def _env_int(environ: Mapping, name: str, default: int) -> int:
    raw = str(environ.get(name, "") or "").strip()
    if not raw:
        return int(default)
    try:
        val = int(raw)
    except ValueError:
        raise RowpairRefused(f"{name}={raw!r}: a positive integer is required", LEVER) from None
    if val < 1:
        raise RowpairRefused(f"{name}={raw!r}: a positive integer is required", LEVER)
    return val


def resolve(n_gpu: int) -> str:
    """Return `banded` for multiple GPUs, else `dense` (nothing installed)."""
    p = int(n_gpu)
    if p < 1:
        raise RowpairRefused(f"n_gpu={n_gpu!r}: a positive integer is required", LEVER)
    return "banded" if p > 1 else "dense"


def settings(environ: Optional[Mapping] = None, q_block: Optional[int] = None, key_align: Optional[int] = None) -> dict:
    """Return `q_block` and `key_align` from arguments, the environment, or defaults."""
    environ = os.environ if environ is None else environ
    return {
        "q_block": int(q_block) if q_block else _env_int(environ, ENV_QBLOCK, Q_BLOCK),
        "key_align": int(key_align) if key_align else _env_int(environ, ENV_KALIGN, KEY_ALIGN),
    }


def _swa_class(model):
    classes = {type(m) for m in model.modules() if type(m).__name__ == CLASS_NAME}
    if not classes:
        raise RowpairRefused(f"no {CLASS_NAME} module found in {type(model).__name__}", LEVER)
    if len(classes) > 1:
        raise RowpairRefused(
            f"found {len(classes)} classes named {CLASS_NAME} in the model "
            f"({sorted(c.__module__ for c in classes)}), expected one",
            LEVER,
        )
    cls = classes.pop()
    cmn = sys.modules.get(cls.__module__)
    if cmn is None:
        raise RowpairRefused(f"{cls.__module__} is not in sys.modules", LEVER)
    for name in ("qk_norm", "apply_rotary_emb_3d", "FLASH_ATTN_AVAILABLE"):
        if not hasattr(cmn, name):
            raise RowpairRefused(f"{cmn.__name__} is missing required attribute {name!r}", LEVER)
    probe = next(m for m in model.modules() if isinstance(m, cls))
    for name in ("Wqkv", "gate_proj", "out_proj", "half_window", "scale", "n_heads", "head_dim"):
        if not hasattr(probe, name):
            raise RowpairRefused(f"{CLASS_NAME} is missing required attribute {name!r}", LEVER)
    return cls, cmn


_forward_name = _attn._forward_name


def instance_forwards(instances) -> Tuple[list, list]:
    marked, foreign = [], []
    for m in instances:
        if "forward" in vars(m):
            (marked if getattr(m, U1_MARK, False) else foreign).append(m)
    return marked, foreign


def forward_resolution(instances) -> Dict[str, int]:
    """Count what each instance's `forward` resolves to."""
    return _attn.forward_resolution(instances, {_forward_banded: _attn.BANDED_WORD})


def install(
    model,
    n_gpu: int,
    *,
    environ: Optional[Mapping] = None,
    q_block: Optional[int] = None,
    key_align: Optional[int] = None,
) -> dict:
    """Install the banded forward when n_gpu > 1 and flash-attn is absent.

    Returns the install record, also kept in STATE.
    """
    environ = os.environ if environ is None else environ
    path = resolve(n_gpu)
    st = settings(environ, q_block, key_align)
    rec = {
        "installed": False,
        "path": "dense_stock",
        "n_gpu": int(n_gpu),
        **st,
        "half_window": [],
        "modules": 0,
        "sites": [],
        "replicated": list(REPLICATED),
        "exact": EXACT,
        "env": {k: environ.get(k) for k in (ENV_QBLOCK, ENV_KALIGN) if environ.get(k)},
    }
    if path == "dense":
        STATE.clear()
        STATE.update(rec)
        return dict(rec)
    cls, cmn = _swa_class(model)
    inst = [m for m in model.modules() if isinstance(m, cls)]
    rec["half_window"] = sorted({int(m.half_window) for m in inst})
    rec["modules"] = len(inst)
    if bool(getattr(cmn, "FLASH_ATTN_AVAILABLE")):
        rec["path"] = "stock_flash"
        STATE.clear()
        STATE.update(rec)
        return dict(rec)
    if len(PATCHES) or len(INSTANCE_PATCHES):
        raise RowpairRefused(
            f"already installed ({PATCHES.names()} + {len(INSTANCE_PATCHES)} instance forwards): uninstall() first",
            LEVER,
        )
    gate = source_guard(cls.forward, expected_sha256=FORWARD_SOURCE_SHA256, name=f"source_guard:{CLASS_NAME}.forward")
    if not gate.ok:
        raise RowpairRefused(str(gate.reason), LEVER)
    # Instance-level forwards shadow the class patch, so rebind marked ones and reject others.
    marked, foreign = instance_forwards(inst)
    if foreign:
        names = sorted({_forward_name(vars(m)["forward"]) for m in foreign})
        raise RowpairRefused(
            f"cannot install banded attention: {len(foreign)} of {len(inst)} {CLASS_NAME} instances have an "
            f"unrecognized forward override ({names})",
            LEVER,
        )
    STATE.clear()
    STATE.update(rec)
    _MODEL_MODULE["cmn"] = cmn
    PATCHES.replace(cls, "forward", _forward_banded)
    for m in marked:
        INSTANCE_PATCHES.replace(m, "forward", types.MethodType(_forward_banded, m))
    resolved = forward_resolution(inst)
    STATE.update(
        installed=True,
        path="banded",
        sites=PATCHES.names() + ([f"{CLASS_NAME}().forward x{len(marked)}"] if marked else []),
        rebound=len(marked),
        forward_resolved=resolved,
    )
    if set(resolved) != {"banded"}:
        uninstall()
        raise RowpairRefused(
            f"expected all {CLASS_NAME} instances to use the banded forward after install, got {resolved}", LEVER
        )
    return dict(STATE)


def uninstall() -> List[str]:
    names = [f"{CLASS_NAME}().forward" for _ in INSTANCE_PATCHES.restore()] + PATCHES.restore()
    STATE.clear()
    STATE.update({"installed": False, "path": "dense_stock"})
    _MODEL_MODULE["cmn"] = None
    return names


def census_fields(rec: Optional[Mapping] = None) -> dict:
    rec = STATE if rec is None else rec
    hw = rec.get("half_window") or []
    resolved = rec.get("forward_resolved") or {}
    return {
        "atom_swa": rec.get("path", "dense_stock"),
        "atom_qblock": rec.get("q_block", Q_BLOCK),
        "atom_kalign": rec.get("key_align", KEY_ALIGN),
        "atom_window": ",".join(str(2 * int(h)) for h in hw) or "-",
        "atom_modules": int(rec.get("modules", 0) or 0),
        "atom_forward": ",".join(f"{k}x{v}" for k, v in resolved.items()) or "-",
        "atom_rebound": int(rec.get("rebound", 0) or 0),
    }


__all__ = [
    "LEVER", "ENV_QBLOCK", "ENV_KALIGN", "Q_BLOCK", "KEY_ALIGN", "REPLICATED", "EXACT", "GATES",
    "FORWARD_SOURCE_SHA256", "PATCHES", "INSTANCE_PATCHES", "STATE", "U1_MARK", "U1_FORWARD", "dense_transient_bytes",
    "banded_transient_bytes", "band_width_bound", "band_bounds", "band_plan", "allowed_block",
    "banded_window_attention", "assert_band_covers", "resolve", "settings", "instance_forwards", "forward_resolution",
    "install", "uninstall", "census_fields",
]
