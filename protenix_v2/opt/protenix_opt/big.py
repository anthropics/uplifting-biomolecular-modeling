"""Optimizations for the `big` memory mode, registered with opt_core.mem.

`drop_bond_mask` replaces the dense bond_mask feature, unused at inference, with an empty tensor.
`cond_chunk` runs DiffusionConditioning.prepare_cache (protenix/model/modules/diffusion.py) on
blocks of token rows.
`apb_bias_chunk` does the same for the pair bias of AttentionPairBias.standard_multihead_attention
(protenix/model/modules/transformer.py).
`cache_release` empties the CUDA cache between phases.
`relp_lazy` avoids materializing the relative-position one-hot plane.
RelativePositionEncoding.forward builds its rows one block at a time, and the rows are computed by
upstream's generate_relp code on a row block.
`msa_zfree` runs MSABlock.forward (protenix/model/modules/pairformer.py) re-stated statement by
statement, and frees the block's input pair tensor after its last read.
`diffcache_free` frees the diffusion pair cache when the confidence head starts.

Row-blocked GEMMs may differ from upstream in the last bit.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from . import _core  # noqa: F401  # Make opt_core importable.
from . import runner_hooks as _runner_hooks

try:
    from opt_core import mem as _mem
    from opt_core.mem import allocator as _allocator
    from opt_core.mem import registry as _registry
except ImportError as _e:
    _mem = None
    _allocator = None
    _registry = None
    _IMPORT_ERROR = repr(_e)
else:
    _IMPORT_ERROR = None
_chunk = None  # Set to opt_core.mem.chunk at activation.


def _bind_chunk() -> Optional[str]:
    """Bind opt_core.mem.chunk, or return an error message if it is missing."""
    global _chunk
    if _chunk is not None:
        return None
    try:
        from opt_core.mem import chunk as c
    except ImportError as e:
        return f"failed to import opt_core.mem.chunk ({e!r})"
    _chunk = c
    return None


PREFIX = "PROTENIX_V2"
TAG = "protenix-opt"
# Optimizations in order. Keep in sync with modes.MEM_LEVERS.
LINE = ("drop_bond_mask", "cond_chunk", "apb_bias_chunk", "cache_release", "relp_lazy", "msa_zfree", "diffcache_free")
SETTINGS: Dict[str, Dict[str, Any]] = {
    "cond_chunk": {"rows": 256, "above_tok": 1023},  # 256 token rows per block, above 1023 tokens.
    "apb_bias_chunk": {"rows": 256, "above_tok": 1023},
    "relp_lazy": {"rows": 128},
    "cache_release": {"policy": "per_stage"},
}
MARK = "MEM:"  # Prefix of the markers parsed by stack._classify.
PRE_ITEM_UNIT = "pre-item"  # Report label for forward passes before the first input.
FEATURIZER = "protenix.data.core.featurizer"
DIFFUSION = "protenix.model.modules.diffusion"
TRANSFORMER = "protenix.model.modules.transformer"
MODEL = "protenix.model.protenix"
EMBEDDERS = "protenix.model.modules.embedders"
PAIRFORMER = "protenix.model.modules.pairformer"
CONFIDENCE = "protenix.model.modules.confidence"
RELP_KEYS = ("asym_id", "residue_index", "entity_id", "token_index", "sym_id")
GIB = float(1 << 30)

_STATE: Dict[str, Any] = {
    "record": None, "ctx": None, "unit": None, "n_unit": 0, "peaks": [], "seams": {}, "counters": {},
    "apb_policy": None, "finders": {}, "patched": {}, "install_error": None, "decisions": {},
    "verdict": None, "diffcache": None,
}  # Weak reference to the live diffusion pair cache.


def available() -> Optional[str]:
    """Return None if opt_core.mem is available, else the error message."""
    return None if _mem is not None else f"big: failed to import opt_core.mem ({_IMPORT_ERROR})"


def _patch_when_imported(lever: str, target: str, apply: Callable[[Any], None]) -> str:
    """Patch module `target` now, or when it is first imported."""
    mod = sys.modules.get(target)
    if mod is not None:
        apply(mod)
        _STATE["patched"][lever] = True
        return "applied"

    def _apply(module, _lever=lever):
        apply(module)
        _STATE["patched"][_lever] = True

    f = _runner_hooks.PostImportFinder(target, _apply)
    _STATE["finders"][lever] = f
    sys.meta_path.insert(0, f)
    return "armed"


def _record():
    return _STATE["record"]


def _mark_once(lever: str, detail: Optional[str] = None) -> None:
    rec = _record()
    if rec is None:
        return
    unit = _STATE["unit"] or _mem.PROCESS_UNIT
    key = (unit, lever)
    _STATE["counters"][key] = _STATE["counters"].get(key, 0) + 1
    if _STATE["counters"][key] == 1:
        rec.mark(lever, detail=detail)


def _skip_once(lever: str, reason: str) -> None:
    rec = _record()
    if rec is None:
        return
    unit = _STATE["unit"] or _mem.PROCESS_UNIT
    if unit in rec.units and lever in rec.units[unit].ran:
        return
    key = (unit, lever, "skip")
    _STATE["counters"][key] = _STATE["counters"].get(key, 0) + 1
    if _STATE["counters"][key] == 1:
        rec.skip(lever, reason)


def unit_calls(unit: str, lever: str) -> int:
    rec = _record()
    if rec is None or unit not in rec.units:
        return 0
    return sum(1 for e in rec.units[unit].events if e.get("lever") == lever and e.get("kind") == "call")


def _applies_import(lever: str, target: str):
    def applies(ctx):
        if available():
            return _registry.refuse(lever, "core", available())
        top = target.split(".")[0]
        if target in sys.modules or top in sys.modules:
            return None
        try:
            ok = importlib.util.find_spec(top) is not None
        except (ValueError, ImportError):
            ok = False
        if not ok:
            return _registry.refuse(lever, f"hooks.{target}", f"{top} is not importable in this process")
        return None

    return applies


def _drop_bond_mask_apply(module) -> None:
    cls = getattr(module, "Featurizer")
    orig = cls.get_mask_features
    if getattr(orig, "_big", False):
        return

    def get_mask_features(self, _orig=orig):
        feats = _orig(self)
        bm = feats.get("bond_mask") if isinstance(feats, dict) else None
        if bm is not None:
            import torch

            feats["bond_mask"] = torch.zeros((0, 0), dtype=torch.long)
            _STATE["seams"]["drop_bond_mask_calls"] = _STATE["seams"].get("drop_bond_mask_calls", 0) + 1
        return feats

    get_mask_features._big = True
    get_mask_features.__wrapped__ = orig
    cls.get_mask_features = get_mask_features


def _chunk_policy(lever: str, rows: int, above_tok: int):
    """Build a ChunkPolicy.

    `above_tok` must be a positive token count.
    """
    pol = _chunk.ChunkPolicy(lever=lever, setting=int(above_tok), rows=int(rows))
    if pol.setting == "off":
        raise _registry.RefusalError(
            _registry.refuse(
                lever,
                "above_tok",
                f"above_tok={above_tok}: must be a positive token count (use 1 to chunk every input)",
            )
        )
    return pol


def _decide(lever: str, policy, n: int):
    dec = policy.decide(int(n))
    unit = _STATE["unit"] or _mem.PROCESS_UNIT
    _STATE["decisions"].setdefault(unit, {})[lever] = dec.as_record()
    return dec


COND_REASON = (
    "fp32 matrix multiplications in the diffusion conditioning may differ by 1 ulp when chunked (bf16 "
    "results are bitwise identical)"
)
APB_REASON = "the fp32 pair bias projection may differ by 1 ulp when chunked (LayerNorm is unaffected)"


def _cond_chunk_apply_module(module, rows: int, above_tok: int) -> None:
    cls = getattr(module, "DiffusionConditioning")
    orig = cls.prepare_cache
    if getattr(orig, "_big", False):
        return
    # Keep diffcache_free's wrapper outermost so it sees the whole cache, not a row block.
    under_diffcache = bool(getattr(orig, "_big_diffcache", False))
    if under_diffcache:
        orig = orig.__wrapped__
    policy = _chunk_policy("cond_chunk", rows, above_tok)

    def prepare_cache(self, relp_feature, z_trunk, inplace_safe=False, _orig=orig):
        n = int(z_trunk.shape[-3])
        dec = _decide("cond_chunk", policy, n)
        if not dec.engaged:
            _skip_once("cond_chunk", dec.detail + ": using the original implementation")
            return _orig(self, relp_feature, z_trunk, inplace_safe)

        def fn(z_blk, i0, i1):
            return _orig(self, relp_feature[..., i0:i1, :, :], z_blk, inplace_safe)

        out = _chunk.chunk_rows(
            fn,
            z_trunk,
            -3,
            dec.rows,
            exact="band",
            reason=COND_REASON,
            record=_record(),
            with_offsets=True,
            lever="cond_chunk",
            site="prepare_cache",
            extra={"policy": dec.source, "threshold": dec.threshold},
        )
        _seam("cond_cache")
        return out

    prepare_cache._big = True
    prepare_cache.__wrapped__ = orig
    cls.prepare_cache = prepare_cache
    if under_diffcache:
        _diffcache_free_apply_diffusion(module)


def _apb_bias_chunk_apply_module(module, rows: int, above_tok: int) -> None:
    cls = getattr(module, "AttentionPairBias")
    orig = cls.standard_multihead_attention
    if getattr(orig, "_big", False):
        return
    pfd = getattr(module, "permute_final_dims")
    policy = _chunk_policy("apb_bias_chunk", rows, above_tok)
    _STATE["apb_policy"] = policy

    def standard_multihead_attention(self, q, kv, z, inplace_safe=False, enable_efficient_fusion=False, _orig=orig):
        n = int(z.shape[-3])
        if enable_efficient_fusion:
            _skip_once("apb_bias_chunk", "original efficient fusion code path (no full-size LayerNorm copy is made)")
            return _orig(self, q, kv, z, inplace_safe, enable_efficient_fusion)
        dec = _decide("apb_bias_chunk", policy, n)
        if not dec.engaged:
            _skip_once("apb_bias_chunk", dec.detail + ": using the original implementation")
            return _orig(self, q, kv, z, inplace_safe, enable_efficient_fusion)

        def fn(z_blk):
            return self.linear_nobias_z(self.layernorm_z(z_blk))

        bias = _chunk.chunk_rows(
            fn,
            z,
            -3,
            dec.rows,
            exact="band",
            reason=APB_REASON,
            record=_record(),
            lever="apb_bias_chunk",
            site="pair_bias",
            extra={"policy": dec.source, "threshold": dec.threshold},
        )
        bias = pfd(bias, [2, 0, 1])  # [..., n_heads, N_token, N_token]
        return self.attention(q_x=q, kv_x=kv, attn_bias=bias, inplace_safe=inplace_safe)

    standard_multihead_attention._big = True
    standard_multihead_attention.__wrapped__ = orig
    cls.standard_multihead_attention = standard_multihead_attention


def apb_bias_chunked(apb_module, z):
    """Return the row-blocked pair bias [..., H, N, N], or None if row blocking does not apply.

    Repeats upstream's bias statement, like the restated `standard_multihead_attention` above.
    """
    policy = _STATE.get("apb_policy")
    if policy is None or _chunk is None:
        return None
    n = int(z.shape[-3])
    dec = _decide("apb_bias_chunk", policy, n)
    if not dec.engaged:
        _skip_once("apb_bias_chunk", dec.detail + ": using the caller's own pair bias computation")
        return None

    def fn(z_blk):
        return apb_module.linear_nobias_z(apb_module.layernorm_z(z_blk))

    bias = _chunk.chunk_rows(
        fn,
        z,
        -3,
        dec.rows,
        exact="band",
        reason=APB_REASON,
        record=_record(),
        lever="apb_bias_chunk",
        site="pair_bias",
        extra={"policy": dec.source, "threshold": dec.threshold},
    )
    d = bias.dim()
    return bias.permute(*range(d - 3), d - 1, d - 3, d - 2)  # [..., n_heads, N_token, N_token]


class _ZRows:
    __slots__ = ("z",)

    def __init__(self, z):
        self.z = z


def _wrap_pair_bias_modules(apb_module) -> bool:
    """Make one AttentionPairBias module compute its pair bias in row blocks.

    Above the token threshold, `layernorm_z` returns a placeholder that must go straight into
    `linear_nobias_z`.
    """
    ln, lin = apb_module.layernorm_z, apb_module.linear_nobias_z
    if getattr(ln.__dict__.get("forward"), "_big", False):
        return False
    o_ln, o_lin = ln.forward, lin.forward

    def ln_fwd(z, _o=o_ln):
        policy = _STATE.get("apb_policy")
        if (
            policy is None
            or _chunk is None
            or not hasattr(z, "dim")
            or z.dim() < 3
            or not policy.decide(int(z.shape[-3])).engaged
        ):
            return _o(z)
        return _ZRows(z)

    def lin_fwd(x, _o=o_lin, _m=apb_module):
        if not isinstance(x, _ZRows):
            return _o(x)
        b = apb_bias_chunked(_PairSite(o_ln, o_lin), x.z)  # [..., H, N, N]
        if b is None:  # If row blocking no longer applies, compute the bias in one pass.
            return _o(o_ln(x.z))
        d = b.dim()
        # Back to [..., N, N, H] since the caller permutes as upstream does.
        return b.permute(*range(d - 3), d - 2, d - 1, d - 3)

    ln_fwd._big = True
    lin_fwd._big = True
    ln_fwd.__wrapped__ = o_ln
    lin_fwd.__wrapped__ = o_lin
    ln.forward = ln_fwd
    lin.forward = lin_fwd
    return True


class _PairSite:
    __slots__ = ("layernorm_z", "linear_nobias_z")

    def __init__(self, ln, lin):
        self.layernorm_z, self.linear_nobias_z = ln, lin


def _install_dit_pair_bias_rows(runner) -> None:
    """Make the DiT blocks compute their pair bias in row blocks above the token threshold."""
    try:
        from protenix.model.modules import diffusion as Dm

        model = runner.model
        dms = (
            [model]
            if isinstance(model, Dm.DiffusionModule)
            else [m for m in model.modules() if isinstance(m, Dm.DiffusionModule)]
        )
        n = 0
        for dm in dms:
            for blk in dm.diffusion_transformer.blocks:
                n += int(_wrap_pair_bias_modules(blk.attention_pair_bias))
        _STATE["dit_pair_sites"] = _STATE.get("dit_pair_sites", 0) + n
        stacks = dit_bias_per_block(model)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(
                f"[{TAG}] MEM:apb_bias_chunk(dit_sites={n} dit_stacks_per_block={stacks}; the DiffusionTransformer "
                f"blocks' pair-bias LayerNorm + projection on {SETTINGS['apb_bias_chunk']['rows']}-row blocks above "
                f"{SETTINGS['apb_bias_chunk']['above_tok']} tokens on every sampler route; the fused stack's block "
                "biases produced one block at a time)\n"
            )
    except Exception as e:  # noqa: BLE001
        # Not fatal because the class-level patch, which restates upstream's code, still applies.
        sys.stderr.write(f"[{TAG}] MEM:apb_bias_chunk(dit_sites=0; {e!r})\n")


def znorm_permuted_rows(ln_forward, z):
    """Return LayerNorm(z) as a contiguous [..., C, N, N] tensor, built in row blocks.

    Return None if row blocking does not apply.
    """
    policy = _STATE.get("apb_policy")
    if policy is None or _chunk is None or not hasattr(z, "dim") or z.dim() < 3:
        return None
    n = int(z.shape[-3])
    dec = policy.decide(n)
    if not dec.engaged:
        return None
    import torch

    rows = max(1, int(dec.rows))
    lead = tuple(z.shape[:-3])
    N1, N2, C = int(z.shape[-3]), int(z.shape[-2]), None
    out = None
    for i0 in range(0, N1, rows):
        blk = ln_forward(z[..., i0 : i0 + rows, :, :])
        if out is None:
            C = int(blk.shape[-1])
            out = torch.empty(lead + (C, N1, N2), dtype=blk.dtype, device=blk.device)
        d = blk.dim()
        out[..., :, i0 : i0 + blk.shape[-3], :].copy_(blk.permute(*range(d - 3), d - 1, d - 3, d - 2))
    _STATE["znorm_rows_calls"] = _STATE.get("znorm_rows_calls", 0) + 1
    return out


class _LazyBias:
    """Placeholder for a DiT block's pair bias, computed when that block runs."""

    __slots__ = ("i", "z", "eff")

    def __init__(self, i, z, eff):
        self.i, self.z, self.eff = i, z, eff


class _ApbPerBlock:
    """Attention wrapper that builds each block's pair bias just before use."""

    def __init__(self, real, stack, bias_fn):
        self._real, self._stack, self._bias_fn = real, stack, bias_fn

    def __getattr__(self, name):
        return getattr(self._real, name)

    def dit_apb(self, qkvg, bias, *a, **k):
        if isinstance(bias, _LazyBias):
            _STATE["dit_bias_per_block"] = _STATE.get("dit_bias_per_block", 0) + 1
            bias = self._bias_fn(self._stack, bias.i, bias.z, bias.eff)
        return self._real.dit_apb(qkvg, bias, *a, **k)


def dit_bias_per_block(model) -> int:
    """Make the fused DiT stack build its pair biases one block at a time."""
    n = 0
    try:
        from protenix.model.modules import diffusion as Dm

        dms = (
            [model]
            if isinstance(model, Dm.DiffusionModule)
            else [m for m in model.modules() if isinstance(m, Dm.DiffusionModule)]
        )
    except Exception:  # noqa: BLE001
        dms = [getattr(model, "diffusion_module", model)]
    for dm in dms:
        dt = getattr(dm, "diffusion_transformer", None)
        st = getattr(dt, "_protenix_fpf_ditfast", None) if dt is not None else None
        if st is None or isinstance(getattr(st, "_apb", None), _ApbPerBlock):
            continue
        bias_fn = type(st)._bias
        st._apb = _ApbPerBlock(st._apb, st, bias_fn)
        # The stack requests all biases up front, so have `_bias` return placeholders.
        st._bias = lambda i, z, eff, _L=_LazyBias: _L(i, z, eff)
        n += 1
    _STATE["dit_stacks_per_block"] = _STATE.get("dit_stacks_per_block", 0) + n
    return n


def _relp_channels(r_max: int, s_max: int) -> int:
    """Return the relp channel count, as in embedders.py RelativePositionEncoding."""
    return 4 * int(r_max) + 2 * int(s_max) + 7


def _relp_carrier(feats, r_max: int, s_max: int):
    n = int(feats[0].shape[-1])
    return feats[0].view(n, 1, 1).expand(n, n, _relp_channels(r_max, s_max))


def _relp_rows_fn(feats, r_max: int, s_max: int) -> Callable:
    """Return a function that builds relp plane rows [i0, i1) as fp32 [i1 - i0, N, C].

    `feats` holds the five [N] token features in RELP_KEYS order. Upstream's generate_relp code
    (protenix/model/modules/embedders.py RelativePositionEncoding.generate_relp) is applied to a
    row block.
    """
    torch = sys.modules["torch"]
    F = torch.nn.functional
    asym_id, residue_index, entity_id, token_index, sym_id = feats
    r_max, s_max = int(r_max), int(s_max)

    def fn(blk, i0, i1):
        a_i, r_i, e_i, t_i, s_i = (f[i0:i1] for f in feats)
        b_same_chain = (a_i[:, None] == asym_id[None, :]).long()
        b_same_residue = (r_i[:, None] == residue_index[None, :]).long()
        b_same_entity = (e_i[:, None] == entity_id[None, :]).long()
        d_residue = torch.clip(
            input=r_i[:, None] - residue_index[None, :] + r_max, min=0, max=2 * r_max
        ) * b_same_chain + (1 - b_same_chain) * (2 * r_max + 1)
        a_rel_pos = F.one_hot(d_residue, 2 * (r_max + 1))
        d_token = torch.clip(
            input=t_i[:, None] - token_index[None, :] + r_max, min=0, max=2 * r_max
        ) * b_same_chain * b_same_residue + (1 - b_same_chain * b_same_residue) * (2 * r_max + 1)
        a_rel_token = F.one_hot(d_token, 2 * (r_max + 1))
        d_chain = torch.clip(input=s_i[:, None] - sym_id[None, :] + s_max, min=0, max=2 * s_max) * b_same_entity + (
            1 - b_same_entity
        ) * (2 * s_max + 1)
        a_rel_chain = F.one_hot(d_chain, 2 * (s_max + 1))
        return torch.cat([a_rel_pos, a_rel_token, b_same_entity[..., None], a_rel_chain], dim=-1).float()

    return fn


class LazyRelp:
    """Tensor-like view of the [N, N, C] relp one-hot plane that builds rows on demand.

    Only `rows(i0, i1)` and `[..., i0:i1, :, :]` indexing are supported.
    """

    __slots__ = ("feats", "r_max", "s_max", "n", "c", "shape", "dtype", "device", "is_cuda", "_fn")

    def __init__(self, feats, r_max: int, s_max: int):
        torch = sys.modules["torch"]
        self.feats = tuple(feats)
        self.r_max, self.s_max = int(r_max), int(s_max)
        self.n = int(self.feats[0].shape[-1])
        self.c = _relp_channels(self.r_max, self.s_max)
        self.shape = (self.n, self.n, self.c)
        self.dtype = torch.float32
        self.device = self.feats[0].device
        self.is_cuda = bool(self.feats[0].is_cuda)
        self._fn = _relp_rows_fn(self.feats, self.r_max, self.s_max)

    def rows(self, i0: int, i1: int):
        torch = sys.modules["torch"]
        i0, i1 = max(0, int(i0)), min(self.n, int(i1))
        with torch.no_grad():
            return self._fn(None, i0, i1)

    def carrier(self):
        return _relp_carrier(self.feats, self.r_max, self.s_max)

    def __getitem__(self, key):
        if (
            isinstance(key, tuple)
            and len(key) == 4
            and key[0] is Ellipsis
            and isinstance(key[1], slice)
            and key[1].step in (None, 1)
            and key[2] == slice(None)
            and key[3] == slice(None)
        ):
            i0 = 0 if key[1].start is None else int(key[1].start)
            i1 = self.n if key[1].stop is None else int(key[1].stop)
            return self.rows(i0, i1)
        raise TypeError(f"LazyRelp: unsupported index {key!r}. Only rows(i0, i1) and [..., i0:i1, :, :] are supported.")

    def dim(self) -> int:
        return 3

    def size(self, i=None):
        return self.shape if i is None else self.shape[i]

    def numel(self) -> int:
        return self.n * self.n * self.c

    nelement = numel

    def element_size(self) -> int:
        return 4

    def to(self, *a, **k):
        return self

    def __repr__(self) -> str:
        return f"LazyRelp(n_token={self.n}, channels={self.c}, device={self.device})"


LAZY_REASON = (
    "the one-hot rows are exact, but the relpe linear layer runs in row blocks, which may select a different kernel "
    "and change results by about 1 ulp"
)
MSA_ZFREE_REASON = "the same computation as the original MSABlock.forward, with the input z freed after its last use"
DIFFCACHE_REASON = "the same computation as the original code, with the diffusion pair cache freed after its last use"


def _owner(fn) -> str:
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', getattr(fn, '__name__', repr(fn)))}"


def _stock_owned(fn, module_name: str, qualname: str) -> bool:
    q = getattr(fn, "__qualname__", "") or ""
    return q.endswith(qualname) and not hasattr(fn, "__wrapped__") and not getattr(fn, "_big", False)


def _relp_lazy_apply_module(module, rows: int) -> None:
    """Patch RelativePositionEncoding to build the relp plane lazily in row blocks."""
    cls = getattr(module, "RelativePositionEncoding")
    orig_gen, orig_fwd = cls.generate_relp, cls.forward
    if getattr(orig_gen, "_big_lazy", False):
        return
    if getattr(orig_gen, "_big", False) or not _stock_owned(
        orig_gen, EMBEDDERS, "RelativePositionEncoding.generate_relp"
    ):
        raise _registry.RefusalError(
            _registry.refuse(
                "relp_lazy",
                "site_owned",
                f"RelativePositionEncoding.generate_relp is already patched by {_owner(orig_gen)} and relp_lazy would "
                "overwrite that patch, so big mode cannot run",
            )
        )
    if not _stock_owned(orig_fwd, EMBEDDERS, "RelativePositionEncoding.forward"):
        raise _registry.RefusalError(
            _registry.refuse(
                "relp_lazy", "site_owned", f"RelativePositionEncoding.forward is already patched by {_owner(orig_fwd)}"
            )
        )
    torch = sys.modules["torch"]

    def generate_relp(self, input_feature_dict, _orig=orig_gen):
        feats = tuple(input_feature_dict[k] for k in RELP_KEYS)
        if any(f.dim() != 1 for f in feats):
            _skip_once(
                "relp_lazy",
                f"batched token features (dims {[int(f.dim()) for f in feats]}): using the original implementation",
            )
            return _orig(self, input_feature_dict)
        input_feature_dict["relp"] = LazyRelp(feats, self.r_max, self.s_max)
        _STATE["seams"]["relp_lazy_items"] = _STATE["seams"].get("relp_lazy_items", 0) + 1
        _seam("relp")
        return input_feature_dict

    def forward(self, relp_feature, _orig=orig_fwd):
        if not isinstance(relp_feature, LazyRelp):
            return _orig(self, relp_feature)

        def fn(blk, i0, i1):
            return _orig(self, relp_feature.rows(i0, i1))

        return _chunk.chunk_rows(
            fn,
            relp_feature.carrier(),
            0,
            int(rows),
            exact="band",
            reason=LAZY_REASON,
            record=_record(),
            with_offsets=True,
            lever="relp_lazy",
            site="relpe_linear",
            extra={"n_token": relp_feature.n, "c_z": int(getattr(self, "c_z", 0) or 0)},
        )

    generate_relp._big = True
    generate_relp._big_lazy = True
    generate_relp.__wrapped__ = orig_gen
    forward._big = True
    forward.__wrapped__ = orig_fwd
    cls.generate_relp = generate_relp
    cls.forward = forward


def _msa_zfree_apply_module(module) -> None:
    """Patch MSABlock.forward to free the input pair tensor after its last read.

    The new forward is MSABlock.forward (upstream's protenix/model/modules/pairformer.py, protenix
    2.0.0) re-stated statement by statement.
    """
    cls = getattr(module, "MSABlock")
    orig = cls.forward
    if getattr(orig, "_big", False):
        return
    if not _stock_owned(orig, PAIRFORMER, "MSABlock.forward"):
        raise _registry.RefusalError(
            _registry.refuse(
                "msa_zfree",
                "site_owned",
                f"MSABlock.forward is already patched by {_owner(orig)} and msa_zfree would overwrite that patch, so "
                "big mode cannot run",
            )
        )
    torch = sys.modules["torch"]

    def forward(
        self,
        m,
        z,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        _orig=orig,
    ):
        z_in = z
        # Communication
        z = z + self.outer_product_mean_msa(
            m, inplace_safe=inplace_safe, chunk_size=chunk_size
        )
        if torch.is_grad_enabled():
            _skip_once("msa_zfree", "autograd enabled: nothing released")
        elif z_in.untyped_storage().data_ptr() == z.untyped_storage().data_ptr():
            _skip_once("msa_zfree", "the residual add returned the input's storage: nothing to release")
        else:
            st = z_in.untyped_storage()
            nb = int(st.nbytes())
            st.resize_(0)  # MSAModule.forward and get_pairformer_output rebind z, so the input z is not read again.
            _STATE["seams"]["msa_zfree_bytes_max"] = max(_STATE["seams"].get("msa_zfree_bytes_max", 0), nb)
            _STATE["seams"]["msa_zfree_calls"] = _STATE["seams"].get("msa_zfree_calls", 0) + 1
            _mark_once("msa_zfree", detail=f"block-input z storage released ({nb} B)")
        del z_in
        if not self.is_last_block:
            # MSA stack
            m = self.msa_stack(m, z)
        # Pair stack
        _, z = self.pair_stack(
            s=None,
            z=z,
            pair_mask=pair_mask,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        if not self.is_last_block:
            return m, z
        else:
            return None, z  # to ensure that `m` will not be used.

    forward._big = True
    forward.__wrapped__ = orig
    cls.forward = forward


def _diffcache_free_apply_diffusion(module) -> None:
    """Wrap prepare_cache to keep a weak reference to the diffusion pair cache."""
    cls = getattr(module, "DiffusionConditioning")
    orig = cls.prepare_cache
    if getattr(orig, "_big_diffcache", False):
        return
    torch = sys.modules["torch"]
    import weakref

    def prepare_cache(self, relp_feature, z_trunk, inplace_safe=False, _orig=orig):
        out = _orig(self, relp_feature, z_trunk, inplace_safe)
        if torch.is_tensor(out) and not torch.is_grad_enabled():
            _STATE["diffcache"] = weakref.ref(out)
        return out

    prepare_cache._big_diffcache = True
    prepare_cache._big = getattr(orig, "_big", False)  # cond_chunk's idempotence check reads this marker.
    prepare_cache.__wrapped__ = orig
    cls.prepare_cache = prepare_cache


def _diffcache_free_apply_confidence(module) -> None:
    """Patch ConfidenceHead.forward to free the diffusion pair cache on entry."""
    cls = getattr(module, "ConfidenceHead")
    orig = cls.forward
    if getattr(orig, "_big", False):
        return
    if not _stock_owned(orig, CONFIDENCE, "ConfidenceHead.forward"):
        raise _registry.RefusalError(
            _registry.refuse(
                "diffcache_free",
                "site_owned",
                f"ConfidenceHead.forward is already patched by {_owner(orig)}, so big mode cannot run",
            )
        )

    def forward(self, *a, _orig=orig, **k):
        ref = _STATE.get("diffcache")
        t = ref() if ref is not None else None
        _STATE["diffcache"] = None
        if t is None:
            _skip_once(
                "diffcache_free",
                "no diffusion pair cache alive at the confidence head (shared-variable cache off, or already released)",
            )
        else:
            st = t.untyped_storage()
            nb = int(st.nbytes())
            if nb > 0:
                st.resize_(0)
                _STATE["seams"]["diffcache_freed_bytes"] = _STATE["seams"].get("diffcache_freed_bytes", 0) + nb
                _mark_once("diffcache_free", detail=f"diffusion pair cache storage released ({nb} B)")
            else:
                _skip_once("diffcache_free", "the diffusion pair cache's storage was already empty")
            del t
        return _orig(self, *a, **k)

    forward._big = True
    forward.__wrapped__ = orig
    cls.forward = forward


def _register_levers() -> None:
    if _registry is None:
        return
    if "cond_chunk" in _registry.LEVERS:
        return

    @_registry.register(
        "drop_bond_mask",
        family="setting",
        exact="bitwise",
        exact_reason="the int64 bond mask is not used at inference (only protenix/model/loss.py reads it)",
        applies=_applies_import("drop_bond_mask", FEATURIZER),
        description="the featurizer's dense [N_atom, N_atom] int64 bond_mask replaced by an empty tensor",
        preconditions=("core", f"hooks.{FEATURIZER}"),
        settings=(),
    )
    def drop_bond_mask(ctx):
        how = _patch_when_imported("drop_bond_mask", FEATURIZER, _drop_bond_mask_apply)
        return _registry.Applied(
            lever="drop_bond_mask",
            settings={"placeholder": "[0, 0] int64"},
            sites=(f"{FEATURIZER}.Featurizer.get_mask_features",),
            notes=[how],
        )

    @_registry.register(
        "cond_chunk",
        family="chunk",
        exact="band",
        exact_reason=(
            "fp32 matrix multiplications in the diffusion conditioning may differ by 1 ulp when chunked (bf16 "
            "results are bitwise identical)"
        ),
        applies=_applies_import("cond_chunk", DIFFUSION),
        description="DiffusionConditioning.prepare_cache computed on `rows` token rows at a time",
        preconditions=("core", f"hooks.{DIFFUSION}"),
        settings=("rows", "above_tok"),
    )
    def cond_chunk(ctx):
        miss = _bind_chunk()
        if miss:
            raise _registry.RefusalError(_registry.refuse("cond_chunk", "core", miss))
        rows = ctx.setting("cond_chunk", "rows", SETTINGS["cond_chunk"]["rows"], cast=int)
        above_tok = ctx.setting("cond_chunk", "above_tok", SETTINGS["cond_chunk"]["above_tok"], cast=int)
        if rows < 1:
            raise _registry.RefusalError(_registry.refuse("cond_chunk", "rows", f"rows={rows}: must be positive"))
        _chunk_policy("cond_chunk", rows, above_tok)
        how = _patch_when_imported("cond_chunk", DIFFUSION, lambda m: _cond_chunk_apply_module(m, rows, above_tok))
        return _registry.Applied(
            lever="cond_chunk",
            settings={"rows": rows, "above_tok": above_tok},
            sites=(f"{DIFFUSION}.DiffusionConditioning.prepare_cache",),
            notes=[how],
        )

    @_registry.register(
        "apb_bias_chunk",
        family="chunk",
        exact="band",
        exact_reason="the fp32 pair bias projection may differ by 1 ulp when chunked (LayerNorm is unaffected)",
        applies=_applies_import("apb_bias_chunk", TRANSFORMER),
        description=(
            "AttentionPairBias pair bias linear_nobias_z(layernorm_z(z)) computed on `rows` token rows at a time"
        ),
        preconditions=("core", f"hooks.{TRANSFORMER}"),
        settings=("rows", "above_tok"),
    )
    def apb_bias_chunk(ctx):
        miss = _bind_chunk()
        if miss:
            raise _registry.RefusalError(_registry.refuse("apb_bias_chunk", "core", miss))
        rows = ctx.setting("apb_bias_chunk", "rows", SETTINGS["apb_bias_chunk"]["rows"], cast=int)
        above_tok = ctx.setting("apb_bias_chunk", "above_tok", SETTINGS["apb_bias_chunk"]["above_tok"], cast=int)
        if rows < 1:
            raise _registry.RefusalError(_registry.refuse("apb_bias_chunk", "rows", f"rows={rows}: must be positive"))
        _chunk_policy("apb_bias_chunk", rows, above_tok)
        how = _patch_when_imported(
            "apb_bias_chunk", TRANSFORMER, lambda m: _apb_bias_chunk_apply_module(m, rows, above_tok)
        )
        from . import runner_seam  # Also wrap the DiT blocks' pair-bias modules once the model exists.

        runner_seam.add("apb_bias_chunk", _install_dit_pair_bias_rows)
        runner_seam.arm()
        return _registry.Applied(
            lever="apb_bias_chunk",
            settings={"rows": rows, "above_tok": above_tok},
            sites=(f"{TRANSFORMER}.AttentionPairBias.standard_multihead_attention",),
            notes=[how],
        )

    @_registry.register(
        "relp_lazy",
        family="chunk",
        exact="band",
        exact_reason=LAZY_REASON,
        applies=_applies_import("relp_lazy", EMBEDDERS),
        description=(
            "relative position encoding computed on demand, `rows` token rows at a time, without "
            "storing the full one-hot tensor"
        ),
        preconditions=("core", f"hooks.{EMBEDDERS}", "site_owned"),
        settings=("rows",),
    )
    def relp_lazy(ctx):
        miss = _bind_chunk()
        if miss:
            raise _registry.RefusalError(_registry.refuse("relp_lazy", "core", miss))
        rows = ctx.setting("relp_lazy", "rows", SETTINGS["relp_lazy"]["rows"], cast=int)
        if rows < 1:
            raise _registry.RefusalError(_registry.refuse("relp_lazy", "rows", f"rows={rows}: must be positive"))
        how = _patch_when_imported("relp_lazy", EMBEDDERS, lambda m: _relp_lazy_apply_module(m, rows))
        return _registry.Applied(
            lever="relp_lazy",
            settings={"rows": rows},
            sites=(
                f"{EMBEDDERS}.RelativePositionEncoding.generate_relp",
                f"{EMBEDDERS}.RelativePositionEncoding.forward",
            ),
            notes=[how],
        )

    @_registry.register(
        "msa_zfree",
        family="allocator",
        exact="bitwise",
        exact_reason=MSA_ZFREE_REASON,
        applies=_applies_import("msa_zfree", PAIRFORMER),
        description="MSABlock.forward with its input pair tensor freed after the outer product mean is added",
        preconditions=("core", f"hooks.{PAIRFORMER}", "site_owned"),
        settings=(),
    )
    def msa_zfree(ctx):
        how = _patch_when_imported("msa_zfree", PAIRFORMER, _msa_zfree_apply_module)
        return _registry.Applied(lever="msa_zfree", settings={}, sites=(f"{PAIRFORMER}.MSABlock.forward",), notes=[how])

    @_registry.register(
        "diffcache_free",
        family="allocator",
        exact="bitwise",
        exact_reason=DIFFCACHE_REASON,
        applies=_applies_import("diffcache_free", DIFFUSION),
        description="the diffusion pair cache freed after sampling, when the confidence head starts",
        preconditions=("core", f"hooks.{DIFFUSION}", f"hooks.{CONFIDENCE}", "site_owned"),
        settings=(),
    )
    def diffcache_free(ctx):
        how = _patch_when_imported("diffcache_free", DIFFUSION, _diffcache_free_apply_diffusion)
        how_c = _patch_when_imported("diffcache_free:confidence", CONFIDENCE, _diffcache_free_apply_confidence)
        return _registry.Applied(
            lever="diffcache_free",
            settings={},
            sites=(f"{DIFFUSION}.DiffusionConditioning.prepare_cache", f"{CONFIDENCE}.ConfidenceHead.forward"),
            notes=[how, f"confidence:{how_c}"],
        )


def _counters() -> dict:
    if _allocator is None:
        return {}
    try:
        return _allocator.counters()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def _seam_counters() -> dict:
    return {("seam_" + k if k != "device" else k): v for k, v in _counters().items()}


def _seam(point: str) -> None:
    ctx = _STATE["ctx"]
    _STATE["peaks"].append({"unit": _STATE["unit"], "seam": point, "t": time.time(), **_seam_counters()})
    if ctx is not None:
        _allocator.release(ctx, "stage")


def _seams_apply(module) -> None:
    cls = getattr(module, "Protenix")
    orig = cls.get_pairformer_output
    if getattr(orig, "_big", False):
        return

    def get_pairformer_output(self, input_feature_dict, *a, _orig=orig, **k):
        out = _orig(self, input_feature_dict, *a, **k)
        bm = input_feature_dict.get("bond_mask") if isinstance(input_feature_dict, dict) else None
        rec = _record()
        if rec is not None and "drop_bond_mask" in rec.expected:
            if bm is None:
                rec.skip("drop_bond_mask", "no bond_mask feature in the input")
            elif int(bm.numel()) == 0:
                _mark_once("drop_bond_mask", detail="bond_mask empty on the trunk's input")
            else:
                rec.fallback(
                    "drop_bond_mask",
                    f"bond_mask present with shape {tuple(bm.shape)}: the featurizer ran without this optimization (a "
                    "dataloader worker may have forked before the patch was applied)",
                )
        _seam("trunk_end")
        return out

    get_pairformer_output._big = True
    get_pairformer_output.__wrapped__ = orig
    cls.get_pairformer_output = get_pairformer_output
    if hasattr(cls, "sample_diffusion"):
        orig_sd = cls.sample_diffusion

        def sample_diffusion(self, *a, _orig=orig_sd, **k):
            out = _orig(self, *a, **k)
            _seam("sampling_end")
            return out

        sample_diffusion._big = True
        sample_diffusion.__wrapped__ = orig_sd
        cls.sample_diffusion = sample_diffusion


def _on_item(n_token: int) -> None:
    rec = _record()
    if rec is None:
        return
    if _STATE["unit"] is not None:
        _unit_end()
    _STATE["n_unit"] += 1
    unit = f"item{_STATE['n_unit']}:{int(n_token)}tok"
    _STATE["unit"] = unit
    rec.unit_begin(unit)
    if _allocator is not None:
        _allocator.reset_peak()
    _STATE["peaks"].append({"unit": unit, "seam": "unit_begin", "t": time.time(), **_seam_counters()})


def _unit_end() -> None:
    rec = _record()
    unit = _STATE["unit"]
    if rec is None or unit is None:
        return
    _STATE["peaks"].append({"unit": unit, "seam": "unit_end", "t": time.time(), **_seam_counters()})
    if unit == PRE_ITEM_UNIT:
        rec.unit_end(unit)
        _STATE["unit"] = None
        return
    for lever in ("cond_chunk", "apb_bias_chunk"):
        if lever in rec.expected and lever not in rec.units[unit].ran and lever not in rec.units[unit].skipped:
            rec.skip(lever, "optimized code not reached for this input")
    if "cache_release" in rec.expected and "cache_release" not in rec.units[unit].ran:
        rec.skip("cache_release", "no cache release point reached for this input")
    patched = _STATE["patched"]
    for lever, keys in (
        ("relp_lazy", ("relp_lazy",)),
        ("msa_zfree", ("msa_zfree",)),
        ("diffcache_free", ("diffcache_free", "diffcache_free:confidence")),
        ("drop_bond_mask", ("drop_bond_mask", "big_seams")),
    ):
        # Record a skip only for installed patches, so a missing patch fails the end-of-run check.
        if (
            lever in rec.expected
            and lever not in rec.units[unit].ran
            and lever not in rec.units[unit].skipped
            and all(patched.get(k) for k in keys)
        ):
            rec.skip(lever, "optimized code not reached for this input")
    rec.unit_end(unit)
    _STATE["unit"] = None


def activate(base: str, environ=None) -> List[str]:
    """Apply the `big` memory optimizations on top of mode `base`."""
    environ = os.environ if environ is None else environ
    why = available()
    if why:
        _STATE["install_error"] = why
        return [f"{MARK}{lv}:refused(core)" for lv in LINE]
    _register_levers()
    ctx = _registry.Ctx(
        prefix=PREFIX,
        tag=TAG,
        framework="torch",
        environ=environ,
        graphs=False,
        settings={"cache_release": dict(SETTINGS["cache_release"])},
        hooks={
            lv: {"module": m}
            for lv, m in (
                ("drop_bond_mask", FEATURIZER),
                ("cond_chunk", DIFFUSION),
                ("apb_bias_chunk", TRANSFORMER),
                ("cache_release", MODEL),
                ("relp_lazy", EMBEDDERS),
                ("msa_zfree", PAIRFORMER),
                ("diffcache_free", DIFFUSION),
            )
        },
        extra={"base": base, "line": list(LINE), "seams": ["relp", "trunk_end", "cond_cache", "sampling_end"]},
    )
    line = _mem.BigLine(
        base=base,
        levers=LINE,
        lines={"default": {"levers": tuple(LINE), "tier": "band", "cost_note": "the default configuration"}},
    )
    rec = _mem.apply(line, ctx, strict=False, switches=None, allow_partial=False)
    _STATE["record"], _STATE["ctx"] = rec, ctx
    rec.unit_begin(PRE_ITEM_UNIT, expected=())
    _STATE["unit"] = PRE_ITEM_UNIT
    _patch_when_imported("big_seams", MODEL, _seams_apply)
    _runner_hooks.install()
    _runner_hooks.add_item_listener(_on_item)
    marks = []
    for a in rec.applied:
        marks.append(f"{MARK}{a.lever}({a.notes[0] if a.notes else 'applied'})")
    for r in rec.refused:
        marks.append(f"{MARK}{r.lever}:refused({r.precondition})")
    return marks


def state() -> Optional[dict]:
    rec = _record()
    if rec is None:
        return None if _STATE["install_error"] is None else {"refused": _STATE["install_error"], "line": list(LINE)}
    if _STATE["unit"] is not None:
        _unit_end()
    block = rec.manifest_block()
    if _STATE.get("verdict") is not None:
        block["exit"] = dict(_STATE["verdict"])
    block["seams"] = dict(_STATE["seams"])
    block["decisions"] = {u: dict(d) for u, d in _STATE["decisions"].items()}
    block["patched"] = dict(_STATE["patched"])
    return block


def _token(v) -> str:
    """Replace whitespace runs with `_` so the value is a single token."""
    return "_".join(str(v).split())


def evidence(name: str, block: Optional[dict]) -> list:
    if not block or block.get("refused"):
        return [("refused", 1)] if block else []
    lv = next((a for a in (block.get("levers") or []) if a.get("lever") == name), None)
    if lv is None:
        return []
    pairs = [("exact", lv.get("exact"))] + [(k, _token(v)) for k, v in sorted((lv.get("settings") or {}).items())]
    units = (block.get("census") or {}).get("units") or {}
    ran = sum(1 for u in units.values() if name in (u.get("ran") or []))
    skipped = sum(1 for u in units.values() if name in (u.get("skipped") or {}))
    fell = sum(1 for u in units.values() if name in (u.get("fallback") or {}))
    calls = sum(n for site in ((lv.get("detail") or {}).get("calls") or {}).values() for n in site.values())
    if name == "apb_bias_chunk":
        pairs = pairs + [
            ("dit_sites", int(_STATE.get("dit_pair_sites", 0))),
            ("dit_stacks_per_block", int(_STATE.get("dit_stacks_per_block", 0))),
            ("dit_bias_per_block", int(_STATE.get("dit_bias_per_block", 0))),
            ("znorm_rows_calls", int(_STATE.get("znorm_rows_calls", 0))),
        ]
    return pairs + [("units_ran", ran), ("units_skipped", skipped), ("units_fallback", fell), ("calls", calls or ran)]


def reconcile(rep: dict) -> dict:
    """Move optimizations that fail the end-of-run check to the report's fallback list."""
    rec = _record()
    if rec is None:
        if _STATE["install_error"] is not None:
            rep = dict(rep)
            rep["big"] = {"refused": _STATE["install_error"], "line": list(LINE)}
        return rep
    if _STATE["unit"] is not None:
        _unit_end()
    v = rec.exit_gate(0, expect_units=True, allow_partial=False)
    if _STATE["n_unit"] == 0:  # Fail closed if the per-item hook never fired.
        v = dict(
            v,
            partial=list(rec.expected),
            reasons={
                lv: "no input recorded (the per-input hook in runner_hooks was never called)" for lv in rec.expected
            },
            exit_code=v.get("exit_code") if not rec.expected else 3,
            no_item_unit=True,
        )
    _STATE["verdict"] = v
    r = dict(rep)
    on, fb = list(r.get("levers_applied") or []), list(r.get("levers_fallback") or [])
    why = dict(r.get("fallback_reasons") or {})
    for lever in v["partial"]:
        if lever in on:
            on.remove(lever)
        if lever not in fb:
            fb.append(lever)
        why[lever] = "big: " + str(v["reasons"].get(lever, "partial"))
    r.update(levers_applied=on, levers_fallback=fb, fallback_reasons=why, partial=bool(fb), levers_unavailable=list(fb))
    r["big"] = state()
    return r
