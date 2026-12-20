# Memory optimizations for ESMFold2 on long sequences and large complexes on one GPU.
#
# Patches the Biohub `transformers` ESMFold2 classes at runtime, and each optimization is off unless
# apply() enables it. The patches include _run_one_loop re-issued to free dead pair tensors early,
# and a torch trunc_normal_ rejection sampler re-issued in row chunks with the same RNG stream.
from __future__ import annotations
import os, sys, json, atexit, inspect, textwrap, hashlib, time, weakref
import torch
import torch.nn.functional as F
from torch import Tensor

__version__ = "1.5.0"
_STATS = {
    "loop_calls": 0,
    "cond_calls": 0,
    "cond_xl_calls": 0,
    "cond_hook_calls": 0,
    "free_bytes": 0,
    "free_events": 0,
    "esmc_offload_events": 0,
    "esmc_reload_events": 0,
    "lm_streamed_passes": 0,
    "lm_streamed_blocks": 0,
    "lm_stream_h2d_bytes": 0,
    "verify_checks": 0,
    "verify_mismatch": 0,
    "s2p_calls": 0,
    "s2p_xl_calls": 0,
    "relpos_calls": 0,
    "relpos_xl_calls": 0,
    "owned_blocks": 0,
    "disto_cpu_events": 0,
    "init_xl_calls": 0,
    "init_rounds": 0,
    "inject_xl_calls": 0,
}
_APPLIED = {}
_ORIG = {}
model_ref = weakref.WeakValueDictionary()
_CFG = {
    "rows_target": 262144,
    "probe": 0,
    "free": set(),
    "cond": "",
    "esmc_min_tok": 0,
    "loopfree": False,
    "own": False,
    "lmpair": False,
    "relpos": False,
    "initlean": False,
}


def _log(msg):
    print(f"[EF2XL] {msg}", file=sys.stderr, flush=True)


def _mods():
    import transformers.models.esmfold2.modeling_esmfold2_common as CMN
    import transformers.models.esmfold2.modeling_esmfold2 as MOD

    return CMN, MOD


def _rows_for(L: int) -> int:
    r = max(1, _CFG["rows_target"] // max(1, L))
    return max(16, min(L, r))


def _shift4(block: str) -> str:
    return "".join((l[4:] if l.startswith("    ") else l) for l in block.splitlines(keepends=True))


def _patch_method(owner, name, edits, tag, extra_globals=None):
    """Patch a method by editing its source text and recompiling it."""
    fn = getattr(owner, name)
    src = textwrap.dedent(inspect.getsource(fn))
    sha = hashlib.sha256(src.encode()).hexdigest()[:12]
    for anchor, replacement in edits:
        # Remove 4 spaces so the edits match the dedented source.
        anchor = _shift4(anchor)
        replacement = _shift4(replacement)
        n = src.count(anchor)
        if n != 1:
            raise RuntimeError(
                f"[EF2XL] patch {tag}: expected the anchor exactly once, found it {n} times: "
                f"{anchor[:70]!r} (source sha {sha})"
            )
        src = src.replace(anchor, replacement)
    mod = sys.modules[owner.__module__]
    g = dict(mod.__dict__)
    g.update(
        {
            "_EF2XL_STATS": _STATS,
            "_ef2xl_free": _free_storage,
            "_EF2XL_CFG": _CFG,
            "torch": torch,
            "F": F,
            "_ef2xl_inject_linear": _inject_linear_xl,
        }
    )
    if extra_globals:
        g.update(extra_globals)
    loc = {}
    exec(compile(src, f"<ef2xl:{tag}:{sha}>", "exec"), g, loc)
    new_fn = loc[name]
    _ORIG[f"{tag}"] = fn
    setattr(owner, name, new_fn)
    return sha


def _free_storage(t, label):
    if t is None or not isinstance(t, torch.Tensor):
        return
    try:
        nb = t.untyped_storage().nbytes()
        if nb > 0:
            t.untyped_storage().resize_(0)
            _STATS["free_bytes"] += nb
            _STATS["free_events"] += 1
    except Exception as e:  # pragma: no cover
        print(f"[EF2XL] free({label}) failed: {e}", file=sys.stderr)


# Edits to _run_one_loop that free tensors after their last use.
_LOOP_EDITS = [
    (
        "        for _ in range(total_steps):\n",
        (
            "        _EF2XL_STATS['loop_calls'] += 1\n"
            "        if _EF2XL_CFG['loopfree'] and (not _per_loop_lm_dropout) and lm_z is not None and "
            "self.lm_encoder is not None and lm_z.dtype != z_init.dtype:\n"
            "            _lmz32 = lm_z\n"
            "            lm_z = lm_z.to(z_init.dtype)\n"
            "            if 'lmz' in _EF2XL_CFG['free']:\n"
            "                _ef2xl_free(_lmz32, 'lm_z_fp32')\n"
            "            del _lmz32\n"
            "        for _ef2xl_step in range(total_steps):\n"
        ),
    ),
    (
        "            z = self.folding_trunk(z, pair_attention_mask=pair_mask)\n",
        "            if _EF2XL_CFG['loopfree']:\n"
        "                del lm_z_i, refined_lm_z, z_inject_pair, injected_pair\n"
        "            if _EF2XL_CFG['own']:\n"
        "                _zh = [z]\n"
        "                del z\n"
        "                z = self.folding_trunk(_zh, pair_attention_mask=pair_mask)\n"
        "                del _zh\n"
        "            else:\n"
        "                z = self.folding_trunk(z, pair_attention_mask=pair_mask)\n",
    ),
    (
        "            injected_pair = self.parcae_input_norm(z_inject_pair)\n"
        "            z = a * z + F.linear(injected_pair.to(z.dtype), b_mat)\n",
        "            if _EF2XL_CFG['own']:\n"
        "                refined_lm_z = None\n"
        "                _lin = _ef2xl_inject_linear(self.parcae_input_norm, z_inject_pair, b_mat, z.dtype)\n"
        "                injected_pair = None\n"
        "                if z_inject_pair is not z_init:\n"
        "                    z_inject_pair = None\n"
        "                z = a * z + _lin\n"
        "                del _lin\n"
        "            else:\n"
        "                injected_pair = self.parcae_input_norm(z_inject_pair)\n"
        "                z = a * z + F.linear(injected_pair.to(z.dtype), b_mat)\n",
    ),
    (
        "                z_inject_pair = (\n"
        "                    msa_pair\n"
        "                    if self.config.msa_encoder_overwrite\n"
        "                    else (z_inject_pair + msa_pair)\n"
        "                )\n",
        "                z_inject_pair = (\n"
        "                    msa_pair\n"
        "                    if self.config.msa_encoder_overwrite\n"
        "                    else (z_inject_pair + msa_pair)\n"
        "                )\n"
        "                if _EF2XL_CFG['loopfree']:\n"
        "                    msa_pair = None\n",
    ),
    (
        "                refined_lm_z = self.lm_encoder(\n"
        "                    lm_z_i.to(z_init.dtype), pair_attention_mask=pair_mask\n"
        "                )\n",
        "                if _EF2XL_CFG['own']:\n"
        "                    _lh = [lm_z_i.to(z_init.dtype)]\n"
        "                    if lm_z_i is not lm_z:\n"
        "                        lm_z_i = None\n"
        "                    refined_lm_z = self.lm_encoder(_lh, pair_attention_mask=pair_mask)\n"
        "                    del _lh\n"
        "                else:\n"
        "                    refined_lm_z = self.lm_encoder(\n"
        "                        lm_z_i.to(z_init.dtype), pair_attention_mask=pair_mask\n"
        "                    )\n",
    ),
]


# Let FoldingTrunk.forward take a one-element list so it can free its input early.
_FT_EDITS = [
    (
        "        orig_dtype = pair.dtype\n",
        "        if isinstance(pair, list):\n"
        "            _h0 = pair\n"
        "            pair = _h0.pop()\n"
        "            del _h0\n"
        "        orig_dtype = pair.dtype\n",
    ),
    (
        "                pair = fn(pair)\n",
        "                if _EF2XL_CFG['own']:\n"
        "                    _h = [pair]\n"
        "                    del pair\n"
        "                    pair = _ef2xl_owned_block(block, _h, pair_attention_mask)\n"
        "                    del _h\n"
        "                else:\n"
        "                    pair = fn(pair)\n",
    ),
]


def _owned_block(block, holder, pair_attention_mask):
    """Repeat PairUpdateBlock.forward's code, but take the input from `holder` so it can be freed early."""
    _STATS["owned_blocks"] += 1
    pair = holder.pop()
    if block._can_use_fused_trimul_with_residual(pair):
        pair = block._fused_trimul_with_residual(pair, "outgoing", pair_attention_mask)
        pair = block._fused_trimul_with_residual(pair, "incoming", pair_attention_mask)
    else:
        pair = block.row_drop(pair, block.tri_mul_out(pair, mask=pair_attention_mask))
        pair = block.row_drop(pair, block.tri_mul_in(pair, mask=pair_attention_mask))
    pair = block.pair_transition(pair)
    return pair


# Free ConfidenceHead inputs after their last use.
_CONF_EDITS = [
    (
        "        z_base = self.z_norm(z)\n",
        "        z_base = self.z_norm(z)\n        if 'z' in _EF2XL_CFG['free']:\n            _ef2xl_free(z, 'z')\n",
    ),
    (
        "            z_base = z_base + relative_position_encoding\n",
        "            z_base = z_base + relative_position_encoding\n"
        "            if 'relpos' in _EF2XL_CFG['free']:\n"
        "                _ef2xl_free(relative_position_encoding, 'relpos')\n",
    ),
    (
        "            z_base = z_base + token_bonds_encoding\n",
        "            z_base = z_base + token_bonds_encoding\n"
        "            if 'relpos' in _EF2XL_CFG['free']:\n"
        "                _ef2xl_free(token_bonds_encoding, 'bonds')\n",
    ),
    (
        "        pair = pair + self.dist_bin_pairwise_embed(distogram_bins)\n",
        "        pair = pair + self.dist_bin_pairwise_embed(distogram_bins)\n        del z_base\n",
    ),
]

_COND_EDITS = [
    (
        "            z_rel = relative_position_encoding.to(dtype=torch.float32)\n"
        "            z = torch.cat([z_trunk.to(dtype=torch.float32), z_rel], dim=-1)\n"
        "            z = self.z_proj(self.z_input_norm(z))\n"
        "            with torch.autocast(device_type=\"cuda\", dtype=torch.bfloat16):\n"
        "                for block in self.z_transitions:\n"
        "                    z = z + block(z)\n",
        "            z = _ef2xl_cond_pair(self, z_trunk, relative_position_encoding)\n",
    ),
]


def _cond_pair_xl(self, z_trunk: Tensor, relative_position_encoding: Tensor) -> Tensor:
    _STATS["cond_calls"] += 1
    mode = _CFG["cond"]
    B, L, L2, cz = z_trunk.shape
    if (not z_trunk.is_cuda) or B != 1 or mode != "lean":
        z_rel = relative_position_encoding.to(dtype=torch.float32)
        z = torch.cat([z_trunk.to(dtype=torch.float32), z_rel], dim=-1)
        z = self.z_proj(self.z_input_norm(z))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for block in self.z_transitions:
                z = z + block(z)
        return z
    _STATS["cond_xl_calls"] += 1
    R = _rows_for(L)
    dev = z_trunk.device
    # Normalize in row chunks but apply z_proj in one matmul, as upstream does, to keep results exact.
    zin = torch.empty((B, L, L2, 2 * cz), dtype=torch.float32, device=dev)
    for s in range(0, L, R):
        e = min(s + R, L)
        zr = torch.cat(
            [z_trunk[:, s:e].to(dtype=torch.float32), relative_position_encoding[:, s:e].to(dtype=torch.float32)],
            dim=-1,
        )
        zin[:, s:e] = self.z_input_norm(zr)
        del zr
    z = self.z_proj(zin)
    del zin
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for block in self.z_transitions:
            znew = torch.empty_like(z)
            for s in range(0, L, R):
                e = min(s + R, L)
                zs = z[:, s:e]
                znew[:, s:e] = zs + block(zs)
            z = znew
            del znew
    return z


PAIR_PATH_HOOK = "_ef2_pair_path"  # Must match PAIR_PATH_HOOK in ef2_dit.py.


def _cond_pair_hook(self, z_trunk: Tensor, relative_position_encoding: Tensor) -> Tensor:
    _STATS["cond_hook_calls"] += 1
    return _cond_pair_xl(self, z_trunk, relative_position_encoding)


_LMS_EDITS = [
    ("        lm_z = self.base_z_mlp(lm_z)  # [B, L, L, d_z]\n", "        lm_z = _ef2xl_s2p(self.base_z_mlp, lm_z)\n")
]


def _s2p_xl(mlp, x):
    _STATS["s2p_calls"] += 1
    if (not _CFG["lmpair"]) or (not x.is_cuda) or x.dim() != 3:
        return mlp(x)
    _STATS["s2p_xl_calls"] += 1
    s2p, ln = mlp[0], mlp[1]
    xd = s2p.downproject(x)
    B, L, dz = xd.shape
    R = _rows_for(L)
    out = None
    for s in range(0, L, R):
        e = min(s + R, L)
        xr = xd[:, s:e]
        cat = torch.cat([(xr.unsqueeze(2) * xd.unsqueeze(1)), (xr.unsqueeze(2) - xd.unsqueeze(1))], dim=3)
        y = ln(s2p.output_mlp(cat))
        if out is None:
            out = torch.empty((B, L, L, y.shape[-1]), dtype=y.dtype, device=y.device)
        out[:, s:e] = y
        del cat, y, xr
    return out


# Row-chunked version of ResIdxAsymIdSymIdEntityIdEncoding.forward, repeating upstream's code.
def _relpos_xl(self, residue_index, asym_id, sym_id, entity_id, token_index):
    _STATS["relpos_calls"] += 1
    if (not _CFG["relpos"]) or (not residue_index.is_cuda):
        return _ORIG["relpos_forward"](self, residue_index, asym_id, sym_id, entity_id, token_index)
    _STATS["relpos_xl_calls"] += 1
    B, L = residue_index.shape
    R = _rows_for(L)
    out = None
    nr, nc = self.n_relative_residx_bins, self.n_relative_chain_bins
    for s in range(0, L, R):
        e = min(s + R, L)
        bij_same_chain = asym_id[:, s:e].unsqueeze(2) == asym_id.unsqueeze(1)
        bij_same_residue = residue_index[:, s:e].unsqueeze(2) == residue_index.unsqueeze(1)
        bij_same_entity = entity_id[:, s:e].unsqueeze(2) == entity_id.unsqueeze(1)
        dij_residue = residue_index[:, s:e].unsqueeze(2) - residue_index.unsqueeze(1)
        dij_residue = torch.clip(dij_residue + nr, 0, 2 * nr)
        dij_residue = torch.where(bij_same_chain, dij_residue, 2 * nr + 1)
        aij_rel_pos = F.one_hot(dij_residue, 2 * nr + 2)
        dij_token = torch.clip(token_index[:, s:e].unsqueeze(2) - token_index.unsqueeze(1) + nr, 0, 2 * nr)
        dij_token = torch.where(bij_same_chain & bij_same_residue, dij_token, 2 * nr + 1)
        aij_rel_token = F.one_hot(dij_token, 2 * nr + 2)
        dij_chain = torch.clip(sym_id[:, s:e].unsqueeze(2) - sym_id.unsqueeze(1) + nc, 0, 2 * nc)
        dij_chain = torch.where(bij_same_chain, 2 * nc + 1, dij_chain)
        aij_rel_chain = F.one_hot(dij_chain, 2 * nc + 2)
        feats = torch.cat(
            [aij_rel_pos.float(), aij_rel_token.float(), bij_same_entity.float().unsqueeze(-1), aij_rel_chain.float()],
            dim=-1,
        )
        y = self.embed(feats)
        if out is None:
            out = torch.empty((B, L, L, y.shape[-1]), dtype=y.dtype, device=y.device)
        out[:, s:e] = y
        del feats, y, aij_rel_pos, aij_rel_token, aij_rel_chain, dij_residue, dij_token, dij_chain, bij_same_chain, bij_same_residue, bij_same_entity
    return out


# Row-chunked sampler that follows torch.nn.init.trunc_normal_ (torch 2.13 rejection branch, p >
# 0.3) and produces the same values and RNG state.
def _trunc_normal_lean_(tensor, mean, std, a, b):
    import math as _m

    def norm_cdf(x):
        return (1.0 + _m.erf(x / _m.sqrt(2.0))) / 2.0

    p = norm_cdf((b - mean) / std) - norm_cdf((a - mean) / std)
    # Older torch versions use a different sampling algorithm.
    if p <= 0.3 or tensor.dim() < 2 or torch.__version__ < "2.12.dev0":
        return torch.nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)
    lo = tensor.new_tensor(a, device="cpu").item()
    hi = tensor.new_tensor(b, device="cpu").item()
    with torch.no_grad():
        result = tensor.normal_(mean, std)
        L = result.shape[1]
        R = _rows_for(L)
        while True:
            anybad = False
            for s_ in range(0, L, R):
                blk = result[:, s_ : s_ + R]
                if bool(((blk < lo) | (blk > hi)).any()):
                    anybad = True
                    break
            if not anybad:
                break
            _STATS["init_rounds"] += 1
            # Draw a full-size tensor, as upstream does, to keep the same RNG stream.
            cand = torch.empty_like(result).normal_(mean, std)
            for s_ in range(0, L, R):
                blk = result[:, s_ : s_ + R]
                cb = cand[:, s_ : s_ + R]
                m = (blk < lo) | (blk > hi)
                blk.copy_(torch.where(m, cb, blk))
                del m, cb
            del cand
    return tensor


def _init_pair_state_xl(self, ref):
    if (not _CFG["initlean"]) or (not ref.is_cuda):
        return _ORIG["init_pair_state"](self, ref)
    import math as _m

    _STATS["init_xl_calls"] += 1
    std = _m.sqrt(2.0 / (5.0 * ref.shape[-1]))
    state = torch.empty_like(ref, dtype=torch.float32)
    _trunc_normal_lean_(state, 0.0, std, -3 * std, 3 * std)
    return state.to(dtype=ref.dtype)


# Compute F.linear(norm(z_inject_pair).to(dt), b_mat) in row chunks.
def _inject_linear_xl(norm, z_inject_pair, b_mat, dt):
    _STATS["inject_xl_calls"] += 1
    B, L = z_inject_pair.shape[0], z_inject_pair.shape[1]
    R = _rows_for(L)
    out = None
    for s_ in range(0, L, R):
        y = F.linear(norm(z_inject_pair[:, s_ : s_ + R]).to(dt), b_mat)
        if out is None:
            out = torch.empty((B, L) + tuple(y.shape[2:]), dtype=y.dtype, device=y.device)
        out[:, s_ : s_ + R] = y
        del y
    return out


def _install_disto_cpu(model):
    if getattr(model, "_ef2xl_disto_hook", None) is not None:
        return

    pinned = weakref.WeakSet()

    def hook(mod, args, out):
        if isinstance(out, torch.Tensor) and out.is_cuda and out.dim() == 4:
            _STATS["disto_cpu_events"] += 1
            # A script may keep many results, and pinned ones take up to twice their size.
            if len(pinned) > 16 and sum(kept.nbytes() for kept in pinned) > 2**31:
                return out.cpu()
            host_t = torch.empty(out.shape, dtype=out.dtype, device="cpu", pin_memory=True)
            pinned.add(host_t.untyped_storage())
            host_t.copy_(out)
            torch.cuda.synchronize()
            return host_t
        return out

    model._ef2xl_disto_hook = model.distogram_head.register_forward_hook(hook)


def _install_esmc_offload_legacy(model, min_tok: int):
    """Stream LM blocks from host memory with per-block `.to()` hooks on long inputs."""
    MODcls = type(model)
    if "esmc_clhs" in _ORIG:
        return
    orig = MODcls._compute_lm_hidden_states
    _ORIG["esmc_clhs"] = orig

    def _blocks(lm):
        bl = getattr(getattr(lm, "transformer", None), "blocks", None)
        return bl if isinstance(bl, torch.nn.ModuleList) and len(bl) > 0 else None

    def _hook(lm, dev):
        if getattr(lm, "_ef2xl_stream_hooks", None):
            return

        def pre(m, args):
            with torch.inference_mode(mode=False), torch.no_grad():
                m.to(dev)
            _STATS["lm_streamed_blocks"] += 1

        def post(m, args, out):
            with torch.inference_mode(mode=False), torch.no_grad():
                m.to("cpu")

        lm._ef2xl_stream_hooks = [
            h for blk in _blocks(lm) for h in (blk.register_forward_pre_hook(pre), blk.register_forward_hook(post))
        ]

    def _unhook(lm):
        for h in getattr(lm, "_ef2xl_stream_hooks", None) or []:
            h.remove()
        lm._ef2xl_stream_hooks = None

    def clhs(self, input_ids, *a, **k):
        lm = self._esmc
        if lm is None:
            return orig(self, input_ids, *a, **k)
        dev = input_ids.device
        ntok = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else 0
        blocks = _blocks(lm)
        where = getattr(lm, "_ef2xl_where", "cuda")
        if ntok < min_tok or blocks is None or dev.type != "cuda":
            if where != "cuda":
                t0 = time.time()
                _unhook(lm)
                lm.to(dev)
                torch.cuda.synchronize()
                lm._ef2xl_where = "cuda"
                _STATS["esmc_reload_events"] += 1
                _log(f"language model moved to the GPU ({time.time() - t0:.1f}s)")
            return orig(self, input_ids, *a, **k)
        if where == "cuda":
            t0 = time.time()
            blocks.to("cpu")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            lm._ef2xl_where = "host"
            _log(f"language model blocks moved to the CPU ({ntok} tokens, {time.time() - t0:.1f}s)")
        _hook(lm, dev)
        t0 = time.time()
        out = orig(self, input_ids, *a, **k)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        _STATS["esmc_offload_events"] += 1
        _STATS["lm_streamed_passes"] += 1
        _log(
            f"language model blocks streamed from host memory during the pass ({ntok} tokens, {len(blocks)} blocks, "
            f"{time.time() - t0:.1f}s)"
        )
        return out

    MODcls._compute_lm_hidden_states = clhs


X4_ENGINES = ("pinned", "legacy")
_X4_STATE = {"streamer": None, "engine": None}


def _x4_engine(requested=None) -> str:
    """Validate the LM streaming implementation name, defaulting to "pinned"."""
    v = "pinned" if requested in (None, "") else str(requested).strip().lower()
    if v not in X4_ENGINES:
        raise ValueError(f"x4 engine {v!r}: expected one of {X4_ENGINES}")
    return v


class _PinnedBlockStreamer:
    """Stream LM blocks from pinned host memory with double-buffered prefetch.

    The pinned copies are never refreshed, so LM weights must not change after pinning.
    """

    ALIGN = 256
    NSLOT = 2

    def __init__(self, lm, blocks, dev):
        self.lm, self.blocks, self.dev = lm, blocks, torch.device(dev)
        self.n = len(blocks)
        self.entries = [None] * self.n  # Per block: [(tensor, offset, nbytes, shape, stride)]
        self.host = [None] * self.n
        self.sig = [None] * self.n
        self.slots = {}
        self.slot_rr = {}
        self.slot_done = {}
        self.ready = [None] * self.n
        self.cur = {}
        self.copy_stream = None
        self.hooks = None
        self.where = "cuda"
        self.pinned_bytes = 0
        self.t_pin_s = None

    @staticmethod
    def _leaves(block):
        seen, out = set(), []
        for mod in block.modules():
            for name, t in list(mod._parameters.items()) + list(mod._buffers.items()):
                if t is None or id(t) in seen:
                    continue
                seen.add(id(t))
                out.append(t)
        return out

    @staticmethod
    def _dense(t):
        try:
            return t.is_contiguous() or t.contiguous().numel() * t.element_size() == t.untyped_storage().nbytes()
        except Exception:
            return t.is_contiguous()

    def _view(self, flat, o, nb, dtype, shape, stride):
        v = flat[o : o + nb].view(dtype)
        return v.as_strided(shape, stride) if len(shape) else v.reshape(())

    def __reduce__(self):  # A copy of the language model gets no streamer.
        return type(None), ()

    def pin(self):
        """Move each block's weights into one pinned host buffer and point the block at it."""
        t0 = time.time()
        with torch.inference_mode(mode=False), torch.no_grad():
            for bi, blk in enumerate(self.blocks):
                lay, off = [], 0
                for t in self._leaves(blk):
                    nb = t.numel() * t.element_size()
                    stride = tuple(t.stride()) if (t.is_contiguous() or self._dense(t)) else None
                    lay.append([t, off, nb, tuple(t.shape), stride])
                    off = -(-(off + max(nb, 1)) // self.ALIGN) * self.ALIGN
                host = torch.empty(max(off, self.ALIGN), dtype=torch.uint8, pin_memory=True)
                for e in lay:
                    t, o, nb, shape, stride = e
                    if stride is None:
                        stride = tuple(t.contiguous().stride())
                        e[4] = stride
                    hv = self._view(host, o, nb, t.dtype, shape, stride)
                    hv.copy_(t.data)
                    t.data = hv
                self.entries[bi] = [tuple(e) for e in lay]
                self.host[bi] = host
                self.sig[bi] = tuple(
                    (nb, str(t.dtype), shape, stride) for (t, o, nb, shape, stride) in self.entries[bi]
                )
                self.pinned_bytes += host.numel()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.where = "host"
        self.t_pin_s = time.time() - t0
        _STATS["lm_pinned_gib"] = round(self.pinned_bytes / 2**30, 2)

    def to_host_views(self, which=None):
        with torch.inference_mode(mode=False), torch.no_grad():
            for bi in range(self.n) if which is None else which:
                for t, o, nb, shape, stride in self.entries[bi]:
                    if t.data.device.type != "cpu" or t.data.data_ptr() != self.host[bi].data_ptr() + o:
                        t.data = self._view(self.host[bi], o, nb, t.dtype, shape, stride)
        self.where = "host"

    def reload_to_device(self):
        """Copy all blocks back to the GPU, keeping the pinned copies."""
        self.unhook()
        self.to_host_views()
        with torch.inference_mode(mode=False), torch.no_grad():
            self.blocks.to(self.dev, non_blocking=True)
            torch.cuda.synchronize()
        self.where = "cuda"

    def offload(self):
        self.to_host_views()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def _slots_for(self, sig, nbytes):
        sl = self.slots.get(sig)
        if sl is None:
            with torch.inference_mode(mode=False), torch.no_grad():
                sl = [torch.empty(nbytes, dtype=torch.uint8, device=self.dev) for _ in range(self.NSLOT)]
            # Wait before copying, since new slots have no `slot_done` event and torch.empty can
            # queue a fill in deterministic mode.
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.dev))
            self.slots[sig] = sl
        return sl

    def begin_pass(self):
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=self.dev)
        self.slot_rr.clear()
        self.slot_done.clear()
        self.cur.clear()
        self.ready = [None] * self.n
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.dev))
        self.copy_stream.wait_event(ev)  # Wait until the previous pass has finished reading the slots.
        self._issue(0)

    def _issue(self, k):
        if k >= self.n or self.ready[k] is not None:
            return
        sig, host = self.sig[k], self.host[k]
        slots = self._slots_for(sig, host.numel())
        si = self.slot_rr.get(sig, 0) % self.NSLOT
        self.slot_rr[sig] = self.slot_rr.get(sig, 0) + 1
        prev = self.slot_done.get((sig, si))
        with torch.cuda.stream(self.copy_stream):
            if prev is not None:
                self.copy_stream.wait_event(prev)  # Wait until the slot's previous block has run.
            slots[si].copy_(host, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        self.ready[k] = (ev, si)
        _STATS["lm_streamed_blocks"] += 1
        _STATS["lm_stream_h2d_bytes"] = int(_STATS.get("lm_stream_h2d_bytes", 0)) + int(host.numel())

    def pre(self, k):
        if k == 0 and self.ready[0] is None:  # Start a pass if the LM is called directly.
            self.begin_pass()
        self._issue(k)
        ev, si = self.ready[k]
        torch.cuda.current_stream(self.dev).wait_event(ev)
        flat = self.slots[self.sig[k]][si]
        with torch.inference_mode(mode=False), torch.no_grad():
            for t, o, nb, shape, stride in self.entries[k]:
                t.data = self._view(flat, o, nb, t.dtype, shape, stride)
        self.cur[k] = si
        self._issue(k + 1)  # Prefetch the next block while block k computes.

    def post(self, k):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.dev))
        self.slot_done[(self.sig[k], self.cur[k])] = ev
        self.ready[k] = None
        self.to_host_views((k,))

    def hook(self):
        if self.hooks:
            return
        hs = []
        for k, blk in enumerate(self.blocks):
            hs.append(blk.register_forward_pre_hook(lambda m, a, _k=k: self.pre(_k)))
            hs.append(blk.register_forward_hook(lambda m, a, o, _k=k: self.post(_k)))
        self.hooks = hs

    def unhook(self):
        for h in self.hooks or []:
            h.remove()
        self.hooks = None


def _install_esmc_offload(model, min_tok: int, engine: str = "pinned"):
    """Stream LM blocks from host memory for inputs of at least `min_tok` tokens."""
    engine = (engine or "pinned").strip().lower()
    if engine not in X4_ENGINES:
        raise ValueError(f"x4 engine {engine!r}: expected one of {X4_ENGINES}")
    _X4_STATE["engine"] = engine
    _STATS["esmc_stream_engine"] = engine
    if engine == "legacy":
        return _install_esmc_offload_legacy(model, min_tok)
    MODcls = type(model)
    if "esmc_clhs" in _ORIG:
        return
    orig = MODcls._compute_lm_hidden_states
    _ORIG["esmc_clhs"] = orig

    def _blocks(lm):
        bl = getattr(getattr(lm, "transformer", None), "blocks", None)
        return bl if isinstance(bl, torch.nn.ModuleList) and len(bl) > 0 else None

    def clhs(self, input_ids, *a, **k):
        lm = self._esmc
        if lm is None:
            return orig(self, input_ids, *a, **k)
        dev = input_ids.device
        ntok = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else 0
        blocks = _blocks(lm)
        st = _X4_STATE["streamer"] = getattr(lm, "_ef2xl_streamer", None)
        if ntok < min_tok or blocks is None or dev.type != "cuda":
            if st is not None and st.where != "cuda":
                t0 = time.time()
                st.reload_to_device()
                _STATS["esmc_reload_events"] += 1
                _log(f"language model moved back to the GPU from pinned host memory ({time.time() - t0:.1f}s)")
            return orig(self, input_ids, *a, **k)
        if st is None:
            st = _PinnedBlockStreamer(lm, blocks, dev)
            try:
                st.pin()
            except KeyboardInterrupt:  # Pinning may have moved some blocks to host, so restore them to the GPU.
                with torch.inference_mode(mode=False), torch.no_grad():
                    blocks.to(dev)
                raise
            except RuntimeError as e:  # Fall back to pageable streaming if pinned memory is unavailable.
                _log(
                    f"x4: page-locked host memory is unavailable ({e!r}), falling back to streaming the language "
                    "model blocks from pageable host memory without prefetch"
                )
                _STATS["esmc_stream_engine"] = "pageable(pin_refused)"
                _STATS["esmc_pin_refused"] = repr(e)[:200]
                MODcls._compute_lm_hidden_states = _ORIG.pop("esmc_clhs")
                _install_esmc_offload_legacy(self, min_tok)
                return MODcls._compute_lm_hidden_states(self, input_ids, *a, **k)
            _X4_STATE["streamer"] = lm._ef2xl_streamer = st
            _log(
                f"language model blocks moved to pinned host memory ({ntok} tokens, {st.n} blocks, "
                f"{st.pinned_bytes / 2**30:.2f} GiB pinned in {st.t_pin_s:.1f}s)"
            )
        elif st.where == "cuda":
            t0 = time.time()
            st.offload()
            _log(f"language model blocks moved back to pinned host memory ({time.time() - t0:.2f}s)")
        st.hook()
        t0 = time.time()
        h2d0 = int(_STATS.get("lm_stream_h2d_bytes", 0))
        try:
            st.begin_pass()
            out = orig(self, input_ids, *a, **k)
            torch.cuda.synchronize()
        finally:
            st.to_host_views()
            torch.cuda.empty_cache()  # Release the pass's cached memory before the trunk allocates.
        dt = time.time() - t0
        gb = (int(_STATS.get("lm_stream_h2d_bytes", 0)) - h2d0) / 1e9
        _STATS["esmc_offload_events"] += 1
        _STATS["lm_streamed_passes"] += 1
        _STATS["lm_stream_last_s"] = round(dt, 3)
        _STATS["lm_stream_last_gbps"] = round(gb / dt, 1) if dt > 0 else None
        _log(
            f"language model blocks streamed from pinned host memory with prefetch ({ntok} tokens, {st.n} blocks, "
            f"{gb:.2f} GB host to device in {dt:.2f}s, {gb / max(dt, 1e-9):.1f} GB/s)"
        )
        return out

    MODcls._compute_lm_hidden_states = clhs


def apply(
    model=None,
    *,
    loopfree=False,
    free="",
    cond="",
    esmc_offload=False,
    esmc_min_tok=0,
    rows_target=262144,
    probe=0,
    own=False,
    lmpair=False,
    relpos=False,
    distocpu=False,
    initlean=False,
    esmc_stream=None,
):
    """Install the requested optimizations, mostly as class patches, and return a summary."""
    CMN, MOD = _mods()
    if model is not None:
        model_ref["m"] = model
    _CFG["rows_target"] = int(rows_target)
    _CFG["probe"] = int(probe)
    _CFG["free"] = set(x for x in str(free).replace("+", ",").split(",") if x)
    _CFG["cond"] = cond or ""
    _CFG["esmc_min_tok"] = int(esmc_min_tok)
    _CFG["loopfree"] = bool(loopfree)
    _CFG["own"] = bool(own)
    _CFG["lmpair"] = bool(lmpair)
    _CFG["relpos"] = bool(relpos)
    _CFG["initlean"] = bool(initlean)
    led = {
        "version": __version__,
        "loopfree": bool(loopfree),
        "free": sorted(_CFG["free"]),
        "cond": _CFG["cond"],
        "esmc_offload": bool(esmc_offload),
        "esmc_min_tok": int(esmc_min_tok),
        "esmc_stream": _x4_engine(esmc_stream),
        "rows_target": _CFG["rows_target"],
        "probe": _CFG["probe"],
        "own": bool(own),
        "lmpair": bool(lmpair),
        "relpos": bool(relpos),
        "distocpu": bool(distocpu),
        "initlean": bool(initlean),
        "patch_shas": {},
    }
    if (own or loopfree) and "ft" not in _ORIG and own:
        led["patch_shas"]["FoldingTrunk.forward"] = _patch_method(
            CMN.FoldingTrunk, "forward", _FT_EDITS, "ft", extra_globals={"_ef2xl_owned_block": _owned_block}
        )
    if lmpair and "lms" not in _ORIG:
        led["patch_shas"]["LanguageModelShim.forward"] = _patch_method(
            CMN.LanguageModelShim, "forward", _LMS_EDITS, "lms", extra_globals={"_ef2xl_s2p": _s2p_xl}
        )
    if relpos and "relpos_forward" not in _ORIG:
        _ORIG["relpos_forward"] = CMN.ResIdxAsymIdSymIdEntityIdEncoding.forward
        CMN.ResIdxAsymIdSymIdEntityIdEncoding.forward = _relpos_xl
    if distocpu:
        if model is None:
            raise ValueError("distocpu needs the model instance")
        _install_disto_cpu(model)
    if initlean and "init_pair_state" not in _ORIG:
        _ORIG["init_pair_state"] = MOD.ESMFold2Model._init_pair_state
        MOD.ESMFold2Model._init_pair_state = _init_pair_state_xl
    if (loopfree or own) and "loop" not in _ORIG:
        led["patch_shas"]["_run_one_loop"] = _patch_method(MOD.ESMFold2Model, "_run_one_loop", _LOOP_EDITS, "loop")
        _APPLIED["loopfree"] = True
    if (_CFG["free"] & {"z", "relpos"}) and "conf" not in _ORIG:
        led["patch_shas"]["ConfidenceHead.forward"] = _patch_method(MOD.ConfidenceHead, "forward", _CONF_EDITS, "conf")
        _APPLIED["free"] = True
    if _CFG["cond"] and "cond" not in _ORIG:
        led["patch_shas"]["DiffusionConditioning.forward"] = _patch_method(
            CMN.DiffusionConditioning, "forward", _COND_EDITS, "cond", extra_globals={"_ef2xl_cond_pair": _cond_pair_xl}
        )
        _ORIG["cond_hook"] = getattr(CMN.DiffusionConditioning, PAIR_PATH_HOOK, None)
        setattr(CMN.DiffusionConditioning, PAIR_PATH_HOOK, _cond_pair_hook)
        _APPLIED["cond"] = True
    if esmc_offload:
        if model is None:
            raise ValueError("esmc_offload needs the model instance")
        _install_esmc_offload(model, int(esmc_min_tok), engine=_x4_engine(esmc_stream))
        _APPLIED["esmc_offload"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log("applied " + json.dumps(led, sort_keys=True))
    return led


def unapply():
    """Restore the original methods and return pinned LM blocks to the GPU."""
    CMN, MOD = _mods()
    if "loop" in _ORIG:
        MOD.ESMFold2Model._run_one_loop = _ORIG.pop("loop")
    if "conf" in _ORIG:
        MOD.ConfidenceHead.forward = _ORIG.pop("conf")
    if "cond" in _ORIG:
        CMN.DiffusionConditioning.forward = _ORIG.pop("cond")
    if "cond_hook" in _ORIG:
        prev = _ORIG.pop("cond_hook")
        if prev is None:
            try:
                delattr(CMN.DiffusionConditioning, PAIR_PATH_HOOK)
            except AttributeError:
                pass
        else:
            setattr(CMN.DiffusionConditioning, PAIR_PATH_HOOK, prev)
    if "esmc_clhs" in _ORIG:
        MOD.ESMFold2Model._compute_lm_hidden_states = _ORIG.pop("esmc_clhs")
    st = _X4_STATE.get("streamer")
    if st is not None:
        try:
            if st.where != "cuda":
                st.reload_to_device()
            st.unhook()
        except Exception as e:  # noqa: BLE001
            _log(f"x4 unapply: reload failed ({e!r})")
        _X4_STATE["streamer"] = None
    if "ft" in _ORIG:
        CMN.FoldingTrunk.forward = _ORIG.pop("ft")
    if "lms" in _ORIG:
        CMN.LanguageModelShim.forward = _ORIG.pop("lms")
    if "relpos_forward" in _ORIG:
        CMN.ResIdxAsymIdSymIdEntityIdEncoding.forward = _ORIG.pop("relpos_forward")
    if "init_pair_state" in _ORIG:
        MOD.ESMFold2Model._init_pair_state = _ORIG.pop("init_pair_state")
    if model_ref.get("m") is not None and getattr(model_ref["m"], "_ef2xl_disto_hook", None) is not None:
        model_ref["m"]._ef2xl_disto_hook.remove()
        model_ref["m"]._ef2xl_disto_hook = None
    _APPLIED.clear()
    _CFG["free"] = set()
    _CFG["cond"] = ""
    _CFG["loopfree"] = False
    _CFG["own"] = False
    _CFG["lmpair"] = False
    _CFG["relpos"] = False
    _CFG["initlean"] = False
    _log("optimizations disabled (original functions restored)")


def stats():
    return dict(_STATS)


if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    atexit.register(lambda: _log("stats " + json.dumps(_STATS, sort_keys=True)))
