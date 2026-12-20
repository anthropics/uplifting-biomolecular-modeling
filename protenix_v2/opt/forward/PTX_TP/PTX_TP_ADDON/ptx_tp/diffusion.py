# Portions derived from Protenix v2.0.0 (https://github.com/bytedance/Protenix), Copyright 2024 ByteDance and/or its affiliates,
# used under the Apache License, Version 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): splits diffusion
# conditioning and sampling across several GPUs.
"""Tensor-parallel diffusion conditioning and sampling for Protenix v2.

The pair representation pair_z is row-sharded across ranks. Coordinates and the token activations
between blocks are replicated. Below PTX_TP_DIFF_REPLICATE_BELOW tokens, sampling runs fully
replicated. The sampling loop mirrors upstream's generator.sample_diffusion.

Settings that affect numerical results include:
    PTX_TP_SDPA_QPAD=1
        row-split SDPA: zero-pad this rank's query/bias rows to layout.Rmax so all ranks call SDPA
        with the same s_q (the SDPA kernel configuration can depend on s_q when it is small, e.g.
        bf16 cuDNN at s_q <= 256).
    PTX_TP_F2_GATHER_BELOW=3841
        In fp32 only, below this N, upstream's code computes the atom-pair cache p_lm from a
        temporarily gathered pair_z. Set to 0 to use _band_gather whenever sampling is sharded.
        The two match bitwise in bf16 but not in fp32, where the result of the GEMM from c_z to 16
        channels depends on the row count.
"""

import contextlib
import math
import os
from typing import Any, Dict, Optional

import torch
import torch.distributed as tdist
import torch.nn.functional as F

import ptx_tp
from . import dist as D
from .relp import get_relp_rows

try:  # Row-block accessors that take local row indices.
    from .dist import zrows, zwrite
except ImportError:  # pragma: no cover

    def zrows(z, i0, i1):
        return z[i0:i1]

    def zwrite(z, i0, i1, x):
        if x.data_ptr() != z[i0:i1].data_ptr():
            z[i0:i1].copy_(x)


from protenix.model.generator import sample_diffusion as _stock_sample_diffusion
from protenix.model.modules.primitives import _attention, rearrange_qk_to_dense_trunk
from protenix.model.utils import expand_at_dim, flatten_final_dims, permute_final_dims
from protenix.utils.torch_utils import autocasting_disable_decorator

__all__ = [
    "tp_prepare_cache",
    "tp_atom_prepare_cache",
    "TPDiffusion",
    "tp_diffusion_transformer",
    "tp_sample_diffusion",
    "tp_sampling_loop",
    "sync_rng_from_rank0",
    "set_sdpa_backends",
    "apply_bias_chunk_lever",
    "remove_bias_chunk_lever",
    "apply_sdpa_backend_from_env",
    "report",
]


def _env_int(name, default):
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


def _env_float(name, default):
    v = os.environ.get(name, "").strip()
    return float(v) if v else default


def _cfg():
    return dict(
        replicate_below=_env_int("PTX_TP_DIFF_REPLICATE_BELOW", 3841),
        diffcache_gb=_env_float("PTX_TP_DIFFCACHE_GB", 8.0),
        rowlin=_env_int("PTX_TP_DIFF_ROWLIN", 0),
        attn_mode=(os.environ.get("PTX_TP_DIFF_ATTN", "rowsplit").strip() or "rowsplit"),
        prep_chunk=_env_int("PTX_TP_PREP_CHUNK", 128),
        bias_chunk=_env_int("PTX_TP_BIAS_CHUNK", 128),
        band_chunk=_env_int("PTX_TP_BAND_CHUNK", 256),
        rng_sync=_env_int("PTX_TP_RNG_SYNC", 1),
        debug=int(ptx_tp.det_recipe()),
        stock_loop=_env_int("PTX_TP_STOCK_LOOP", 0),
    )


_REPORT: Dict[str, Any] = {"buffers": {}, "modes": {}, "notes": []}


def _world():
    if tdist.is_available() and tdist.is_initialized():
        return tdist.get_world_size(), tdist.get_rank()
    return 1, 0


def _owner_of_rows(layout, idx: torch.Tensor) -> torch.Tensor:
    """Return the rank that owns each global row index."""
    starts = torch.tensor([q0 for (q0, q1) in layout.bounds], dtype=torch.long, device=idx.device)
    return (torch.searchsorted(starts, idx.long().contiguous(), right=True) - 1).clamp_(0, layout.P - 1)


def report() -> Dict[str, Any]:
    """Return the recorded buffer sizes, chosen modes and notes."""
    return {k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in _REPORT.items()}


def _reg_buffer(name: str, t: Optional[torch.Tensor]):
    if t is None:
        _REPORT["buffers"].pop(name, None)
        return
    _REPORT["buffers"][name] = dict(bytes=int(t.numel() * t.element_size()), shape=list(t.shape), dtype=str(t.dtype))


def _default_skip_amp(N: int) -> bool:
    # Default to fp32 at every size.
    return True


def _amp_off(skip_amp: bool):
    return torch.autocast(device_type="cuda", enabled=False) if skip_amp else contextlib.nullcontext()


def _cast32(t, skip_amp: bool):
    if skip_amp and torch.is_tensor(t) and torch.is_floating_point(t):
        return t.to(dtype=torch.float32)
    return t


def _prep_chunk_rows(N: int, cfg: Dict[str, Any]) -> int:
    """Return the chunk size from PTX_XL_PREP_CHUNK if set, else PTX_TP_PREP_CHUNK."""
    p = os.environ.get("PTX_XL_PREP_CHUNK", "0").strip().lower()
    if p not in ("", "0", "off"):
        if p == "auto":
            budget = int(os.environ.get("PTX_XL_PREP_CHUNK_BUDGET_MB", "4096")) * 2**20
            per_row = N * (512 * 4 * 2 + 256 * 4 * 2 + 512 * 4 * 2 + 139 * 4)
            return max(1, int(budget // max(per_row, 1)))
        s, mult = p, 1
        if s.endswith("k"):
            mult, s = 1024, s[:-1]
        elif s.endswith("m"):
            mult, s = 1024 * 1024, s[:-1]
        return max(1, int(float(s) * mult))
    return max(1, int(cfg["prep_chunk"]))


def _gather_token_rows(x_I: torch.Tensor, layout: "D.Layout") -> torch.Tensor:
    """All-gather token rows [..., R, X] into [..., N, X]."""
    if layout.P == 1 or layout.replicated:
        return x_I
    xt = x_I.movedim(-2, 0).contiguous()  # [R, ..., X]
    full = D.all_gather_rows(xt, layout)  # [N, ..., X]
    return full.movedim(0, -2).contiguous()


def tp_prepare_cache(
    cond_mod,
    input_feature_dict: Dict[str, Any],
    z_trunk_shard: torch.Tensor,
    layout: "D.Layout",
    *,
    skip_amp: Optional[bool] = None,
    inplace_safe: bool = False,
    chunk_rows: Optional[int] = None,
) -> torch.Tensor:
    """Compute this rank's rows of DiffusionConditioning.prepare_cache (diffusion.py 85-105).

    Returns the pair_z shard [R, N, c_z], in fp32 when skip_amp is set.
    """
    cfg = _cfg()
    N = layout.N
    if skip_amp is None:
        skip_amp = _default_skip_amp(N)
        _REPORT["notes"].append(f"tp_prepare_cache: skip_amp not given, using the Protenix default ({skip_amp})")
    r_max, s_max = cond_mod.relpe.r_max, cond_mod.relpe.s_max
    if layout.replicated:
        relp = input_feature_dict.get("relp", None) if isinstance(input_feature_dict, dict) else None
        if relp is None or not (torch.is_tensor(relp) or hasattr(relp, "rows")):
            relp = get_relp_rows(input_feature_dict, 0, N, r_max, s_max)
        with _amp_off(skip_amp):
            out = cond_mod.prepare_cache(_cast32(relp, skip_amp), _cast32(z_trunk_shard, skip_amp), inplace_safe)
        _reg_buffer("pair_z(full,replicated)", out)
        return out
    rows = int(chunk_rows) if chunk_rows else _prep_chunk_rows(N, cfg)
    _REPORT["modes"]["prep_chunk_rows"] = rows
    r0, R = layout.r0, layout.R
    out = None
    with _amp_off(skip_amp):
        for c0, c1 in layout.chunks(rows):
            zc = _cast32(zrows(z_trunk_shard, c0 - r0, c1 - r0), skip_amp)
            rel = get_relp_rows(input_feature_dict, c0, c1, r_max, s_max)
            if rel.device != zc.device:
                rel = rel.to(zc.device)
            pz = torch.cat([zc, cond_mod.relpe(rel)], dim=-1)  # [C, N, 2*c_z]
            del rel
            pz = cond_mod.linear_no_bias_z(cond_mod.layernorm_z(pz))
            pz = pz + cond_mod.transition_z1(pz)
            pz = pz + cond_mod.transition_z2(pz)
            if out is None:
                out = torch.empty((R, N, pz.shape[-1]), dtype=pz.dtype, device=pz.device)
            zwrite(out, c0 - r0, c1 - r0, pz)
            del pz
    if out is None:  # this rank owns no rows
        if skip_amp:
            dt = torch.float32
        elif z_trunk_shard.is_cuda and torch.is_autocast_enabled():
            dt = torch.get_autocast_gpu_dtype()
        else:
            dt = z_trunk_shard.dtype
        out = torch.empty((0, N, cond_mod.c_z), dtype=dt, device=z_trunk_shard.device)
    _reg_buffer("pair_z_shard", out)
    return out


def _atom_feature_kwargs(input_feature_dict: Dict[str, Any]) -> Dict[str, Any]:
    return dict(
        ref_pos=input_feature_dict["ref_pos"],
        ref_charge=input_feature_dict["ref_charge"],
        ref_mask=input_feature_dict["ref_mask"],
        ref_element=input_feature_dict["ref_element"],
        ref_atom_name_chars=input_feature_dict["ref_atom_name_chars"],
        atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
        d_lm=input_feature_dict["d_lm"],
        v_lm=input_feature_dict["v_lm"],
        pad_info=input_feature_dict["pad_info"],
    )


def _z_to_atompair_rows(enc, pair_z_shard: torch.Tensor, layout: "D.Layout", chunk: int) -> torch.Tensor:
    """Compute this rank's rows of the atom-pair z projection, as in transformer.py 811.

    Returns [R, N, c_atompair].
    """
    r0, R, N = layout.r0, layout.R, layout.N
    out = None
    for c0, c1 in layout.chunks(chunk):
        zt = enc.linear_no_bias_z(enc.layernorm_z(zrows(pair_z_shard, c0 - r0, c1 - r0)))
        if out is None:
            out = torch.empty((R, N, zt.shape[-1]), dtype=zt.dtype, device=zt.device)
        out[c0 - r0 : c1 - r0].copy_(zt)
        del zt
    if out is None:
        probe = enc.linear_no_bias_z(enc.layernorm_z(pair_z_shard.new_zeros((1, 1, enc.c_z))))
        out = torch.empty((0, N, enc.c_atompair), dtype=probe.dtype, device=pair_z_shard.device)
    return out


def _band_gather(
    enc,
    pair_z_shard: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    layout: "D.Layout",
    bias_chunk: int,
    band_chunk: int,
) -> torch.Tensor:
    """Build the token-pair term of p_lm from a row-sharded pair_z.

    Follows AtomAttentionEncoder.prepare_cache (transformer.py 819-830 + primitives.py 882-956).
    Each entry is copied from the rank that owns its token row. Returns [n_trunks, n_queries,
    n_keys, c_atompair].
    """
    nq, nk = enc.n_queries, enc.n_keys
    idx_q, idx_k, _ = rearrange_qk_to_dense_trunk(
        atom_to_token_idx, atom_to_token_idx, dim_q=-1, dim_k=-1, n_queries=nq, n_keys=nk, compute_mask=False
    )
    idx_q = idx_q.long()  # [n_tr, nq]. Padded slots index token 0, as upstream does.
    idx_k = idx_k.long()
    assert idx_q.dim() == 2, "band-gather requires an unbatched atom_to_token_idx of shape [N_atom]"
    n_tr = idx_q.shape[0]
    zt = _z_to_atompair_rows(enc, pair_z_shard, layout, bias_chunk)  # [R, N, c]
    c = zt.shape[-1]
    r0, r1, R, P = layout.r0, layout.r1, layout.R, layout.P
    owner = _owner_of_rows(layout, idx_q)  # [n_tr, nq]
    mine = (idx_q >= r0) & (idx_q < r1)
    loc = (idx_q - r0).clamp(min=0, max=max(R - 1, 0))
    out = torch.empty((n_tr, nq, nk, c), dtype=zt.dtype, device=zt.device)
    G = max(1, int(band_chunk))
    single = (P == 1) or layout.replicated or not (tdist.is_available() and tdist.is_initialized())
    for t0 in range(0, n_tr, G):
        t1 = min(n_tr, t0 + G)
        g = t1 - t0
        if R > 0:
            yl = zt[loc[t0:t1, :, None].expand(-1, -1, nk), idx_k[t0:t1, None, :].expand(-1, nq, -1), :]
            yl = yl.masked_fill(~mine[t0:t1, :, None, None], 0)
        else:
            yl = torch.zeros((g, nq, nk, c), dtype=zt.dtype, device=zt.device)
        if single:
            out[t0:t1] = yl
            continue
        yl = yl.contiguous()
        Y = torch.empty((P,) + tuple(yl.shape), dtype=yl.dtype, device=yl.device)
        tdist.all_gather_into_tensor(Y, yl)
        sel = owner[t0:t1][None, :, :, None, None].expand(1, g, nq, nk, c)
        out[t0:t1] = torch.gather(Y, 0, sel).squeeze(0)
        del Y, yl, sel
    return out


def tp_atom_prepare_cache(
    enc,
    input_feature_dict: Dict[str, Any],
    pair_z_shard: torch.Tensor,
    layout: "D.Layout",
    *,
    skip_amp: Optional[bool] = None,
):
    """Compute (p_lm, c_l) from a row-sharded pair_z.

    Follows AtomAttentionEncoder.prepare_cache(..., r_l=True, z=pair_z) (transformer.py 728-831).
    Both outputs are replicated.
    """
    cfg = _cfg()
    if skip_amp is None:
        skip_amp = _default_skip_amp(layout.N)
    dec = autocasting_disable_decorator(skip_amp)
    kw = _atom_feature_kwargs(input_feature_dict)
    gather_below = _env_int("PTX_TP_F2_GATHER_BELOW", 3841)
    if layout.replicated:
        p_lm, c_l = dec(enc.prepare_cache)(**kw, r_l=True, z=pair_z_shard, inplace_safe=False)
    elif skip_amp and layout.N < gather_below:
        # The fp32 linear layer from c_z to c_atompair is not bitwise stable across row blocks, so
        # gather the full pair_z.
        full = D.all_gather_rows(pair_z_shard.contiguous(), layout)
        p_lm, c_l = dec(enc.prepare_cache)(**kw, r_l=True, z=full, inplace_safe=False)
        del full
        _REPORT["modes"]["atom_prepare_cache"] = "gather-once(stock statement)"
    else:
        p_base, c_l = dec(enc.prepare_cache)(**kw, r_l=None, z=None, inplace_safe=False)
        with _amp_off(skip_amp):
            y = _band_gather(
                enc,
                _cast32(pair_z_shard, skip_amp),
                input_feature_dict["atom_to_token_idx"],
                layout,
                cfg["bias_chunk"],
                cfg["band_chunk"],
            )
            p_lm = p_base.unsqueeze(dim=-5) + y  # [1, n_trunks, n_queries, n_keys, c_atompair]
        del y
    _reg_buffer("p_lm", p_lm)
    _reg_buffer("c_l", c_l)
    return p_lm, c_l


class TPDiffusion:
    """Hold state for a tensor-parallel DiffusionModule.forward."""

    def __init__(
        self,
        diffusion_module,
        pair_z_shard: torch.Tensor,
        layout: "D.Layout",
        *,
        skip_amp: bool,
        enable_efficient_fusion: bool,
        rowlin: Optional[int] = None,
        diffcache_gb: Optional[float] = None,
        bias_chunk: Optional[int] = None,
        debug: Optional[int] = None,
        attn_mode: Optional[str] = None,
    ):
        cfg = _cfg()
        self.attn_mode = str(cfg["attn_mode"] if attn_mode is None else attn_mode)
        assert self.attn_mode in ("rowsplit", "replicated"), self.attn_mode
        self.dm = diffusion_module
        self.layout = layout
        self.skip_amp = bool(skip_amp)
        self.fusion = bool(enable_efficient_fusion)
        self.rowlin = int(cfg["rowlin"] if rowlin is None else rowlin)
        self.bias_chunk = int(cfg["bias_chunk"] if bias_chunk is None else bias_chunk)
        self.debug = int(cfg["debug"] if debug is None else debug)
        # Upcast to fp32 when skip_amp, as upstream's autocast decorator does.
        self.pair_z = _cast32(pair_z_shard, self.skip_amp)
        dt = self.dm.diffusion_transformer
        self.blocks = dt.blocks
        self.n_blocks = len(self.blocks)
        self.H = dt.n_heads
        self._bias_cache = [None] * self.n_blocks
        self._zn = None
        self._step = 0
        R, N = layout.R, layout.N
        budget = float(cfg["diffcache_gb"] if diffcache_gb is None else diffcache_gb) * 2**30
        # conv/linear output dtype under autocast
        bias_elt = 4 if (self.skip_amp or not torch.cuda.is_available()) else 2
        bias_bytes = self.n_blocks * self.H * layout.Rmax * N * bias_elt
        zn_bytes = self.dm.c_z * layout.Rmax * N * 4
        if bias_bytes <= budget:
            self.mode = "bias-cache"
        elif self.fusion and zn_bytes <= budget:
            self.mode = "zn-cache"
        else:
            self.mode = "stream"
        _REPORT["modes"]["transformer"] = dict(
            mode=self.mode,
            rowlin=self.rowlin,
            attn_mode=self.attn_mode,
            fusion=self.fusion,
            skip_amp=self.skip_amp,
            bias_cache_bytes=bias_bytes if self.mode == "bias-cache" else 0,
            zn_cache_bytes=zn_bytes if self.mode == "zn-cache" else 0,
            R=R,
            N=N,
            P=layout.P,
            bias_chunk=self.bias_chunk,
        )
        _reg_buffer("pair_z_shard(sampling)", self.pair_z)

    def _zn_rows(self, i0: int, i1: int) -> torch.Tensor:
        """Return normalized pair_z local rows as [1, c_z, i1-i0, N], as in diffusion.py 465-467."""
        if self._zn is not None:
            return self._zn[:, :, i0:i1, :]
        zc = zrows(self.pair_z, i0, i1).unsqueeze(0)  # [1, i1-i0, N, c_z]
        z = self.dm.normalize(zc.to(dtype=torch.float32))
        return permute_final_dims(z, [2, 0, 1]).contiguous()

    def _build_zn_cache(self):
        lay = self.layout
        pieces = [self._zn_rows(c0 - lay.r0, c1 - lay.r0) for (c0, c1) in lay.chunks(self.bias_chunk)]
        if pieces:
            zn = torch.cat(pieces, dim=-2) if len(pieces) > 1 else pieces[0]
        else:
            zn = torch.empty((1, self.dm.c_z, 0, lay.N), dtype=torch.float32, device=self.pair_z.device)
        self._zn = zn
        _reg_buffer("zn_cache[1,c_z,R,N]", zn)

    def bias_rows(self, b: int) -> torch.Tensor:
        """Return block b's pair bias [1, H, R, N] for local query rows.

        Follows AttentionPairBias.standard_multihead_attention.
        """
        if self._bias_cache[b] is not None:
            return self._bias_cache[b]
        lay = self.layout
        apb = self.blocks[b].attention_pair_bias
        pieces = []
        if self.fusion:
            weight = (apb.linear_nobias_z.weight * apb.layernorm_z.weight[None, :])[:, :, None, None]
        for c0, c1 in lay.chunks(self.bias_chunk):
            i0, i1 = c0 - lay.r0, c1 - lay.r0
            if self.fusion:
                bias = F.conv2d(self._zn_rows(i0, i1), weight)  # [1, H, i1-i0, N]
            else:
                zc = zrows(self.pair_z, i0, i1).unsqueeze(0).to(dtype=torch.float32)
                bias = apb.linear_nobias_z(apb.layernorm_z(zc))  # [1, i1-i0, N, H]
            pieces.append(bias)
        if pieces:
            if self.fusion:
                bias_I = torch.cat(pieces, dim=-2) if len(pieces) > 1 else pieces[0]
            else:
                bcat = torch.cat(pieces, dim=-3) if len(pieces) > 1 else pieces[0]
                bias_I = permute_final_dims(bcat, [2, 0, 1])  # [1, H, R, N] view with upstream's stride pattern.
        else:
            dtp = torch.float32
            if self.pair_z.is_cuda and torch.is_autocast_enabled():
                dtp = torch.get_autocast_gpu_dtype()
            bias_I = torch.empty((1, self.H, 0, lay.N), dtype=dtp, device=self.pair_z.device)
        if self.mode == "bias-cache":
            self._bias_cache[b] = bias_I
            if b == self.n_blocks - 1:
                tot = sum(int(x.numel() * x.element_size()) for x in self._bias_cache if x is not None)
                _REPORT["buffers"]["bias_cache[n_blk][1,H,R,N]"] = dict(
                    bytes=tot, shape=[self.n_blocks] + list(bias_I.shape), dtype=str(bias_I.dtype)
                )
        return bias_I

    # The next three methods run one transformer block, as in transformer.py 257-366 + 40-256.
    def _sdpa_rows(self, att, q_I, k, v, bias_I, inplace_safe, _allow_pad: bool = True):
        """Run attention for this rank's query rows, padding and chunking as needed.

        This calls _attention over query rows with (a) the query-padding guard PTX_TP_SDPA_QPAD=1
        (default): the rank's query rows (and bias rows) are zero-padded to layout.Rmax so that
        EVERY rank issues the SDPA call with the same s_q = Rmax (>= 512 whenever N > 3,840 and P <=
        8) -- SDPA kernel configuration was observed to depend on s_q for s_q <= 256 (bf16, cuDNN);
        and (b) the int32 guard (every launch < 2^31 mask elements).
        """
        Rq, N = q_I.shape[-2], k.shape[-2]
        Rmax = int(self.layout.Rmax)
        if _allow_pad and _env_int("PTX_TP_SDPA_QPAD", 1) and 0 < Rq < Rmax and not self.layout.replicated:
            pad = Rmax - Rq
            q_P = torch.cat([q_I, q_I.new_zeros(q_I.shape[:-2] + (pad, q_I.shape[-1]))], dim=-2)
            if bias_I.is_contiguous():  # Fused bias layout: contiguous [..., H, R, N].
                b_P = torch.cat([bias_I, bias_I.new_zeros(bias_I.shape[:-2] + (pad, bias_I.shape[-1]))], dim=-2)
            else:  # Non-fused bias is a permuted view of [..., R, N, H], so pad in that layout.
                bt = bias_I.transpose(-3, -2).transpose(-2, -1)
                bt = torch.cat([bt.contiguous(), bt.new_zeros(bt.shape[:-3] + (pad,) + tuple(bt.shape[-2:]))], dim=-3)
                b_P = permute_final_dims(bt, [2, 0, 1])
            out = self._sdpa_rows(att, q_P, k, v, b_P, inplace_safe, _allow_pad=False)
            return out[..., :Rq, :]
        if Rq == 0:
            return q_I.new_empty(q_I.shape[:-1] + (v.shape[-1],))
        max_rows = max(1, (2**31 - 1) // max(1, self.H * N))
        if Rq <= max_rows:
            return _attention(
                q=q_I,
                k=k,
                v=v,
                attn_bias=bias_I,
                use_efficient_implementation=att.use_efficient_implementation,
                inplace_safe=inplace_safe,
            )
        if max_rows >= 128:
            max_rows = (max_rows // 128) * 128
        outs = []
        for a0 in range(0, Rq, max_rows):
            a1 = min(Rq, a0 + max_rows)
            outs.append(
                _attention(
                    q=q_I[..., a0:a1, :],
                    k=k,
                    v=v,
                    attn_bias=bias_I[..., a0:a1, :],
                    use_efficient_implementation=att.use_efficient_implementation,
                    inplace_safe=inplace_safe,
                )
            )
        return torch.cat(outs, dim=-2)

    def block_forward(self, b: int, a: torch.Tensor, s: torch.Tensor, inplace_safe: bool = False) -> torch.Tensor:
        lay = self.layout
        r0, r1 = lay.r0, lay.r1
        blk = self.blocks[b]
        apb = blk.attention_pair_bias
        att = apb.attention
        # Apply AdaLN to all rows, as in AttentionPairBias.forward.
        a_ln = apb.layernorm_a(a=a, s=s)
        bias_I = self.bias_rows(b)
        # Biased attention as in Attention.forward, with local query rows in `rowsplit` mode.
        q, k, v = att._prep_qkv(q_x=a_ln, kv_x=a_ln, apply_scale=True)
        if self.attn_mode == "replicated":
            if lay.P == 1 or lay.replicated:
                bias_full = bias_I
            elif self.fusion:  # Make the bias contiguous, like upstream's conv2d output.
                bias_full = (
                    D.all_gather_rows(bias_I.permute(2, 0, 1, 3).contiguous(), lay).permute(1, 2, 0, 3).contiguous()
                )
            else:  # Keep the bias as a permuted view with the same strides as upstream's Linear output.
                g = D.all_gather_rows(bias_I.permute(2, 0, 3, 1).contiguous(), lay)
                bias_full = permute_final_dims(g.permute(1, 0, 2, 3), [2, 0, 1])
            o = _attention(
                q=q,
                k=k,
                v=v,
                attn_bias=bias_full,
                use_efficient_implementation=att.use_efficient_implementation,
                inplace_safe=inplace_safe,
            )
            del q, k, v, bias_full
            o = att._wrap_up(o.transpose(-2, -3), a_ln)
            return self._block_tail(blk, apb, o, a, s, inplace_safe)
        q_I = q[..., r0:r1, :]
        if len(bias_I.shape) != len(q_I.shape):
            bias_I = bias_I.unsqueeze(dim=-3)
        o_I = self._sdpa_rows(att, q_I, k, v, bias_I, inplace_safe)
        del q, k, v, q_I
        o_I = o_I.transpose(-2, -3)
        if self.rowlin:
            o = att._wrap_up(o_I, a_ln[..., r0:r1, :])
            out_I = self._block_tail(blk, apb, o, a[..., r0:r1, :], s[..., r0:r1, :], inplace_safe)
            return _gather_token_rows(out_I, lay)
        # Compute the gate and linear_o over all rows to keep upstream's matmul shapes.
        if att.linear_g is not None:
            g = att.sigmoid(att.linear_g(a_ln))
            g = g.view(g.shape[:-1] + (att.num_heads, -1))
            o_I = o_I * g[..., r0:r1, :, :]
        o_I = flatten_final_dims(o_I, num_dims=2)
        o = _gather_token_rows(o_I, lay)
        del o_I
        o = att.linear_o(o)
        return self._block_tail(blk, apb, o, a, s, inplace_safe)

    @staticmethod
    def _block_tail(blk, apb, o: torch.Tensor, a: torch.Tensor, s: torch.Tensor, inplace_safe: bool) -> torch.Tensor:
        """Apply output gating, residual and transition.

        Follows transformer.py 246-251, 348-353. The in-place form keeps the residual in the
        attention output's dtype under bf16 autocast.
        """
        if inplace_safe:
            o *= torch.sigmoid(apb.linear_a_last(s))
            attn_out = o
            attn_out += a
        else:
            o = torch.sigmoid(apb.linear_a_last(s)) * o
            attn_out = o + a
        ff_out = blk.conditioned_transition_block(a=attn_out, s=s)
        return ff_out + attn_out

    def transformer(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        blocks: Optional[range] = None,
    ) -> torch.Tensor:
        """Run the blocks on replicated `a` and `s`, as in DiffusionTransformer.forward."""
        if self.mode == "zn-cache" and self._zn is None:
            self._build_zn_cache()
        for b in range(self.n_blocks) if blocks is None else blocks:
            a = self.block_forward(b, a, s, inplace_safe=inplace_safe)
        return a

    # The `denoise` method follows upstream's denoiser (diffusion.py 331-600 mirror).
    def denoise(
        self,
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk=None,
        pair_z=None,
        p_lm=None,
        c_l=None,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        use_conditioning: bool = True,
        enable_efficient_fusion: bool = False,
    ):
        """Compute the DiffusionModule.forward output using this state's pair_z shard.

        Takes the same arguments, but pair_z and z_trunk are ignored.
        """
        dm = self.dm
        assert bool(enable_efficient_fusion) == self.fusion, (
            "enable_efficient_fusion does not match the value TPDiffusion was created with"
        )
        assert p_lm is not None and c_l is not None, "TP denoiser requires the (band-gathered) p_lm/c_l cache"
        if self.debug:
            D.allreduce_checksum(x_noisy, f"x_noisy[step {self._step}]")
            D.allreduce_checksum(t_hat_noise_level, f"t_hat[step {self._step}]")
        r_noisy = x_noisy / torch.sqrt(dm.sigma_data**2 + t_hat_noise_level**2)[..., None, None]
        s_single, _ = dm.diffusion_conditioning(
            t_hat_noise_level,
            None,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=None,
            pair_z=self.pair_z,
            inplace_safe=False,
            use_conditioning=use_conditioning,
        )
        s_trunk_e = expand_at_dim(s_trunk, dim=-3, n=1)
        a_token, q_skip, c_skip, p_skip = dm.atom_attention_encoder(
            input_feature_dict["atom_to_token_idx"],
            input_feature_dict["ref_pos"],
            input_feature_dict["ref_charge"],
            input_feature_dict["ref_mask"],
            input_feature_dict["ref_atom_name_chars"],
            input_feature_dict["ref_element"],
            input_feature_dict["d_lm"],
            input_feature_dict["v_lm"],
            input_feature_dict["pad_info"],
            r_l=r_noisy,
            s=s_trunk_e,
            z=self.pair_z,
            p_lm=p_lm,
            c_l=c_l,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        a_token = a_token.to(dtype=torch.float32)
        if inplace_safe:
            a_token += dm.linear_no_bias_s(dm.layernorm_s(s_single))
        else:
            a_token = a_token + dm.linear_no_bias_s(dm.layernorm_s(s_single))
        a_token = self.transformer(
            a_token.to(dtype=torch.float32),
            s_single.to(dtype=torch.float32),
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        a_token = dm.layernorm_a(a_token)
        r_update = dm.atom_attention_decoder(
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            a=a_token,
            q_skip=q_skip,
            c_skip=c_skip,
            p_skip=p_skip,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        s_ratio = (t_hat_noise_level / dm.sigma_data)[..., None, None].to(r_update.dtype)
        x_denoised = (
            1 / (1 + s_ratio**2) * x_noisy
            + t_hat_noise_level[..., None, None] / torch.sqrt(1 + s_ratio**2) * r_update
        ).to(r_update.dtype)
        self._step += 1
        return x_denoised

    __call__ = denoise


def tp_diffusion_transformer(
    diffusion_module,
    a: torch.Tensor,
    s: torch.Tensor,
    pair_z_shard: torch.Tensor,
    layout: "D.Layout",
    *,
    skip_amp: bool,
    enable_efficient_fusion: bool,
    inplace_safe: bool = False,
    blocks: Optional[range] = None,
    **state_kw,
) -> torch.Tensor:
    st = TPDiffusion(
        diffusion_module,
        pair_z_shard,
        layout,
        skip_amp=skip_amp,
        enable_efficient_fusion=enable_efficient_fusion,
        **state_kw,
    )
    return st.transformer(a, s, inplace_safe=inplace_safe, blocks=blocks)


def sync_rng_from_rank0() -> None:
    """Copy rank 0's torch, numpy and Python RNG states to every rank."""
    P, rank = _world()
    if P == 1:
        return
    import random as _random
    import numpy as _np

    state = None
    if rank == 0:
        state = dict(
            torch_cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            numpy=_np.random.get_state(),
            python=_random.getstate(),
        )
    state = D.broadcast_obj(state, src=0)
    if rank != 0:
        torch.set_rng_state(state["torch_cpu"].cpu())
        if state["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda"].cpu())
        _np.random.set_state(state["numpy"])
        _random.setstate(state["python"])


class _DebugDenoiser:
    def __init__(self, dm):
        self.dm = dm
        self.step = 0

    def __call__(self, **kw):
        D.allreduce_checksum(kw["x_noisy"], f"x_noisy[step {self.step}]")
        self.step += 1
        return self.dm(**kw)


_BIAS_LEVER = {}


def apply_bias_chunk_lever(chunk: Optional[int] = None) -> bool:
    """Patch AttentionPairBias to compute the pair bias in row chunks."""
    from protenix.model.modules import transformer as _T

    if _BIAS_LEVER:
        return False
    ch = int(chunk or _cfg()["bias_chunk"])
    _BIAS_LEVER["orig"] = _T.AttentionPairBias.standard_multihead_attention
    _BIAS_LEVER["chunk"] = ch

    def standard_multihead_attention(self, q, kv, z, inplace_safe=False, enable_efficient_fusion=False):
        N_rows = z.shape[-2] if enable_efficient_fusion else z.shape[-3]
        pieces = []
        if enable_efficient_fusion:
            weight = (self.linear_nobias_z.weight * self.layernorm_z.weight[None, :])[:, :, None, None]
            for c0 in range(0, N_rows, ch):
                pieces.append(F.conv2d(z[..., c0 : c0 + ch, :], weight))
            bias = torch.cat(pieces, dim=-2) if len(pieces) > 1 else pieces[0]
        else:
            for c0 in range(0, N_rows, ch):
                pieces.append(self.linear_nobias_z(self.layernorm_z(z[..., c0 : c0 + ch, :, :])))
            bias = torch.cat(pieces, dim=-3) if len(pieces) > 1 else pieces[0]
            bias = permute_final_dims(bias, [2, 0, 1])
        return self.attention(q_x=q, kv_x=kv, attn_bias=bias, inplace_safe=inplace_safe)

    _T.AttentionPairBias.standard_multihead_attention = standard_multihead_attention
    _REPORT["modes"]["bias_chunk_lever"] = ch
    return True


def remove_bias_chunk_lever() -> bool:
    from protenix.model.modules import transformer as _T

    if not _BIAS_LEVER:
        return False
    _T.AttentionPairBias.standard_multihead_attention = _BIAS_LEVER.pop("orig")
    _BIAS_LEVER.pop("chunk", None)
    _REPORT["modes"].pop("bias_chunk_lever", None)
    return True


_SDPA_FLAGS = dict(
    flash="enable_flash_sdp", efficient="enable_mem_efficient_sdp", cudnn="enable_cudnn_sdp", math="enable_math_sdp"
)


def set_sdpa_backends(names) -> Dict[str, bool]:
    """Enable only the listed SDPA backends process-wide, or all if none are given."""
    names = [n.strip().lower() for n in (names or []) if n.strip()]
    for key, fn in _SDPA_FLAGS.items():
        enable = (not names) or (key in names)
        getattr(torch.backends.cuda, fn)(enable)
    return sdpa_backend_state()


def sdpa_backend_state() -> Dict[str, bool]:
    q = dict(
        flash="flash_sdp_enabled",
        efficient="mem_efficient_sdp_enabled",
        cudnn="cudnn_sdp_enabled",
        math="math_sdp_enabled",
    )
    out = {}
    for k, fn in q.items():
        f = getattr(torch.backends.cuda, fn, None)
        out[k] = bool(f()) if callable(f) else None
    return out


def apply_sdpa_backend_from_env() -> Dict[str, bool]:
    spec = os.environ.get("PTX_TP_SDPA_BACKEND", "").strip()
    st = set_sdpa_backends(spec.split(",") if spec else [])
    _REPORT["modes"]["sdpa_backends"] = st
    return st


def tp_sampling_loop(
    denoise_net,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: Optional[torch.Tensor],
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_schedule: torch.Tensor,
    N_sample: int = 1,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    step_scale_eta: float = 1.5,
    diffusion_chunk_size: Optional[int] = None,
    inplace_safe: bool = False,
    attn_chunk_size: Optional[int] = None,
    enable_efficient_fusion: bool = False,
    guidance_configs: Optional[dict] = None,
    sampler_hook=None,
    debug: int = 0,
) -> torch.Tensor:
    """Run the sampling loop.

    Follows generator.sample_diffusion (generator.py 123-288) statement by statement. Training-free
    guidance is unsupported. `sampler_hook` may define init_noise, post_step and post_update.
    """
    from protenix.model.utils import centre_random_augmentation

    if guidance_configs is not None:
        try:
            from protenix.tfg import parse_tfg_config

            if parse_tfg_config(guidance_configs).enable:
                raise NotImplementedError("training-free guidance is not supported by ptx_tp.tp_sampling_loop")
        except ImportError:
            pass
    N_atom = input_feature_dict["atom_to_token_idx"].size(-1)
    batch_shape = s_inputs.shape[:-2]
    device = s_inputs.device
    dtype = s_inputs.dtype
    h_init = getattr(sampler_hook, "init_noise", None) if sampler_hook is not None else None
    h_step = getattr(sampler_hook, "post_step", None) if sampler_hook is not None else None
    h_upd = getattr(sampler_hook, "post_update", None) if sampler_hook is not None else None

    def _chunk_sample_diffusion(chunk_n_sample, inplace_safe):
        x_l = noise_schedule[0] * torch.randn(
            size=(*batch_shape, chunk_n_sample, N_atom, 3), device=device, dtype=dtype
        )
        if h_init is not None:
            x_l = h_init(x_l)
            if debug:
                D.allreduce_checksum(x_l, "hook.init_noise")
        for step_i, (c_tau_last, c_tau) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
            x_l = centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
            gamma = float(gamma0) if c_tau > gamma_min else 0
            t_hat = c_tau_last * (gamma + 1)
            delta_noise_level = torch.sqrt(t_hat**2 - c_tau_last**2)
            x_noisy = x_l + noise_scale_lambda * delta_noise_level * torch.randn(
                size=x_l.shape, device=device, dtype=dtype
            )
            t_hat = t_hat.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, chunk_n_sample).to(dtype)
            x_denoised = denoise_net(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=attn_chunk_size,
                inplace_safe=inplace_safe,
                enable_efficient_fusion=enable_efficient_fusion,
            )
            if h_step is not None:
                x_denoised = h_step(step_i, t_hat, x_noisy, x_denoised)
                if debug:
                    D.allreduce_checksum(x_denoised, f"hook.post_step[{step_i}]")
            delta = (x_noisy - x_denoised) / t_hat[..., None, None]
            dt = c_tau - t_hat
            x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta
            if h_upd is not None:
                x_l = h_upd(step_i, x_l)
                if debug:
                    D.allreduce_checksum(x_l, f"hook.post_update[{step_i}]")
        return x_l

    if diffusion_chunk_size is None:
        x_l = _chunk_sample_diffusion(N_sample, inplace_safe=inplace_safe)
    else:
        x_l = []
        no_chunks = N_sample // diffusion_chunk_size + (N_sample % diffusion_chunk_size != 0)
        for i in range(no_chunks):
            chunk_n_sample = diffusion_chunk_size if i < no_chunks - 1 else N_sample - i * diffusion_chunk_size
            chunk_x_l = _chunk_sample_diffusion(chunk_n_sample, inplace_safe=inplace_safe)
            x_l.append(chunk_x_l)
        x_l = torch.cat(x_l, -3)
    return x_l


def tp_sample_diffusion(
    model,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk_shard: Optional[torch.Tensor],
    pair_z_shard: torch.Tensor,
    layout: "D.Layout",
    N_sample: int,
    N_step: int,
    **kw,
) -> torch.Tensor:
    """Sample as in Protenix.sample_diffusion (protenix.py 314-343) with row-sharded pair_z.

    Returns replicated coordinates [..., N_sample, N_atom, 3].
    """
    cfg = _cfg()
    configs = model.configs
    skip_amp = kw.pop("skip_amp", None)
    if skip_amp is None:
        skip_amp = bool(configs.skip_amp.sample_diffusion)
    inplace_safe = kw.pop("inplace_safe", True)
    noise_schedule = kw.pop("noise_schedule", None)
    force_mode = kw.pop("force_mode", None)
    rowlin = kw.pop("rowlin", None)
    diffcache_gb = kw.pop("diffcache_gb", None)
    sampler_hook = kw.pop("sampler_hook", None)
    attn_mode = kw.pop("attn_mode", None)
    use_stock_loop = kw.pop("use_stock_loop", None)
    if use_stock_loop is None:
        use_stock_loop = bool(cfg["stock_loop"])
    if sampler_hook is not None and use_stock_loop:
        raise ValueError(
            "Sampler hooks are not supported with the original Protenix sampling loop. Set PTX_TP_STOCK_LOOP=0."
        )
    _REPORT["modes"]["sampler_hook"] = None if sampler_hook is None else type(sampler_hook).__name__
    if kw:
        raise TypeError(f"tp_sample_diffusion: unexpected kwargs {sorted(kw)}")
    if noise_schedule is None:
        noise_schedule = model.inference_noise_scheduler(N_step=N_step, device=s_inputs.device, dtype=s_inputs.dtype)
    fusion = bool(getattr(model, "enable_efficient_fusion", configs.enable_efficient_fusion))
    dm = model.diffusion_module
    enc = dm.atom_attention_encoder
    if force_mode is not None:
        mode = force_mode
    elif layout.replicated or layout.P == 1 or layout.N < cfg["replicate_below"]:
        mode = "replicated"
    else:
        mode = "tp"
    if layout.replicated:
        mode = "replicated"
    _REPORT["modes"]["sample_diffusion"] = dict(
        mode=mode, skip_amp=skip_amp, fusion=fusion, N=layout.N, P=layout.P, N_sample=N_sample, N_step=N_step
    )
    if cfg["rng_sync"]:
        sync_rng_from_rank0()
    dec = autocasting_disable_decorator(skip_amp)
    _configs = {
        key: configs.sample_diffusion.get(key)
        for key in ["gamma0", "gamma_min", "noise_scale_lambda", "step_scale_eta"]
    }
    _configs.update(
        {
            "attn_chunk_size": (configs.infer_setting.chunk_size if not model.training else None),
            "diffusion_chunk_size": (configs.infer_setting.sample_diffusion_chunk_size if not model.training else None),
        }
    )
    guidance = (
        configs.sample_diffusion.to_dict().get("guidance") if hasattr(configs.sample_diffusion, "to_dict") else None
    )
    _configs.update({"guidance_configs": guidance})
    if mode == "tp":
        try:
            from protenix.tfg import parse_tfg_config

            if parse_tfg_config(guidance).enable:
                raise NotImplementedError("training-free guidance is not supported by the TP denoiser")
        except ImportError:
            pass

    if mode == "replicated":
        pair_z = (
            pair_z_shard
            if (layout.replicated or layout.P == 1)
            else D.all_gather_rows(pair_z_shard.contiguous(), layout)
        )
        _reg_buffer("pair_z(full,replicated transformer)", pair_z)
        p_lm, c_l = dec(enc.prepare_cache)(
            **_atom_feature_kwargs(input_feature_dict), r_l=True, z=pair_z, inplace_safe=False
        )
        _reg_buffer("p_lm", p_lm)
        _reg_buffer("c_l", c_l)
        denoise_net = _DebugDenoiser(dm) if cfg["debug"] else dm
        pz_arg = pair_z
    else:
        state = TPDiffusion(
            dm,
            pair_z_shard,
            layout,
            skip_amp=skip_amp,
            enable_efficient_fusion=fusion,
            rowlin=rowlin,
            diffcache_gb=diffcache_gb,
            attn_mode=attn_mode,
        )
        p_lm, c_l = tp_atom_prepare_cache(enc, input_feature_dict, pair_z_shard, layout, skip_amp=skip_amp)
        denoise_net = state.denoise
        pz_arg = pair_z_shard

    loop_fn = _stock_sample_diffusion if use_stock_loop else tp_sampling_loop
    loop_kw = {} if use_stock_loop else dict(sampler_hook=sampler_hook, debug=cfg["debug"])
    coords = dec(loop_fn)(
        **loop_kw,
        denoise_net=denoise_net,
        input_feature_dict=input_feature_dict,
        s_inputs=s_inputs,
        s_trunk=s_trunk,
        z_trunk=None,
        pair_z=pz_arg,
        p_lm=p_lm,
        c_l=c_l,
        noise_schedule=noise_schedule,
        N_sample=N_sample,
        inplace_safe=inplace_safe,
        enable_efficient_fusion=fusion,
        **_configs,
    )
    if cfg["debug"]:
        D.allreduce_checksum(coords, "coords")
    return coords
