# Copyright 2026 AlQuraishi Laboratory (original OpenFold3 0.5.0 statements, Apache-2.0)
# OF3 adapter / row-chunked re-implementation by the offload add-on, 2026.
# The pTM-family row-block contraction is delegated to BLOCKREDUCE v0
# (of3o_blockreduce.py, beside this module).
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
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-12): computes
# OpenFold3's confidence scores in blocks of rows, to save memory.
"""Row-chunked, drop-in re-implementation of OpenFold3 0.5.0 inference confidence scoring.

Follows openfold3.core.metrics.aggregate_confidence_ranking.get_confidence_scores, but avoids full
pair-logit temporaries on the compute device and the large atom-pair tensors of upstream
`get_token_frame_atoms` / `compute_has_clash`. The logits may stay on another device, such as pinned
CPU memory.

pTM-family scores can use of3o_blockreduce.RowBlockReducer with OF3's verbatim compute_ptm tail. The
module also has a row-chunked get_token_frame_atoms and repeats the chain_has_frame /
chain_is_ligand / bespoke_iptm bookkeeping (OF3's own rules).

Logits are assumed to be fp32. Outputs aim to be bit-identical to upstream's, except that
gpde_mode="stream" can change the last bits, and chunked cdist can rarely flip has_clash at the
clash thresholds. Bitwise agreement also assumes the following, where b is the bin count.

ATen softmax(dim=-1) / sum(dim=-1) / topk(dim=-1) give per-row results independent of the number of
leading rows (true for the CPU kernels and for the standard CUDA kernels at b=64, M<32768).
"""

from __future__ import annotations

import logging
import math
from functools import partial

import torch

from opt_core.clashes import without_tf32

from openfold3.core.metrics.confidence import get_bin_centers, probs_to_expected_error
from openfold3.core.metrics.rasa import compute_disorder
from openfold3.core.metrics.sample_ranking import compute_has_clash
from openfold3.core.utils.atomize_utils import (
    broadcast_token_feat_to_atoms,
    get_token_atom_index_offset,
)
from openfold3.core.utils.tensor_utils import dict_multimap, tensor_tree_map

try:  # Use of3o_blockreduce if it is on PYTHONPATH.
    from of3o_blockreduce import CHAIN as _BR_CHAIN
    from of3o_blockreduce import FULL as _BR_FULL
    from of3o_blockreduce import PAIR as _BR_PAIR
    from of3o_blockreduce import ChainIndex, RowBlockReducer

    HAVE_BLOCKREDUCE = True
except ImportError:  # pragma: no cover
    HAVE_BLOCKREDUCE = False
    RowBlockReducer = object  # type: ignore[assignment,misc]

# Counts of TM backends used and of native fallbacks.
CENSUS = {"backend_runs": {}, "native_fallback_elements": 0, "auto_resolved": {}, "have_blockreduce": HAVE_BLOCKREDUCE}

logger = logging.getLogger(__name__)

__all__ = [
    "get_confidence_scores_chunked",
    "HAVE_BLOCKREDUCE",
    "valid_frame_mask_chunked",
    "compute_has_clash_chunked",
]
__version__ = "0.2"


def _row_blocks(n: int, rows: int):
    rows = max(1, int(rows))
    for i0 in range(0, n, rows):
        yield i0, min(n, i0 + rows)


def _to_dev(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if t.device == device:
        return t
    return t.to(device=device, non_blocking=True)


def _of3_tm_preamble(n_d: int, device, dtype, bin_min, bin_max, no_bins):
    """Return the token count and bin weights, following the OF3 compute_ptm preamble, verbatim."""
    num_tokens_considered = torch.tensor(n_d, device=device).clamp_min(1).to(dtype)
    clipped = torch.maximum(
        num_tokens_considered, torch.tensor(19.0, device=device, dtype=dtype)
    )
    d0 = 1.24 * (clipped - 15.0).clamp_min(0).pow(1.0 / 3.0) - 1.8
    bin_centers = get_bin_centers(bin_min, bin_max, no_bins, device, dtype)
    bin_weight = 1.0 / (1.0 + (bin_centers / d0) ** 2)
    return num_tokens_considered, bin_weight


def _of3_finish_ptm(tm_num_rows: torch.Tensor, num_tokens_considered, has_frame):
    """Finish pTM from row sums of ptm_ij, as in the OF3 compute_ptm tail (interface=False)."""
    tm_i = tm_num_rows / num_tokens_considered
    tm_i = tm_i.masked_fill(~has_frame, 0.0)
    return tm_i.max(dim=-1).values


class _TMSet:
    """Evaluate one upstream `compute_ptm` invocation over row blocks."""

    def __init__(self, mask_i, asym_id, has_frame, device, dtype, bin_min, bin_max,
                 no_bins, want_ptm, want_iptm):
        mask_i = mask_i.to(device=device, dtype=torch.bool)
        if asym_id is not None:
            asym_id = asym_id[mask_i].to(device=device)
        self.mask, self.mask_cpu = mask_i, mask_i.to("cpu")
        self.m = int(self.mask_cpu.sum())
        self.ntc, self.bin_weight = _of3_tm_preamble(self.m, device, dtype, bin_min,
                                                     bin_max, no_bins)
        self.asym_sel = asym_id
        self.has_frame_sel = has_frame[:, mask_i].bool()
        self.want_ptm, self.want_iptm = want_ptm, want_iptm
        self.tm = self.tmi = None
        self.pos = 0

    def consume(self, blk, i0, i1, eps):
        n_sel = int(self.mask_cpu[i0:i1].sum())
        if n_sel == 0:
            return
        sel = self.mask[i0:i1]
        logits = blk[:, sel, ...]
        logits = logits[..., self.mask, :]
        probs = torch.softmax(logits, dim=-1)
        del logits
        ptm_ij = torch.sum(probs * self.bin_weight, dim=-1)
        del probs
        p0, p1 = self.pos, self.pos + n_sel
        self.pos = p1
        if self.want_iptm:
            asym_id = self.asym_sel
            pair_mask = asym_id[p0:p1].unsqueeze(-1) != asym_id.unsqueeze(-2)
            tm_i = (ptm_ij * pair_mask).sum(dim=-1) / pair_mask.sum(dim=-1).clamp_min(eps)
            if self.tmi is None:
                self.tmi = torch.empty((tm_i.shape[0], self.m), dtype=tm_i.dtype,
                                       device=tm_i.device)
            self.tmi[:, p0:p1] = tm_i
        if self.want_ptm:
            rs = ptm_ij.sum(dim=-1)
            if self.tm is None:
                self.tm = torch.empty((rs.shape[0], self.m), dtype=rs.dtype, device=rs.device)
            self.tm[:, p0:p1] = rs

    def result_ptm(self):
        return _of3_finish_ptm(self.tm, self.ntc, self.has_frame_sel)

    def result_iptm(self):
        tm_i = self.tmi.masked_fill(~self.has_frame_sel, 0.0)
        return tm_i.max(dim=-1).values


class _NativeTM:
    """Compute pTM-family scores for a group of samples, one _TMSet per token subset."""

    def __init__(self, batch, has_frame, device, dtype, bin_kw, want_pair, want_chain):
        mk = dict(device=device, dtype=dtype, **bin_kw)
        token_mask, asym_id = batch["token_mask"], batch["asym_id"]
        self.full = _TMSet(token_mask, asym_id, has_frame, want_ptm=True, want_iptm=True, **mk)
        self.sets = [self.full]
        self.pair_sets, self.chain_sets = {}, []
        token_mask_b = batch["token_mask"].bool()
        if want_pair:
            asym_id_l = batch["asym_id"].long()
            self.unique_chains = torch.unique(asym_id_l).tolist()
            cm = [(asym_id_l == aid) & token_mask_b for aid in self.unique_chains]
            for i in range(len(cm)):
                for j in range(i + 1, len(cm)):
                    s = _TMSet(cm[i] | cm[j], asym_id_l, has_frame, want_ptm=False,
                               want_iptm=True, **mk)
                    self.pair_sets[(i, j)] = s
                    self.sets.append(s)
        if want_chain:
            for aid in batch["asym_id"].unique():
                s = _TMSet(token_mask_b & (batch["asym_id"] == aid), None, has_frame,
                           want_ptm=True, want_iptm=False, **mk)
                self.chain_sets.append(s)
                self.sets.append(s)

    def consume(self, i0, i1, pae_blk, pde_blk, contact_rows, eps):
        for s in self.sets:
            s.consume(pae_blk, i0, i1, eps)

    def finalize(self, num_samples, device, dtype):
        out = {"ptm": self.full.result_ptm(), "iptm": self.full.result_iptm()}
        if self.pair_sets or hasattr(self, "unique_chains"):
            C = len(self.unique_chains)
            cp = torch.zeros((num_samples, C, C), device=device, dtype=dtype)
            for (i, j), s in self.pair_sets.items():
                v = s.result_iptm()
                cp[:, i, j] = v
                cp[:, j, i] = v
            out["chain_pair"] = cp
        out["chain_ptm_list"] = [s.result_ptm() for s in self.chain_sets]
        return out


class _OF3RowBlockReducer(RowBlockReducer):  # type: ignore[misc]
    """Reducer with OF3 bin weights and OF3's verbatim compute_ptm finishing statements."""

    def __init__(self, chains, r0, r1, device, *, of3_bin_kw, dtype=torch.float32, **kw):
        b = (of3_bin_kw["bin_min"], of3_bin_kw["bin_max"], of3_bin_kw["no_bins"])
        super().__init__(chains, r0, r1, device, pae_bins=b, pde_bins=b, **kw)
        self._ntc = {}
        for k, ctx in enumerate(self.ctxs):  # Use OF3's bin weights, which round differently from the base class's.
            ntc, w = _of3_tm_preamble(ctx.N_d, self.device, dtype, *b)
            ctx.w = w
            self._ntc[ctx.N_d] = ntc

    # T: [1, N_d, N_d], upstream's ptm_ij. has_frame: [N_d] bool.
    def _finish_ptm_T(self, T, has_frame):
        num_tokens_considered = self._ntc[T.shape[-1]]
        return _of3_finish_ptm(T.sum(dim=-1), num_tokens_considered, has_frame)

    def _finish_iptm_T(self, T, has_frame, asym):
        asym_id = asym
        pair_mask = asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2)
        tm_i = (T * pair_mask).sum(dim=-1) / pair_mask.sum(dim=-1).clamp_min(self.eps)
        tm_i = tm_i.masked_fill(~has_frame, 0.0)
        return tm_i.max(dim=-1).values


class _BlockreduceTM:
    """Compute pTM-family scores with one RowBlockReducer per sample."""

    def __init__(self, batch, has_frame, device, dtype, bin_kw, finish, eps, sample_ids):
        asym_id = _to_dev(batch["asym_id"], device)
        is_lig = _to_dev(batch["is_ligand"], device).bool()
        n = asym_id.shape[-1]
        self.reducers = []
        for s in sample_ids:
            ch = ChainIndex(asym_id, _to_dev(has_frame[s], device), is_lig)
            self.reducers.append(_OF3RowBlockReducer(
                ch, 0, n, device, of3_bin_kw=bin_kw, dtype=dtype, finish=finish, eps=eps,
                keep_value_rows=False))
        self.n = n
        self.unique_chains = torch.unique(batch["asym_id"].long()).tolist()

    def consume(self, i0, i1, pae_blk, pde_blk, contact_rows, eps):
        c = contact_rows.reshape(-1, *contact_rows.shape[-2:])
        for k, red in enumerate(self.reducers):
            red.consume(i0, i1, pae_blk[k], pde_blk[k], c[min(k, c.shape[0] - 1)])

    def finalize(self, num_samples, device, dtype):
        stats = [red.finalize([(0, self.n)], collect_full=False) for red in self.reducers]
        self.reducers = []
        out = {
            "ptm": torch.cat([st["ptm"] for st in stats]),
            "iptm": torch.cat([st["iptm"] for st in stats]),
            "chain_pair": torch.cat([st["chain_pair_iptm"] for st in stats]).to(dtype),
        }
        C = len(self.unique_chains)
        cptm = torch.cat([st["chain_ptm"] for st in stats]).to(dtype)  # [S', C]
        out["chain_ptm_list"] = [cptm[:, a] for a in range(C)]
        return out


# Bespoke ipTM: the tail of upstream's compute_chain_pair_iptm, verbatim.
def _bespoke_from_chain_pair(batch, chain_pair_iptm, unique_chains, has_frame, device):
    token_mask = _to_dev(batch["token_mask"], device).bool()
    asym_id = _to_dev(batch["asym_id"], device).long()
    is_ligand = _to_dev(batch["is_ligand"], device).bool()
    has_frame = _to_dev(has_frame, device)
    dtype = chain_pair_iptm.dtype
    num_chains = len(unique_chains)
    num_samples = chain_pair_iptm.shape[0]
    chain_masks = [(asym_id == aid) & token_mask for aid in unique_chains]

    has_frame = has_frame.bool()
    chain_has_frame = torch.stack(
        [(chain_mask & has_frame).any(dim=-1) for chain_mask in chain_masks],
        dim=-1,
    )  # [num_samples, num_chains]
    chain_is_ligand = torch.tensor(
        [
            (chain_mask & is_ligand).sum() * 2 >= chain_mask.sum()
            for chain_mask in chain_masks
        ],
        device=device,
    )

    # Mean ipTM over each chain's interfaces, counting chain_pair_iptm[:, a, b] only if chain a has
    # a valid frame, following the OpenFold3 0.5.0 statements.
    chain_mean_iptm = torch.zeros((num_samples, num_chains), device=device, dtype=dtype)
    for i in range(num_chains):
        vals = []
        masks = []
        for j in range(num_chains):
            if j == i:
                continue
            vals.append(chain_pair_iptm[:, i, j])
            masks.append(chain_has_frame[:, i])
            vals.append(chain_pair_iptm[:, j, i])
            masks.append(chain_has_frame[:, j])

        if vals:
            vals_t = torch.stack(vals, dim=-1)
            masks_t = torch.stack(masks, dim=-1).to(dtype)
            denom = masks_t.sum(dim=-1).clamp(min=1)
            chain_mean_iptm[:, i] = (vals_t * masks_t).sum(dim=-1) / denom

    bespoke_iptm = torch.zeros_like(chain_pair_iptm)
    for i in range(num_chains):
        for j in range(num_chains):
            if i == j:
                continue
            if chain_is_ligand[i]:
                bespoke_iptm[:, i, j] = chain_mean_iptm[:, i]
            elif chain_is_ligand[j]:
                bespoke_iptm[:, i, j] = chain_mean_iptm[:, j]
            else:
                bespoke_iptm[:, i, j] = 0.5 * (
                    chain_mean_iptm[:, i] + chain_mean_iptm[:, j]
                )

    chain_pair_iptm_map, bespoke_iptm_map = {}, {}
    for i in range(num_chains):
        for j in range(num_chains):
            if i >= j:
                continue
            key = f"({unique_chains[i]},{unique_chains[j]})"
            chain_pair_iptm_map[key] = chain_pair_iptm[:, i, j]
            bespoke_iptm_map[key] = bespoke_iptm[:, i, j]
    return {"chain_pair_iptm": chain_pair_iptm_map, "bespoke_iptm": bespoke_iptm_map}


# Compute PDE, PAE, contact probabilities, gPDE and TM scores from row blocks of pair logits.
def pair_row_pass(batch, outputs, cc, *, rows, device, pair_output_device, has_frame,
                  tm_backend, tm_finish, gpde_mode, samples_per_pass, want_tm=True):
    pae_logits = outputs.get("pae_logits") if want_tm else None
    pde_logits = outputs["pde_logits"]
    dist_logits = outputs["distogram_logits"]
    n = pde_logits.shape[-3]
    lead = pde_logits.shape[:-3]  # (S,)
    S = int(math.prod(lead)) if len(lead) else 1
    dtype = pde_logits.dtype
    ptm_kw = dict(cc.ptm)
    bin_kw = {k: ptm_kw[k] for k in ("bin_min", "bin_max", "no_bins")}
    eps_tm = ptm_kw.get("eps", 1e-8)
    dg = dict(cc.distogram)
    eps_gpde = dg.get("eps", 1e-8)
    want_contact_full = gpde_mode == "exact" or dg.get("return_contact_probs", False)

    # Same as upstream compute_global_predicted_distance_error bin bookkeeping.
    distogram_bin_ends = torch.linspace(dg["bin_min"], dg["bin_max"], dg["no_bins"] + 1,
                                        device=device)[1:]
    distogram_bins_8A = distogram_bin_ends <= 8.0

    pde = pae = pde_probs = pae_probs = contact_full = None
    gp_num = gp_den = None
    spp = S if not samples_per_pass else max(1, min(S, int(samples_per_pass)))
    groups = [list(range(g, min(S, g + spp))) for g in range(0, S, spp)]
    pde_l = pde_logits.reshape(S, n, n, -1)
    pae_l = pae_logits.reshape(S, n, n, -1) if pae_logits is not None else None
    tm_results = []

    for gi, sids in enumerate(groups):
        sl = slice(sids[0], sids[-1] + 1)
        tm = None
        if pae_l is not None:
            if tm_backend == "blockreduce":
                tm = _BlockreduceTM(batch, has_frame, device, dtype, bin_kw, tm_finish,
                                    eps_tm, sids)
            else:
                tm = _NativeTM(batch, _to_dev(has_frame[sl], device), device, dtype, bin_kw,
                               want_pair=bool(cc.sample_ranking.chain_pair_iptm.enabled),
                               want_chain=bool(cc.sample_ranking.chain_ptm.enabled))
        for i0, i1 in _row_blocks(n, rows):
            # This repeats OpenFold3's distogram contact code.
            dblk = _to_dev(dist_logits[..., i0:i1, :, :], device)
            probs = torch.softmax(dblk, dim=-1)
            contact_probs = torch.sum(probs[..., distogram_bins_8A], dim=-1)
            del dblk, probs
            if gi == 0 and want_contact_full:
                if contact_full is None:
                    contact_full = torch.empty((*contact_probs.shape[:-2], n, n),
                                               dtype=contact_probs.dtype, device=device)
                contact_full[..., i0:i1, :] = contact_probs
            # This repeats OpenFold3's PDE code.
            pblk = _to_dev(pde_l[sl, i0:i1], device)
            p = torch.softmax(pblk, dim=-1)
            e = probs_to_expected_error(p, **cc.pde)  # [S', r, N]
            if pde is None:
                pde = torch.empty((S, n, n), dtype=e.dtype, device=pair_output_device)
            pde[sl, i0:i1, :] = e
            if cc.pde.return_probs:
                if pde_probs is None:
                    pde_probs = torch.empty((S, n, n, p.shape[-1]), dtype=p.dtype,
                                            device=pair_output_device)
                pde_probs[sl, i0:i1] = p
            del p
            if gpde_mode == "stream":  # Accumulate gPDE per block. Reduction order differs from upstream.
                part_num = torch.sum(contact_probs * e, dim=[-2, -1])
                part_den = torch.sum(contact_probs, dim=[-2, -1])
                if gp_num is None:
                    gp_num = torch.zeros((S,), dtype=part_num.dtype, device=device)
                gp_num[sl] += part_num
                if gi == 0:  # The denominator does not depend on the sample, so sum it once.
                    gp_den = part_den if gp_den is None else gp_den + part_den
            del e
            # This repeats OpenFold3's PAE code and accumulates TM scores.
            if pae_l is not None:
                ablk = _to_dev(pae_l[sl, i0:i1], device)  # [S', r, N, b]
                pae_p = torch.softmax(ablk, dim=-1)
                ea = probs_to_expected_error(pae_p, **cc.pae)
                if pae is None:
                    pae = torch.empty((S, n, n), dtype=ea.dtype, device=pair_output_device)
                pae[sl, i0:i1, :] = ea
                if cc.pae.return_probs:
                    if pae_probs is None:
                        pae_probs = torch.empty((S, n, n, pae_p.shape[-1]), dtype=pae_p.dtype,
                                                device=pair_output_device)
                    pae_probs[sl, i0:i1] = pae_p
                del pae_p, ea
                tm.consume(i0, i1, ablk, pblk, contact_probs, eps_tm)
                del ablk
            del pblk, contact_probs
        if tm is not None:
            tm_results.append(tm.finalize(len(sids), device, dtype))

    out = {"pde": pde.reshape(*lead, n, n), "pde_probs": pde_probs,
           "pae_probs": pae_probs, "contact_full": contact_full}
    if pae is not None:
        out["pae"] = pae.reshape(*lead, n, n)
    if gpde_mode == "exact":  # Repeat OpenFold3's code on full matrices of the same shape to keep its reduction order.
        pde_dev = _to_dev(out["pde"], device)
        out["gpde"] = torch.sum(contact_full * pde_dev, dim=[-2, -1]) / (
            torch.sum(contact_full, dim=[-2, -1]) + eps_gpde
        )
    else:
        out["gpde"] = (gp_num / (gp_den + eps_gpde)).reshape(lead)
    if dg.get("return_contact_probs", False):
        out["contact_probs"] = contact_full
    if tm_results:
        out["ptm"] = torch.cat([r["ptm"] for r in tm_results])
        out["iptm"] = torch.cat([r["iptm"] for r in tm_results])
        if "chain_pair" in tm_results[0]:
            out["chain_pair"] = torch.cat([r["chain_pair"] for r in tm_results])
        ncs = len(tm_results[0]["chain_ptm_list"])
        out["chain_ptm_list"] = [torch.cat([r["chain_ptm_list"][a] for r in tm_results])
                                 for a in range(ncs)]
    return out


# Like upstream get_token_frame_atoms, but runs the nearest-atom search in blocks of `frame_rows` tokens.
def valid_frame_mask_chunked(batch, x, atom_mask, frame_rows=128, angle_threshold=25.0,
                             eps=1e-8, inf=1e9):
    n_token = batch["token_mask"].shape[-1]
    atom_asym_id = broadcast_token_feat_to_atoms(
        token_mask=batch["token_mask"],
        num_atoms_per_token=batch["num_atoms_per_token"],
        token_feat=batch["asym_id"],
    )
    start_atom_index = batch["start_atom_index"].long()
    start_atom_index = start_atom_index.expand(*x.shape[:-2], start_atom_index.shape[-1])
    sai_rows = batch["start_atom_index"].long().reshape(-1, n_token)
    if sai_rows.shape[0] > 1:
        assert bool((sai_rows == sai_rows[:1]).all()), "start_atom_index must be the same across leading dimensions"
    sai_rows = sai_rows[0]

    a_index = torch.empty(start_atom_index.shape, dtype=torch.long, device=x.device)
    c_index = torch.empty(start_atom_index.shape, dtype=torch.long, device=x.device)
    for t0, t1 in _row_blocks(n_token, frame_rows):
        ridx = sai_rows[t0:t1]
        pair_mask = atom_mask[..., ridx].unsqueeze(-1) * atom_mask[..., None, :]
        atom_asym_id_mask = atom_asym_id[..., ridx].unsqueeze(-1) == atom_asym_id[..., None, :]
        pair_mask = pair_mask * atom_asym_id_mask
        xr = x[..., ridx, :]
        d = torch.sum(eps + (xr[..., None, :] - x[..., None, :, :]) ** 2, dim=-1) ** 0.5
        d = d * pair_mask + inf * (1 - pair_mask)
        _, closest_atom_index = torch.topk(d, k=3, dim=-1, largest=False)
        a_index[..., t0:t1] = closest_atom_index[..., 1]
        c_index[..., t0:t1] = closest_atom_index[..., 2]
        del pair_mask, atom_asym_id_mask, xr, d, closest_atom_index

    # The rest is verbatim from upstream's get_token_frame_atoms.
    is_standard_protein = batch["is_protein"] * (1 - batch["is_atomized"])
    is_standard_nucleotide = (batch["is_dna"] + batch["is_rna"]) * (1 - batch["is_atomized"])
    restype = batch["restype"]
    n_off, n_msk = get_token_atom_index_offset(atom_name="N", restype=restype)
    ca_off, ca_msk = get_token_atom_index_offset(atom_name="CA", restype=restype)
    c_off, c_msk = get_token_atom_index_offset(atom_name="C", restype=restype)
    c3p_off, c3p_msk = get_token_atom_index_offset(atom_name="C3'", restype=restype)
    c1p_off, c1p_msk = get_token_atom_index_offset(atom_name="C1'", restype=restype)
    c4p_off, c4p_msk = get_token_atom_index_offset(atom_name="C4'", restype=restype)
    frame_atoms = {
        "a": {
            "index": (a_index * batch["is_atomized"]
                      + (start_atom_index + n_off) * is_standard_protein
                      + (start_atom_index + c3p_off) * is_standard_nucleotide),
            "token_atom_mask": (batch["is_atomized"] + n_msk * is_standard_protein
                                + c3p_msk * is_standard_nucleotide),
        },
        "b": {
            "index": (start_atom_index * batch["is_atomized"]
                      + (start_atom_index + ca_off) * is_standard_protein
                      + (start_atom_index + c1p_off) * is_standard_nucleotide),
            "token_atom_mask": (batch["is_atomized"] + ca_msk * is_standard_protein
                                + c1p_msk * is_standard_nucleotide),
        },
        "c": {
            "index": (c_index * batch["is_atomized"]
                      + (start_atom_index + c_off) * is_standard_protein
                      + (start_atom_index + c4p_off) * is_standard_nucleotide),
            "token_atom_mask": (batch["is_atomized"] + c_msk * is_standard_protein
                                + c4p_msk * is_standard_nucleotide),
        },
    }
    for key in frame_atoms:
        idx = frame_atoms[key]["index"]
        frame_atoms[key].update(
            {
                "atom_positions": torch.gather(
                    x, dim=-2,
                    index=idx.unsqueeze(-1).expand(*(x.shape[:-2] + (idx.shape[-1], 3))).long(),
                ),
                "asym_id": torch.gather(
                    atom_asym_id.expand(*x.shape[:-2], atom_asym_id.shape[-1]), dim=-1,
                    index=idx.long(),
                ),
                "atom_mask": torch.gather(
                    atom_mask.expand(*x.shape[:-2], atom_mask.shape[-1]), dim=-1,
                    index=idx.long(),
                )
                * batch["token_mask"]
                * frame_atoms[key]["token_atom_mask"],
            }
        )
    u = frame_atoms["a"]["atom_positions"] - frame_atoms["b"]["atom_positions"]
    v = frame_atoms["c"]["atom_positions"] - frame_atoms["b"]["atom_positions"]
    uv = torch.einsum("...i,...i->...", u, v)
    u_norm = (eps + torch.sum(u**2, dim=-1)) ** 0.5
    v_norm = (eps + torch.sum(v**2, dim=-1)) ** 0.5
    cos_angle = uv / (u_norm * v_norm)
    cos_angle_min_bound = math.cos((180 - angle_threshold) * math.pi / 180)
    cos_angle_max_bound = math.cos(angle_threshold * math.pi / 180)
    valid_frame_mask_angle = (cos_angle < cos_angle_max_bound) * (cos_angle > cos_angle_min_bound)
    valid_frame_mask_angle = (
        valid_frame_mask_angle * batch["is_atomized"]
        + torch.ones_like(valid_frame_mask_angle) * (1 - batch["is_atomized"])
    ) * batch["token_mask"]
    valid_frame_mask_atom = (frame_atoms["a"]["atom_mask"] * frame_atoms["b"]["atom_mask"]
                             * frame_atoms["c"]["atom_mask"])
    valid_frame_mask_asym_id = (
        frame_atoms["a"]["asym_id"] == frame_atoms["b"]["asym_id"]
    ) * (frame_atoms["b"]["asym_id"] == frame_atoms["c"]["asym_id"])
    valid_frame_mask = valid_frame_mask_angle * valid_frame_mask_atom * valid_frame_mask_asym_id
    phi = (frame_atoms["a"]["atom_positions"], frame_atoms["b"]["atom_positions"],
           frame_atoms["c"]["atom_positions"])
    return phi, valid_frame_mask


# Upstream compute_has_clash with the same loops, but cdist in blocks of `clash_rows` atoms.
def compute_has_clash_chunked(asym_id, atom_positions_predicted, atom_mask, is_polymer,
                              threshold=1.1, violation_abs=100, violation_frac=0.5,
                              clash_rows=4096):
    device = atom_positions_predicted.device
    dtype = atom_positions_predicted.dtype
    unique_chains = torch.unique(asym_id).tolist()
    num_samples = atom_positions_predicted.size(0)
    polymer_chains = list(
        filter(lambda aid: ((asym_id != aid) | is_polymer).all(), unique_chains)
    )
    num_chains = len(polymer_chains)
    chain_masks = [(asym_id == aid) & atom_mask for aid in polymer_chains]
    has_clash = torch.zeros(num_samples, dtype=dtype, device=device)
    for s in range(num_samples):
        clashing = False
        for i in range(num_chains):
            ni = chain_masks[i].sum()
            if ni == 0:
                continue
            for j in range(i + 1, num_chains):
                nj = chain_masks[j].sum()
                if nj == 0:
                    continue
                chain_i = atom_positions_predicted[s, chain_masks[i], :]
                chain_j = atom_positions_predicted[s, chain_masks[j], :]
                num_clashes = 0
                for r0, r1 in _row_blocks(chain_i.shape[0], clash_rows):
                    distance = torch.cdist(chain_i[r0:r1], chain_j, p=2)
                    num_clashes += (distance < threshold).sum().item()
                    del distance
                if (num_clashes > violation_abs) or (
                    (num_clashes / min(ni, nj)) > violation_frac
                ):
                    has_clash[s] = 1.0
                    clashing = True
                    break
            if clashing:
                break
    return has_clash


# Confidence scores for one batch element, mirroring upstream _get_confidence_scores.
def _get_confidence_scores_chunked(batch, outputs, config, rows, device, frame_rows,
                                   clash_rows, pair_output_device, tm_backend, tm_finish,
                                   gpde_mode, samples_per_pass):
    cc = config.confidence
    confidence_scores = {}
    pae_enabled = bool(config.architecture.heads.pae.enabled)

    # This repeats OpenFold3's pLDDT code.
    plddt_logits = _to_dev(outputs["plddt_logits"], device)
    confidence_scores["plddt"] = (
        probs_to_expected_error(torch.softmax(plddt_logits, dim=-1), **cc.plddt) * 100.0
    )

    valid_frame_mask = None
    if pae_enabled:
        _, valid_frame_mask = valid_frame_mask_chunked(
            batch=batch, x=outputs["atom_positions_predicted"], atom_mask=batch["atom_mask"],
            frame_rows=frame_rows,
        )
        valid_frame_mask = valid_frame_mask.bool()
        backend = tm_backend
        if backend == "auto":
            backend = "blockreduce" if HAVE_BLOCKREDUCE else "native"
            CENSUS["auto_resolved"][backend] = CENSUS["auto_resolved"].get(backend, 0) + 1
        if backend == "blockreduce" and not HAVE_BLOCKREDUCE:
            raise ImportError("tm_backend='blockreduce' requires of3o_blockreduce.py on PYTHONPATH")
        if backend == "blockreduce" and not bool(batch["token_mask"].bool().all()):
            logger.warning("token_mask contains zeros, which the blockreduce TM backend does not support. Falling back to the "
                           "native TM backend for this input.")
            CENSUS["native_fallback_elements"] += 1
            backend = "native"
    else:
        backend = "native"
    CENSUS["backend_runs"][backend] = CENSUS["backend_runs"].get(backend, 0) + 1

    pp = pair_row_pass(batch, outputs, cc, rows=rows, device=device,
                       pair_output_device=pair_output_device, has_frame=valid_frame_mask,
                       tm_backend=backend, tm_finish=tm_finish, gpde_mode=gpde_mode,
                       samples_per_pass=samples_per_pass, want_tm=pae_enabled)
    confidence_scores["pde"] = pp["pde"]
    if cc.pde.return_probs:
        confidence_scores["pde_probs"] = pp["pde_probs"]
    confidence_scores["gpde"] = pp["gpde"]
    if cc.distogram.return_contact_probs:
        confidence_scores["contact_probs"] = pp["contact_probs"]

    if pae_enabled:
        confidence_scores["pae"] = pp["pae"]
        if cc.pae.return_probs:
            confidence_scores["pae_probs"] = pp["pae_probs"]

        # Sample ranking repeats OpenFold3's full_complex_sample_ranking_metric code.
        fc = cc.sample_ranking.full_complex
        iptm, ptm = pp["iptm"], pp["ptm"]
        atom_positions_predicted = outputs["atom_positions_predicted"]
        num_atoms_per_token = batch["num_atoms_per_token"]
        atom_mask = batch["atom_mask"].bool()
        token_mask = batch["token_mask"]
        asym_id = batch["asym_id"]
        is_polymer = batch["is_protein"] | batch["is_rna"] | batch["is_dna"]
        is_polymer_atomized = broadcast_token_feat_to_atoms(
            token_mask, num_atoms_per_token, is_polymer
        ).bool()
        asym_id_atomized = broadcast_token_feat_to_atoms(
            token_mask, num_atoms_per_token, asym_id
        )
        clash_kw = dict(asym_id=asym_id_atomized,
                        atom_positions_predicted=atom_positions_predicted,
                        atom_mask=atom_mask, is_polymer=is_polymer_atomized)
        if clash_rows is None:
            has_clash = without_tf32(compute_has_clash)(**clash_kw)
        else:
            has_clash = without_tf32(compute_has_clash_chunked)(clash_rows=clash_rows, **clash_kw)
        if torch.any(batch["is_protein"]):
            disorder = compute_disorder(batch=batch, outputs=outputs,
                                        disorder_threshold=fc.get("disorder_threshold", 0.581))
        else:
            disorder = torch.zeros(atom_positions_predicted.shape[:-2],
                                   device=atom_positions_predicted.device,
                                   dtype=atom_positions_predicted.dtype)
        scores = {}
        scores["iptm"] = iptm.detach().clone()
        scores["ptm"] = ptm.detach().clone()
        scores["disorder"] = disorder
        scores["has_clash"] = has_clash
        scores["sample_ranking_score"] = (
            (
                fc.get("iptm_weight", 0.8) * iptm
                + fc.get("ptm_weight", 0.2) * ptm
                + fc.get("disorder_weight", 0.5) * disorder
                - fc.get("has_clash_weight", 100.0) * has_clash
            )
            .detach()
            .clone()
        )
        confidence_scores.update(scores)

        unique_chains = torch.unique(batch["asym_id"].long()).tolist()
        if cc.sample_ranking.chain_pair_iptm.enabled:
            confidence_scores.update(
                _bespoke_from_chain_pair(batch, pp["chain_pair"], unique_chains,
                                         valid_frame_mask, device)
            )
        if cc.sample_ranking.chain_ptm.enabled:
            # Keys follow upstream compute_chain_ptm: asym_id values in .unique() order.
            keys = [aid.item() for aid in batch["asym_id"].unique()]
            confidence_scores["chain_ptm"] = {
                k: v.detach().clone() for k, v in zip(keys, pp["chain_ptm_list"])
            }
    return confidence_scores


# Public wrapper that mirrors upstream get_confidence_scores batch / sample iteration.
def get_confidence_scores_chunked(
    batch: dict,
    outputs: dict,
    config,
    compute_per_sample: bool = False,
    rows: int = 256,
    logits_device=None,
    *,
    frame_rows: int = 128,
    clash_rows: int | None = 4096,
    pair_output_device=None,
    tm_backend: str = "auto",
    tm_finish: str = "rowsum",
    gpde_mode: str = "exact",
    samples_per_pass: int | None = None,
) -> dict:
    """Compute OpenFold3 confidence scores in row blocks, as a drop-in for get_confidence_scores.

    Args:
        rows: Token rows per block of pair logits.
        logits_device: Compute device.
        frame_rows: Tokens per block for frame-atom distances.
        clash_rows: Atoms per cdist block, or None for upstream's compute_has_clash.
        pair_output_device: Device for the full [S, N, N] pae and pde matrices.
        gpde_mode: "exact" keeps upstream's reduction order, "stream" saves memory.
    """
    assert tm_backend in ("auto", "blockreduce", "native"), tm_backend
    assert tm_finish in ("exact", "rowsum"), tm_finish
    assert gpde_mode in ("exact", "stream"), gpde_mode
    if logits_device is None:
        logits_device = outputs["plddt_logits"].device
    device = torch.device(logits_device)
    pair_output_device = device if pair_output_device is None else torch.device(pair_output_device)

    atom_positions_predicted = outputs["atom_positions_predicted"]
    batch_size = atom_positions_predicted.size(0)
    num_samples = atom_positions_predicted.size(1)

    def slice_batch(t, i):
        if isinstance(t, torch.Tensor) and t.ndim >= 1:
            return t[i]
        return t

    def slice_sample(t, j):
        if isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[0] != 1:
            return t[j : j + 1]
        return t

    inner = partial(
        _get_confidence_scores_chunked, config=config, rows=rows, device=device,
        frame_rows=frame_rows, clash_rows=clash_rows, pair_output_device=pair_output_device,
        tm_backend=tm_backend, tm_finish=tm_finish, gpde_mode=gpde_mode,
        samples_per_pass=samples_per_pass,
    )

    per_batch_metrics = []
    for bi in range(batch_size):
        cur_batch_b = tensor_tree_map(
            lambda x: slice_batch(x, bi).squeeze(0),  # noqa: B023
            batch,
            strict_type=False,
        )
        cur_batch_b["atom_array"] = cur_batch_b["atom_array"][bi]
        cur_outputs_b = tensor_tree_map(
            lambda x: slice_batch(x, bi),  # noqa: B023
            outputs,
            strict_type=False,
        )
        if compute_per_sample and num_samples is not None and num_samples > 1:
            per_sample_metrics_list = []
            for sj in range(num_samples):
                cur_outputs_bs = tensor_tree_map(
                    lambda x: slice_sample(x, sj),  # noqa: B023
                    cur_outputs_b,
                    strict_type=False,
                )
                per_sample_metrics_list.append(inner(batch=cur_batch_b, outputs=cur_outputs_bs))
            cat_samples = partial(torch.concat, dim=0)
            metrics_b = dict_multimap(cat_samples, per_sample_metrics_list)
        else:
            metrics_b = inner(batch=cur_batch_b, outputs=cur_outputs_b)
        per_batch_metrics.append(metrics_b)

    metrics = dict_multimap(torch.stack, per_batch_metrics)
    return metrics
