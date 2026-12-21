# Parts are from RFdiffusion's util_module.py, Embeddings.py and Track_module.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): caches values
# that stay constant during a design.
"""Runtime patches that cache per-trajectory constants in RFdiffusion v1 inference.

Every patch keeps upstream's tensor operations on the same values.
"""

import torch, numpy as np
import dgl

_APPLIED = set()
_caches = dict(chain=dict(), graph=dict(), rbf=dict())


def reset_caches():
    """Clear cached constants.

    With live CUDA graphs, call rfd_fullgraph.reset_all() instead, since the graphs point into
    these tensors.
    """
    for v in _caches.values():
        v.clear()
    _LAST_IDX[0] = None
    _LAST_IDX[1] = None
    _CYC.clear()


_CYC = {}  # Cached `_cyc_active` results, keyed by tensor id.


_LAST_IDX = [None, None]  # Last idx tensor passed to `_idx_key`, with its key.


def _idx_key(idx):
    # Hashable key of idx's values. Copies to host once per new idx tensor.
    if _LAST_IDX[0] is idx:
        return _LAST_IDX[1]
    key = (tuple(idx.reshape(-1).tolist()), str(idx.device))
    _LAST_IDX[0] = idx
    _LAST_IDX[1] = key
    return key


def apply(levers=('chain_breaks', 'full_graph', 'rbf')):
    import rfdiffusion.util_module as UM
    import rfdiffusion.Embeddings as EM
    import rfdiffusion.Track_module as TM

    levers = set(levers)

    if 'chain_breaks' in levers and 'chain_breaks' not in _APPLIED:
        find_breaks = UM.find_breaks

        def chainids_for(idx, thresh=None):
            """Return chain ids [L] for idx, cached by its values.

            Batched idx must have identical rows.
            """
            key = ('cid', thresh) + _idx_key(idx)
            ent = _caches['chain'].get(key)
            if ent is None:
                if idx.dim() == 2 and idx.shape[0] > 1:
                    assert bool((idx == idx[:1]).all()), "idx must have identical rows"
                    ix = idx[0].cpu().numpy()
                else:
                    ix = idx.squeeze().cpu().numpy()
                breaks = find_breaks(ix, thresh=thresh) if thresh is not None else find_breaks(ix)
                chainids = np.zeros_like(ix)
                for i, b in enumerate(breaks):
                    chainids[b:] = i + 1
                ent = torch.from_numpy(chainids).to(device=idx.device)
                _caches['chain'][key] = ent
            return ent

        def _cyc_active(cyc):
            # Used to skip upstream's cyclic-peptide code when no residue is cyclic.
            if cyc is None:
                return False
            ent = _CYC.get(id(cyc))
            if ent is not None and ent[0] is cyc:
                return ent[1]
            v = bool(cyc.any())
            if len(_CYC) > 64:
                _CYC.clear()
            _CYC[id(cyc)] = (cyc, v)
            return v

        # Follows PositionalEncoding2D.forward, with chain ids from the cache.
        def pe_forward(self, x, idx, cyclize=None):
            bins = torch.arange(self.minpos, self.maxpos, device=x.device)
            seqsep = idx[:, None, :] - idx[:, :, None]  # [B, L, L]
            chainids = chainids_for(idx, thresh=35)
            if _cyc_active(cyclize):
                for chid in torch.unique(chainids):
                    is_chid = chainids == chid
                    cur_cyclize = cyclize * is_chid
                    cur_mask = cur_cyclize[:, None] * cur_cyclize[None, :]
                    cur_ncyc = torch.sum(cur_cyclize)
                    seqsep[:, cur_mask * (seqsep[0] > cur_ncyc // 2)] -= cur_ncyc
                    seqsep[:, cur_mask * (seqsep[0] < -cur_ncyc // 2)] += cur_ncyc
            ib = torch.bucketize(seqsep, bins).long()
            emb = self.emb(ib)
            x = x + emb
            return self.drop(x)

        EM.PositionalEncoding2D.forward = pe_forward

        def get_seqsep(idx, cyclic=None):
            seqsep = idx[:, None, :] - idx[:, :, None]
            sign = torch.sign(seqsep)
            neigh = torch.abs(seqsep)
            neigh[neigh > 1] = 0.0
            neigh = sign * neigh
            chainids = chainids_for(idx)
            if _cyc_active(cyclic):
                for chid in torch.unique(chainids):
                    is_chid = chainids == chid
                    cur_cyclic = cyclic * is_chid
                    cur_cres = cur_cyclic.nonzero()
                    if cur_cyclic.sum() >= 2:
                        neigh[:, cur_cres[-1], cur_cres[0]] = 1
                        neigh[:, cur_cres[0], cur_cres[-1]] = -1
            return neigh.unsqueeze(-1)

        UM.get_seqsep = get_seqsep
        TM.get_seqsep = get_seqsep
        _APPLIED.add('chain_breaks')

    if 'full_graph' in levers and 'full_graph' not in _APPLIED:

        def make_full_graph_cached(xyz, pair, idx, top_k=64, kmin=9):
            B, L = xyz.shape[:2]
            device = xyz.device
            key = ('full',) + _idx_key(idx) + (B, L)
            ent = _caches['graph'].get(key)
            if ent is None:
                sep = idx[:, None, :] - idx[:, :, None]
                b, i, j = torch.where(sep.abs() > 0)
                src = b * L + i
                tgt = b * L + j
                G0 = dgl.graph((src, tgt), num_nodes=B * L).to(device)
                ent = (G0, b, i, j)
                _caches['graph'][key] = ent
            G0, b, i, j = ent
            # Reuse the cached graph. SE(3) layers read rel_pos before the next call overwrites it.
            G = G0
            G.edata['rel_pos'] = (xyz[b, j, :] - xyz[b, i, :]).detach()
            return G, pair[b, i, j][..., None]

        UM.make_full_graph = make_full_graph_cached
        TM.make_full_graph = make_full_graph_cached
        _APPLIED.add('full_graph')

    if 'rbf' in levers and 'rbf' not in _APPLIED:

        def rbf(D):
            D_min, D_max, D_count = 0.0, 20.0, 36
            key = str(D.device)
            D_mu = _caches['rbf'].get(key)
            if D_mu is None:
                D_mu = torch.linspace(D_min, D_max, D_count).to(D.device)[None, :]
                _caches['rbf'][key] = D_mu
            D_sigma = (D_max - D_min) / D_count
            D_expand = torch.unsqueeze(D, -1)
            RBF = torch.exp(-(((D_expand - D_mu) / D_sigma) ** 2))
            return RBF

        UM.rbf = rbf
        TM.rbf = rbf
        EM.rbf = rbf
        _APPLIED.add('rbf')

    if 'msa_index' in levers and 'msa_index' not in _APPLIED:
        # Cache the index tensor, since copying it from the host breaks CUDA graph capture.
        _idx0 = {}

        def msa2msa_forward(self, msa, pair, rbf_feat, state):
            B, N, L = msa.shape[:3]
            pair = self.norm_pair(pair)
            pair = torch.cat((pair, rbf_feat), dim=-1)
            pair = self.proj_pair(pair)
            state = self.norm_state(state)
            state = self.proj_state(state).reshape(B, 1, L, -1)
            key = str(state.device)
            if key not in _idx0:
                _idx0[key] = torch.tensor(
                    [
                        0,
                    ],
                    device=state.device,
                )
            msa = msa.index_add(1, _idx0[key], state)
            msa = msa + self.drop_row(self.row_attn(msa, pair))
            msa = msa + self.col_attn(msa)
            msa = msa + self.ff(msa)
            return msa

        TM.MSAPairStr2MSA.forward = msa2msa_forward
        _APPLIED.add('msa_index')

    return sorted(_APPLIED)
