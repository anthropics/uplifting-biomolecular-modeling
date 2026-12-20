# Parts are from RFdiffusion's inference/model_runners.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): `_preprocess`
# caches each design's constants, and skips computing t2d.
"""Speed up preprocessing in RFdiffusion v1 (commit 86507b65), `Sampler._preprocess`.

Per-design constants are cached, and t2d is left as zeros because SelfConditioning.sample_step
overwrites it. For a plain Sampler, which needs the real t2d, apply() does nothing. Coordinates and
torsions are computed every step (xyz_t / xt_in / alpha_t: upstream code verbatim).
"""

import os
import torch

_state = dict(applied=False, n_calls=0, n_full=0, n_cached=0, epoch=0)
_cache = dict()


def stats():
    return dict(_state)


def reset():
    _cache.clear()
    _state['epoch'] += 1


def apply(sampler):
    """Patch `_preprocess` for a SelfConditioning runner and return True if active."""
    if os.environ.get('RFD_PREP', '1') == '0':
        print('Optimization P (faster preprocessing) is off because RFD_PREP=0.', flush=True)
        return False
    from rfdiffusion.inference import model_runners as MR

    if not isinstance(sampler, MR.SelfConditioning):
        print(
            'Optimization P (faster preprocessing) is off because it does not support the '
            f'{type(sampler).__name__} sampler.',
            flush=True,
        )
        return False
    if _state['applied']:
        return True
    from rfdiffusion import util
    from rfdiffusion.chemical import INIT_CRDS  # noqa: F401
    from rfdiffusion.util_module import ComputeAllAtomCoords  # noqa: F401

    base_cls = MR.Sampler
    orig_preprocess = base_cls._preprocess
    orig_sample_init = type(sampler).sample_init

    def sample_init_wrapped(self, *a, **k):
        reset()
        return orig_sample_init(self, *a, **k)

    type(sampler).sample_init = sample_init_wrapped

    def _constants(self, seq):
        """Return the t- and x_t-independent part of upstream _preprocess, computed with upstream's code, verbatim."""
        L = seq.shape[0]
        msa_masked = torch.zeros((1, 1, L, 48))
        msa_masked[:, :, :, :22] = seq[None, None]
        msa_masked[:, :, :, 22:44] = seq[None, None]
        msa_masked[:, :, 0, 46] = 1.0
        msa_masked[:, :, -1, 47] = 1.0
        msa_full = torch.zeros((1, 1, L, 25))
        msa_full[:, :, :, :22] = seq[None, None]
        msa_full[:, :, 0, 23] = 1.0
        msa_full[:, :, -1, 24] = 1.0
        t1d = torch.zeros((1, 1, L, 21))
        seqt1d = torch.clone(seq)
        for idx in range(L):
            if seqt1d[idx, 21] == 1:
                seqt1d[idx, 20] = 1
                seqt1d[idx, 21] = 0
        t1d[:, :, :, :21] = seqt1d[None, None, :, :21]
        # Time feature placeholder, filled each step with the same expression as upstream.
        timefeature = torch.zeros((L)).float()
        timefeature = timefeature[None, None, ..., None]
        t1d = torch.cat((t1d, timefeature), dim=-1).float()
        idx_t = torch.tensor(self.contig_map.rf)[None]
        seq_tmp = t1d[..., :-1].argmax(dim=-1).reshape(-1, L)
        dev = dict(
            msa_masked=msa_masked.to(self.device),
            msa_full=msa_full.to(self.device),
            seq=seq.to(self.device),
            idx=idx_t.to(self.device),
        )
        hot = None
        if self.preprocess_conf.d_t1d >= 24:
            hotspot_tens = torch.zeros(L).float()
            if self.ppi_conf.hotspot_res is None:
                print(
                    "WARNING: you're using a model trained on complexes and hotspot residues, without specifying hotspots.\
                         If you're doing monomer diffusion this is fine"
                )
                hotspot_idx = []
            else:
                hotspots = [(i[0], int(i[1:])) for i in self.ppi_conf.hotspot_res]
                hotspot_idx = []
                for i, res in enumerate(self.contig_map.con_ref_pdb_idx):
                    if res in hotspots:
                        hotspot_idx.append(self.contig_map.hal_idx0[i])
                hotspot_tens[hotspot_idx] = 1.0
            hot = hotspot_tens[None, None, ..., None].to(self.device)
        return dict(L=L, t1d_cpu=t1d, seq_tmp=seq_tmp, dev=dev, hot=hot, seq_ref=seq.detach().clone())

    def preprocess_fast(self, seq, xyz_t, t, repack=False):
        _state['n_calls'] += 1
        ent = _cache.get('const')
        if (
            ent is None
            or ent['L'] != seq.shape[0]
            or ent['seq_ref'].device != seq.device
            or not torch.equal(ent['seq_ref'], seq)
        ):
            ent = _constants(self, seq)
            _cache['const'] = ent
            _state['n_full'] += 1
        else:
            _state['n_cached'] += 1
        L = ent['L']
        # Compute the t1d time feature: same statements as upstream.
        t1d = ent['t1d_cpu'].clone()
        timefeature = torch.zeros((L)).float()
        timefeature[self.mask_str.squeeze()] = 1
        timefeature[~self.mask_str.squeeze()] = 1 - t / self.T
        t1d[0, 0, :, 21] = timefeature
        # Prepare xyz_t: upstream statements verbatim. Modify the caller's tensor in place, exactly as upstream does.
        if self.preprocess_conf.sidechain_input:
            xyz_t[torch.where(seq == 21, True, False), 3:, :] = float("nan")
        else:
            xyz_t[~self.mask_str.squeeze(), 3:, :] = float("nan")
        xyz_t = xyz_t[None, None]
        xyz_t = torch.cat((xyz_t, torch.full((1, 1, L, 13, 3), float("nan"))), dim=3)
        t2d = torch.zeros((1, 1, L, L, 44), device=self.device)
        # Compute alpha_t: upstream statements verbatim.
        alpha, _, alpha_mask, _ = util.get_torsions(
            xyz_t.reshape(-1, L, 27, 3), ent['seq_tmp'], MR.TOR_INDICES, MR.TOR_CAN_FLIP, MR.REF_ANGLES
        )
        alpha_mask = torch.logical_and(alpha_mask, ~torch.isnan(alpha[..., 0]))
        alpha[torch.isnan(alpha)] = 0.0
        alpha = alpha.reshape(1, -1, L, 10, 2)
        alpha_mask = alpha_mask.reshape(1, -1, L, 10, 1)
        alpha_t = torch.cat((alpha, alpha_mask), dim=-1).reshape(1, -1, L, 30)
        d = ent['dev']
        xyz_t = xyz_t.to(self.device)
        t1d = t1d.to(self.device)
        alpha_t = alpha_t.to(self.device)
        if ent['hot'] is not None:
            t1d = torch.cat((t1d, torch.zeros_like(t1d[..., :1]), ent['hot']), dim=-1)
        # Clone because callers mutate some of these in place.
        return (
            d['msa_masked'].clone(), d['msa_full'].clone(), d['seq'].clone()[None], torch.squeeze(xyz_t, dim=0),
            d['idx'].clone(), t1d, t2d, xyz_t, alpha_t,
        )

    base_cls._preprocess = preprocess_fast
    base_cls._preprocess_upstream = orig_preprocess
    _state['applied'] = True
    return True
