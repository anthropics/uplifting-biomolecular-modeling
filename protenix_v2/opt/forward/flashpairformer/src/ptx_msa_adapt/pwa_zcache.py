# Parts are from Protenix's pairformer.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): reuses the softmax weights across MSA
# chunks.
"""Compute MSAPairWeightedAveraging's softmax weights once per MSAStack call, not per chunk.

They depend only on the pair tensor z, which is the same for every chunk.
"""

import os, torch
import protenix.model.modules.pairformer as PF

_ORIG = {}


def _pwa_forward_cached(self, m, z):
    w = getattr(self, "_fpf_zcache_w", None)
    if w is None or self.training or torch.is_grad_enabled():
        return _ORIG["pwa"](self, m, z)
    # Keep the same op sequence as upstream's forward, minus the z path, so outputs stay bit-identical.
    m = self.layernorm_m(m)
    v = self.linear_no_bias_mv(m)
    v = v.reshape(*v.shape[:-1], self.n_heads, self.c)
    g = torch.sigmoid(self.linear_no_bias_mg(m))
    g = g.reshape(*g.shape[:-1], self.n_heads, self.c)
    wv = torch.einsum("...ijh,...mjhc->...mihc", w, v)
    o = (g * wv).reshape(*g.shape[:-2], self.n_heads * self.c)
    return self.linear_no_bias_out(o)


def _inference_forward_cached(self, m, z, chunk_size=2048):
    pwa = self.msa_pair_weighted_averaging
    # For one chunk, training or autograd, run upstream's path verbatim.
    if m.shape[-3] <= chunk_size or self.training or torch.is_grad_enabled():
        return _ORIG["inf"](self, m, z, chunk_size)
    pwa._fpf_zcache_w = pwa.softmax_w(pwa.linear_no_bias_z(pwa.layernorm_z(z)))
    try:
        return _ORIG["inf"](self, m, z, chunk_size)
    finally:
        pwa._fpf_zcache_w = None


def install():
    if os.environ.get("PTX_PWA_ZCACHE", "1") == "0" or _ORIG:
        return bool(_ORIG)
    _ORIG["pwa"] = PF.MSAPairWeightedAveraging.forward
    _ORIG["inf"] = PF.MSAStack.inference_forward
    PF.MSAPairWeightedAveraging.forward = _pwa_forward_cached
    PF.MSAStack.inference_forward = _inference_forward_cached
    return True


def uninstall():
    if _ORIG:
        PF.MSAPairWeightedAveraging.forward = _ORIG.pop("pwa")
        PF.MSAStack.inference_forward = _ORIG.pop("inf")
