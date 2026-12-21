"""Reuse vortex's rotary cos/sin cache in inference mode when it already covers the length."""

from __future__ import annotations

import torch
from vortex.model.positional_embeddings import LinearlyScaledRotaryEmbedding

LEVER = "R1_rotary_table_reuse"
ORIG = {"update": LinearlyScaledRotaryEmbedding._update_cos_sin_cache}


def _update_cos_sin_cache(self, seqlen, device=None, dtype=None):
    cos = self._cos_cached
    if (
        cos is not None
        and self.scale is None
        and torch.is_inference_mode_enabled()
        and seqlen <= self._seq_len_cached
        and cos.device == device
        and cos.dtype == dtype
        and self._sin_cached is not None
    ):
        return
    return ORIG["update"](self, seqlen, device=device, dtype=dtype)
