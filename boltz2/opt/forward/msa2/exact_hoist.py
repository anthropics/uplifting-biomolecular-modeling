# From Boltz's pair_averaging.py, transition.py and outer_product_mean.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the forward
# methods avoid repeated casts and cache the pair count.
"""Bit-identical Boltz-2 MSA-module layers that avoid repeated bf16 casts.

These layers follow upstream's `PairWeightedAveraging.forward` (pair_averaging.py:40-135),
`Transition.forward` (transition.py:52-78) and `OuterProductMean.forward`
(outer_product_mean.py:32-98), but cast layer-norm outputs to bf16 once, with the same conversion as
autocast's cached_cast. Chunked OPM caches the pair count `num_mask` per mask tensor, and it is
computed by a copy of upstream's code. Chunked OPM also skips a redundant `z.to(m)`. The wrapped
forward runs instead unless eval mode and CUDA bf16 autocast are both on.

Everything else is upstream's code, verbatim.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import Tensor

UNITS = ("pwa", "transition", "opm")
CENSUS: Dict[str, Dict[str, int]] = {u: {"calls": 0, "served": 0, "fallback": 0} for u in UNITS}
FALLBACK_BY: Dict[str, Dict[str, int]] = {u: {} for u in UNITS}
SHAPES: Dict[str, Dict[str, int]] = {u: {} for u in UNITS}
_NUM_MASK: Dict[str, Any] = {"mask": None, "value": None, "key": None, "hits": 0, "builds": 0}


def _regime(module) -> Optional[str]:
    """Return None if the optimized forward can run, else the fallback reason."""
    if module.training:
        return "training"
    if not torch.is_autocast_enabled("cuda"):
        return "autocast_off"
    if torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return "autocast_dtype"
    return None


def _count(unit: str, word: Optional[str], shape=None) -> None:
    c = CENSUS[unit]
    c["calls"] += 1
    if word is None:
        c["served"] += 1
        if shape is not None:
            k = "x".join(str(int(s)) for s in shape)
            SHAPES[unit][k] = SHAPES[unit].get(k, 0) + 1
    else:
        c["fallback"] += 1
        FALLBACK_BY[unit][word] = FALLBACK_BY[unit].get(word, 0) + 1


# Follows PairWeightedAveraging.forward (pair_averaging.py:40-135).
def pwa_forward(stock_forward):
    def forward(self, m: Tensor, z: Tensor, mask: Tensor, chunk_heads: bool = False) -> Tensor:
        word = _regime(self)
        _count("pwa", word, m.shape)
        if word is not None:
            return stock_forward(self, m, z, mask, chunk_heads)
        # Compute layer norms
        m = self.norm_m(m)
        z = self.norm_z(z)
        m = m.to(torch.bfloat16)  # Apply the same bf16 cast as autocast, but only once.
        z = z.to(torch.bfloat16)

        if chunk_heads and not self.training:
            # Compute heads sequentially
            o_chunks = []
            for head_idx in range(self.num_heads):
                sliced_weight_proj_m = self.proj_m.weight[
                    head_idx * self.c_h : (head_idx + 1) * self.c_h, :
                ]
                sliced_weight_proj_g = self.proj_g.weight[
                    head_idx * self.c_h : (head_idx + 1) * self.c_h, :
                ]
                sliced_weight_proj_z = self.proj_z.weight[head_idx : (head_idx + 1), :]
                sliced_weight_proj_o = self.proj_o.weight[
                    :, head_idx * self.c_h : (head_idx + 1) * self.c_h
                ]

                # Project input tensors
                v: Tensor = m @ sliced_weight_proj_m.T
                v = v.reshape(*v.shape[:3], 1, self.c_h)
                v = v.permute(0, 3, 1, 2, 4)

                # Compute weights
                b: Tensor = z @ sliced_weight_proj_z.T
                b = b.permute(0, 3, 1, 2)
                b = b + (1 - mask[:, None]) * -self.inf
                w = torch.softmax(b, dim=-1)

                # Compute gating
                g: Tensor = m @ sliced_weight_proj_g.T
                g = g.sigmoid()

                # Compute output
                o = torch.einsum("bhij,bhsjd->bhsid", w, v)
                o = o.permute(0, 2, 3, 1, 4)
                o = o.reshape(*o.shape[:3], 1 * self.c_h)
                o_chunks = g * o
                if head_idx == 0:
                    o_out = o_chunks @ sliced_weight_proj_o.T
                else:
                    o_out += o_chunks @ sliced_weight_proj_o.T
            return o_out
        else:
            # Project input tensors
            v: Tensor = self.proj_m(m)
            v = v.reshape(*v.shape[:3], self.num_heads, self.c_h)
            v = v.permute(0, 3, 1, 2, 4)

            # Compute weights
            b: Tensor = self.proj_z(z)
            b = b.permute(0, 3, 1, 2)
            b = b + (1 - mask[:, None]) * -self.inf
            w = torch.softmax(b, dim=-1)

            # Compute gating
            g: Tensor = self.proj_g(m)
            g = g.sigmoid()

            # Compute output
            o = torch.einsum("bhij,bhsjd->bhsid", w, v)
            o = o.permute(0, 2, 3, 1, 4)
            o = o.reshape(*o.shape[:3], self.num_heads * self.c_h)
            o = self.proj_o(g * o)
            return o

    forward.__wrapped__ = stock_forward
    forward._msa2 = "hoist"
    return forward


# Follows Transition.forward (transition.py:52-78).
def transition_forward(stock_forward, accept=None):
    def forward(self, x: Tensor, chunk_size: int = None) -> Tensor:
        if accept is not None and not accept(self, x, chunk_size):
            return stock_forward(self, x, chunk_size)
        word = _regime(self)
        _count("transition", word, (x.shape[-1], self.hidden, -1 if chunk_size is None else chunk_size))
        if word is not None:
            return stock_forward(self, x, chunk_size)
        x = self.norm(x)
        x = x.to(torch.bfloat16)

        if chunk_size is None or self.training:
            x = self.silu(self.fc1(x)) * self.fc2(x)
            x = self.fc3(x)
            return x
        else:
            # Compute in chunks
            for i in range(0, self.hidden, chunk_size):
                fc1_slice = self.fc1.weight[i : i + chunk_size, :]
                fc2_slice = self.fc2.weight[i : i + chunk_size, :]
                fc3_slice = self.fc3.weight[:, i : i + chunk_size]
                x_chunk = self.silu((x @ fc1_slice.T)) * (x @ fc2_slice.T)
                if i == 0:
                    x_out = x_chunk @ fc3_slice.T
                else:
                    x_out = x_out + x_chunk @ fc3_slice.T
            return x_out

    forward.__wrapped__ = stock_forward
    forward._msa2 = "hoist"
    return forward


# `opm_forward` below follows OuterProductMean.forward (outer_product_mean.py:32-98).
def _num_mask_chunked(mask: Tensor) -> Tensor:
    """Compute `num_mask` with upstream's code (outer_product_mean.py:58-67), verbatim."""
    for i in range(0, mask.shape[1], 64):
        if i == 0:
            num_mask = (
                mask[:, i : i + 64, None, :] * mask[:, i : i + 64, :, None]
            ).sum(1)
        else:
            num_mask += (
                mask[:, i : i + 64, None, :] * mask[:, i : i + 64, :, None]
            ).sum(1)
    num_mask = num_mask.clamp(min=1)
    return num_mask


def _num_mask_cached(raw_mask: Tensor, mask: Tensor) -> Tensor:
    """Return `num_mask`, cached by the raw mask's identity and the expanded mask's dtype.

    The cache keeps the raw mask alive.
    """
    c = _NUM_MASK
    # In-place mask changes are not detected because inference-mode tensors have no version counter.
    key = (tuple(raw_mask.shape), mask.dtype, torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
    if c["mask"] is raw_mask and c["value"] is not None and c["key"] == key:
        c["hits"] += 1
        return c["value"]
    val = _num_mask_chunked(mask)
    c.update(mask=raw_mask, value=val, key=key)
    c["builds"] += 1
    return val


def num_mask_cache_clear() -> None:
    _NUM_MASK.update(mask=None, value=None, key=None)


def opm_forward(stock_forward):
    def forward(self, m: Tensor, mask: Tensor, chunk_size: int = None) -> Tensor:
        word = _regime(self)
        _count("opm", word, m.shape)
        if word is not None:
            return stock_forward(self, m, mask, chunk_size)
        raw_mask = mask
        # Expand mask
        mask = mask.unsqueeze(-1).to(m)

        # Compute projections
        m = self.norm(m)
        m16 = m.to(torch.bfloat16)
        a = self.proj_a(m16) * mask
        b = self.proj_b(m16) * mask

        # Compute outer product mean
        if chunk_size is not None and not self.training:
            # Compute pairwise mask
            # Cached per mask tensor and computed by a copy of upstream's code.
            num_mask = _num_mask_cached(raw_mask, mask)

            # Compute squentially in chunks
            for i in range(0, self.c_hidden, chunk_size):
                a_chunk = a[:, :, :, i : i + chunk_size]
                sliced_weight_proj_o = self.proj_o.weight[
                    :, i * self.c_hidden : (i + chunk_size) * self.c_hidden
                ]

                z = torch.einsum("bsic,bsjd->bijcd", a_chunk, b)
                z = z.reshape(*z.shape[:3], -1)
                z = z / num_mask

                # Project to output
                if i == 0:
                    z_out = z @ sliced_weight_proj_o.T  # Skip z.to(m), since autocast casts z to bf16 anyway.
                else:
                    z_out = z_out + z @ sliced_weight_proj_o.T
            z_out = z_out + self.proj_o.bias  # add bias
            return z_out
        else:
            mask = mask[:, :, None, :] * mask[:, :, :, None]
            num_mask = mask.sum(1).clamp(min=1)
            z = torch.einsum("bsic,bsjd->bijcd", a.float(), b.float())
            z = z.reshape(*z.shape[:3], -1)
            z = z / num_mask

            # Project to output
            z = self.proj_o(z.to(m))
            return z

    forward.__wrapped__ = stock_forward
    forward._msa2 = "hoist"
    return forward


def census() -> Dict[str, Any]:
    return {
        "units": {u: dict(c) for u, c in CENSUS.items()},
        "fallback_by": {u: dict(d) for u, d in FALLBACK_BY.items()},
        "shapes": {u: dict(d) for u, d in SHAPES.items()},
        "num_mask": {"hits": _NUM_MASK["hits"], "builds": _NUM_MASK["builds"]},
    }
