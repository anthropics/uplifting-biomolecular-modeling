# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Shift embeddings of separately listed copies of small molecules, such as ions.

Small means at most MOST_TOKENS tokens. In bfloat16, this library's CUDA kernels can otherwise keep
copies identical, which lowers pLDDT and ipTM.
"""

from __future__ import annotations

import functools
import sys

from . import autoload

STEP = 2**-8
MOST_TOKENS = 8
PRIME = 65521


def told_apart(theirs, tag: str):
    """Wrap InputFeatureEmbedder.forward to shift embeddings of repeated small entities.

    The shift draws no random numbers, so the RNG state is unchanged.
    """
    say_once = functools.lru_cache(None)(
        lambda: sys.stderr.write(
            f"[{tag}] NOTE some entries are ions or small molecules with the same heavy atoms, so the kit changes the "
            "model's input slightly to let it tell them apart\n"
        )
    )

    @functools.wraps(theirs)
    def forward(self, input_feature_dict, *words, **named):
        import torch

        s = theirs(self, f := input_feature_dict, *words, **named)
        if self.training or "asym_id" not in f or s.ndim != 2:
            return s
        chain, entry = (f["asym_id"].diff(prepend=f["asym_id"][:1]) != 0).cumsum(0), f["entity_id"]
        span = lambda among: [torch.searchsorted(among, chain, right=right) for right in (False, True)]
        tokens, atoms = span(chain), span(chain[f["atom_to_token_idx"]])
        sums = torch.nn.functional.pad(((f["ref_element"].argmax(1) + 100) ** 4).cumsum(0), (1, 0))
        small, formula = tokens[1] - tokens[0] <= MOST_TOKENS, (sums[atoms[1]] - sums[atoms[0]]) % PRIME
        first = entry.new_full((PRIME,), len(s)).scatter_reduce(0, formula, entry.masked_fill(~small, len(s)), "amin")
        later = small & (entry > first[formula])
        if not (s.is_cuda and torch.cuda.is_current_stream_capturing()):
            if not later.any():
                return s
            say_once()
        signs = (torch.arange(s.numel(), device=s.device).view(s.shape) ** 2 % PRIME) ** 2 % PRIME % 2 * 2 - 1
        # Add instead of scaling, since most channels can be zero.
        shift = (STEP * s.detach().square().mean(1, keepdim=True).sqrt() * signs).to(s.dtype)
        return torch.where(later[:, None], s + shift, s)

    return forward


def install(package: str, tag: str) -> None:
    autoload.patch_attr_at_import(
        f"{package}.model.modules.embedders",
        "InputFeatureEmbedder.forward",
        functools.partial(told_apart, tag=tag),
        tag=tag,
        name="like_ions",
        optional=True,
    )
