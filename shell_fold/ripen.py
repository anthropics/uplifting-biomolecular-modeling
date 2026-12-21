# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Refine per-chain trunk states by long recycling and cross-model guidance."""

import numpy as np
import torch

from . import faults


def pulled(pair, own, wanted, tokens):
    p, z = (x[:tokens, :tokens].flatten(0, 1).float() for x in (own.exp(), pair))
    slopes = torch.linalg.solve(p.T @ p + torch.diag(0.01 * p.sum(0) + 1), p.T @ z)
    return pair + (2 * (wanted.exp() - own.exp()) @ slopes).to(pair.dtype)


def ripen(engines, e, rng, passes=32):
    """Return each model's most confident trunk state for one chain of entity `e`."""
    L = len(engines[0].chains[e].sequence)

    def run(engine, copies, wanted=None):
        view = engine.view([(e, np.arange(L))] * copies, int(rng.integers(2**31)))
        for _ in range(0 if wanted is None else 4):
            view.recycle(1)
            view.state["pair"] = pulled(view.state["pair"], view.distogram()[0], wanted, view.tokens)
        view.recycle(passes if wanted is None else 8)
        logp, edges = view.distogram()
        near = (logp[:L, : view.tokens].exp().cpu().numpy() @ (np.r_[edges, 99] < 8.1)) * (
            np.abs(np.c_[:L] - np.r_[: view.tokens]) > 11
        )
        faults.check(near)
        return (
            near.reshape(L, copies, L).sum(1).max(1).mean(),
            {k: (v[:L, :L] if k == "pair" else v[:L]).clone() for k, v in view.state.items()},
            copies,
            logp,
        )

    runs = [[run(engine, 1 + n) for n in range(np.clip(1536 // L, 1, 3))] for engine in engines]
    runs[0] += [run(engines[0], *max(some, key=lambda r: r[0])[2:]) for some in runs[1:]]
    return [max(some, key=lambda r: r[0])[1] for some in runs]
