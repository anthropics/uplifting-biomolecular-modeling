"""Speculative sampling rules, as in Leviathan et al. 2023, Chen et al. 2023.

p and q are the target and draft probabilities after temperature, top-k and top-p.
"""

import torch


def accepted_prefix(p_rows, q_rows, drafts, u) -> int:
    """Count the leading draft tokens that are accepted."""
    n = int(drafts.numel())
    if n == 0:
        return 0
    idx = drafts.view(n, 1)
    p_sel = p_rows.double().gather(-1, idx)[:, 0]
    q_sel = q_rows.double().gather(-1, idx)[:, 0]
    acc = (u.double() * q_sel < p_sel).tolist()
    k = 0
    for a in acc:
        if not a:
            break
        k += 1
    return k


def greedy_prefix(p_rows, drafts) -> int:
    n = int(drafts.numel())
    if n == 0:
        return 0
    same = (p_rows.argmax(-1) == drafts).tolist()
    k = 0
    for s in same:
        if not s:
            break
        k += 1
    return k


def residual(p_row, q_row):
    """Return the distribution to sample from after a rejection, and the rejection probability."""
    r = torch.clamp(p_row.double() - q_row.double(), min=0.0)
    s = float(r.sum())
    if s <= 0.0:
        p = p_row.double()
        return p / p.sum(), 0.0
    return r / s, s


def acceptance_probability(p_row, q_row) -> float:
    return float(torch.minimum(p_row.double(), q_row.double()).sum())


def emitted_distribution(p_row, q_row):
    p, q = p_row.double(), q_row.double()
    acc = torch.minimum(p, q)
    rej_mass = 1.0 - float(acc.sum())
    res, _ = residual(p, q)
    return acc + rej_mass * res


def draw(probs_row, generator=None):
    return int(torch.multinomial(probs_row.double(), 1, generator=generator))
