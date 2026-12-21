# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fit four chain poses to the Caspar-Klug net of a T = 4 shell."""

from collections import namedtuple

import numpy as np
from scipy.spatial import ConvexHull

from .common import AXES2, AXES5, G, fit_poses, kabsch, landmarks, move, screw, unit

T = 4
# Predicted relative pose of two chains. `sense` is 1 for a counterclockwise rotation seen from outside, else -1.
Step = namedtuple("Step", "kind sense ring_size motion outward pair", defaults=[None])


def key(kind, sense):
    return kind, 1 if kind == "dimer" else sense


class Net:
    def __init__(self, hand):
        V = self.vertices = np.concatenate([AXES5, AXES2])
        left = {}
        for a, b, c in ConvexHull(V).simplices.tolist():
            if np.cross(V[b] - V[a], V[c] - V[a]) @ (V[a] + V[b] + V[c]) < 0:
                b, c = c, b
            left[a, b], left[b, c], left[c, a] = c, a, b

        def neighbours(v, w):
            return dict(trimer=(w, left[v, w]) if hand > 0 else (left[w, v], v), dimer=(w, v), ring=(v, left[v, w]))

        turned = [np.linalg.norm((V @ g.T)[:, None] - V[None], axis=-1).argmin(1).tolist() for g in G]
        edges, queue = [], [min(left)]
        for v, w in queue:  # Walk edges breadth first from a pentamer so the asymmetric unit stays connected.
            if (v, w) not in edges:
                edges += [(image[v], image[w]) for image in turned]
                queue += neighbours(v, w).values()
        self.next = {}
        for kind in ("dimer", "ring", "trimer"):
            forward = np.array([edges.index(neighbours(*edge)[kind]) for edge in edges])
            self.next[key(kind, 1)], self.next[key(kind, -1)] = forward, np.argsort(forward)
        self.triangles = [(v, w, left[v, w] if hand > 0 else left[w, v]) for v, w in edges[::60]]
        self.ring_sizes = [5 if v < len(AXES5) else 6 for v, _ in edges[::60]]


def hands(steps):
    """Return each `Net` handedness that gives a distinct shell for these steps."""
    return (1, -1) if len({step.kind for step in steps}) == 3 else (1,)


def assign(steps, net, where=None):
    """Return `fit_poses` terms: the predicted relations between each chain and its neighbors."""
    terms, where = {}, where or {}
    for c in range(T):
        for name, neighbour in net.next.items():
            alike = [s for s in steps if key(s.kind, s.sense) == name]
            placed = [s for s in alike if s.pair and all(i in where for i in s.pair)]
            use = [s for s in placed if where[s.pair[0]] // 60 == c and neighbour[where[s.pair[0]]] == where[s.pair[1]]]
            if name[0] == "ring":
                use = (
                    use
                    or [s for s in alike if s.ring_size == net.ring_sizes[c]]
                    or [s for s in alike if s.ring_size == 0]
                )
            if alike:
                terms[c, name] = (c, *divmod(int(neighbour[60 * c]), 60), [s.motion for s in use or alike])
    return terms


def fit(steps, reference, net, where=None):
    """Fit the four poses of the centered reference chain and return them with the RMS error.

    `steps` must have at least two distinct `kind` values.
    """
    feet = {}
    for step in steps:
        turn = screw(reference.ca, move(reference.ca, step.motion))
        feet.setdefault(step.kind, []).append(turn.point - (turn.point @ turn.axis) * turn.axis)
    kinds = [kind for kind in ("ring", "dimer", "trimer") if kind in feet]
    on_chain = np.array([np.mean(feet[kind], 0) for kind in kinds])
    outward = unit(np.mean([step.outward for step in steps], 0))
    terms, fits = assign(steps, net, where), []
    for scale in (1.0, 0.85, 1.2):
        start = []
        for v, w, x in net.vertices[np.array(net.triangles)]:
            axes = np.array([dict(ring=v, dimer=unit(v + w), trimer=unit(v + w + x))[kind] for kind in kinds])
            on_net = scale * np.linalg.norm(on_chain[0] - on_chain[1]) / np.linalg.norm(axes[0] - axes[1]) * axes
            start.append(
                kabsch(
                    np.vstack([on_chain, on_chain.mean(0) + 25.0 * outward]),
                    np.vstack([on_net, on_net.mean(0) + 25.0 * unit(on_net.mean(0))]),
                )
            )
        fits.append(fit_poses(start, terms, [landmarks(reference)] * T, 1500))
        if fits[-1][1] < 1.0:
            break
    return min(fits, key=lambda result: result[1])
