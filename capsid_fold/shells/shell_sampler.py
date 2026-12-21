# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Diffusion sampler for an icosahedral shell of 60 x k chains, denoised in windows of chains.

A class is one of the k asymmetric-unit chains with its 60 symmetric copies. A state is a list of
[60, atoms, 3] tensors, one per class.
"""

from types import SimpleNamespace

import numpy as np
import torch

from geometry import PHI, asymmetry, closure, icosahedral_group, rotation, window_kinds
from third_party.openfold3.shell_steps import add_noise, denoise_posed, noise_schedule, take_step

START = 400.0  # Initial noise level, in Angstrom.
JUDGED = 220.0  # Starts are ranked by window disagreement at or below this noise level.
RELEASE = 100.0  # Exact symmetry is imposed down to this level.
FREE = 10.0  # Chain centers are held on their sites down to this level, except in SixChainSampler.
SYMMETRIC_WINDOWS = 2
TOKENS_PER_CALL = 12 * 3114
# A point whose 60 images are evenly spaced at radius 105 A, and its mirror image.
EVEN_SITES = ((-30.581223, 27.487, 96.613945), (-40.852577, 54.37776, 79.99454))


class ShellSampler:
    """Sample an icosahedral shell using one denoiser per window kind.

    Each denoiser takes x [windows, atoms, 3], with chains ordered by entity, and the noise level.
    """

    def __init__(self, target, atom_names, denoisers, device, steps=200, rotations=None):
        self.device, self.entity = device, [c["entity"] for c in target["classes"]]
        self.classes_of = [[i for i, ce in enumerate(self.entity) if ce == e] for e in range(len(atom_names))]
        self.offset = [60 * self.classes_of[e].index(i) for i, e in enumerate(self.entity)]
        self.atoms = [len(names) for names in atom_names]
        self.ca = [[j for j, name in enumerate(atom_names[e]) if name == "CA"] for e in self.entity]
        self.kinds = [
            SimpleNamespace(**kind, denoise=denoise, per_call=max(1, TOKENS_PER_CALL // kind["tokens"]))
            for kind, denoise in zip(window_kinds(target), denoisers, strict=True)
        ]
        G = self.rotations = icosahedral_group() if rotations is None else rotations
        self.G = torch.tensor(G.astype(np.float32), device=device)
        self.product = torch.tensor(np.abs((G[:, None] @ G)[:, :, None] - G).sum((3, 4)).argmin(2), device=device)
        self.sites = [
            torch.einsum("kab,b->ka", self.G, v)
            for v in torch.tensor(np.asarray(target["v"], np.float32), device=device)
        ]
        levels = noise_schedule(steps)
        start, release = int(np.argmax(levels <= START)), int(np.argmax(levels <= RELEASE))
        levels = torch.tensor(levels, dtype=torch.float32, device=device)
        self.symmetric_levels, self.free_levels = levels[start : release + 1], levels[release:]

    def noise(self, gen, symmetric):
        if symmetric:
            return [
                torch.einsum("kab,nb->kna", self.G, torch.randn(self.atoms[e], 3, generator=gen, device=self.device))
                for e in self.entity
            ]
        return [torch.randn(60, self.atoms[e], 3, generator=gen, device=self.device) for e in self.entity]

    def distances(self, centres, core):
        core_centres = torch.stack([centres[self.entity[i]][chains] for i, chains in core.items()], 1)
        distances = [
            torch.cdist(core_centres.reshape(-1, 3), c).reshape(len(core_centres), len(core), -1).min(1).values
            for c in centres
        ]
        for i, chains in core.items():
            distances[self.entity[i]].scatter_(1, chains[:, None], -1.0)
        return distances

    def denoise_windows(self, kind, x, gs, t, gen):
        n, core = len(gs), {i: self.offset[i] + gs for i in kind.core}
        chains = [torch.cat([x[i] for i in classes], 0) for classes in self.classes_of]
        if kind.fixed:
            members = [
                torch.stack([self.offset[i] + self.product[gs, h] for i, h in kind.fixed if i in classes], 1)
                for classes in self.classes_of
            ]
        else:
            members = [
                distance.argsort(1)[:, :copies].gather(
                    1, torch.rand(n, copies, generator=gen, device=self.device).argsort(1)
                )
                for distance, copies in zip(self.distances([v.mean(1) for v in chains], core), kind.copies)
            ]
        parts = []
        for first in range(0, n, kind.per_call):
            window = torch.cat([v[m[first : first + kind.per_call]].flatten(1, 2) for v, m in zip(chains, members)], 1)
            parts.append(denoise_posed(kind.denoise, window, t, gen))
        by_entity = torch.cat(parts, 0).split([copies * atoms for copies, atoms in zip(kind.copies, self.atoms)], 1)
        estimates = [v.reshape(n, copies, -1, 3).contiguous() for v, copies in zip(by_entity, kind.copies)]
        rows = torch.arange(n, device=self.device)
        return (
            members,
            estimates,
            {
                i: estimates[self.entity[i]][rows, (members[self.entity[i]] == c[:, None]).float().argmax(1)]
                for i, c in core.items()
            },
        )

    def denoise_all(self, x, t, gen):
        results = [self.denoise_windows(kind, x, torch.arange(60, device=self.device), t, gen) for kind in self.kinds]
        cores = {i: v for _, _, core in results for i, v in core.items()}
        return results, [cores[i] for i in range(len(x))]

    def symmetric_estimate(self, x, t, gen):
        results, disagreement, rows = [], [], torch.arange(SYMMETRIC_WINDOWS, device=self.device)[:, None]
        for kind in self.kinds:
            gs = torch.randperm(60, generator=gen, device=self.device)[:SYMMETRIC_WINDOWS]
            members, estimates, core = self.denoise_windows(kind, x, gs, t, gen)
            results.append(
                (members, estimates, {i: torch.einsum("wna,wac->wnc", v, self.G[gs]) for i, v in core.items()})
            )
        average = {i: v.mean(0) for _, _, own in results for i, v in own.items()}
        for kind, (members, estimates, own) in zip(self.kinds, results):
            total = torch.zeros(SYMMETRIC_WINDOWS, device=self.device)
            for classes, m, v in zip(self.classes_of, members, estimates):
                cores = torch.stack([own.get(i, average[i].expand(SYMMETRIC_WINDOWS, -1, -1)) for i in classes], 1)
                total += (
                    ((torch.einsum("wsna,wsac->wsnc", v, self.G[m % 60]) - cores[rows, m // 60]) ** 2)
                    .sum(-1)
                    .mean(-1)
                    .sqrt()
                    .sum(1)
                )
            disagreement.append(float((total / max(1, sum(kind.copies) - len(own))).mean()))
        return [torch.einsum("kab,nb->kna", self.G, average[i]) for i in range(len(x))], float(np.mean(disagreement))

    def free_estimate(self, x, t, gen):
        (results, cores), centres = self.denoise_all(x, t, gen), []
        for e, classes in enumerate(self.classes_of):
            held = torch.cat([members[e].reshape(-1) for members, _, _ in results])
            seen = torch.cat([estimates[e].mean(2).reshape(-1, 3) for _, estimates, _ in results])
            centres.append(
                torch.zeros(60 * len(classes), 3, device=self.device).index_put_((held,), seen, accumulate=True)
                / torch.bincount(held)[:, None]
            )
        return [
            v + (centres[e][o : o + 60] - v.mean(1))[:, None, :] for v, e, o in zip(cores, self.entity, self.offset)
        ], None

    def hold(self, estimate, sites, sigma):
        return (
            [v + (s[:, None, :] - v.mean(1, keepdim=True)) for v, s in zip(estimate, sites)]
            if sigma > FREE
            else estimate
        )

    def run(self, x, sites, gen, symmetric):
        levels, judged = self.symmetric_levels if symmetric else self.free_levels, []
        for sigma, sigma_next in zip(levels[:-1], levels[1:]):
            noisy, t = add_noise(x, self.noise(gen, symmetric), sigma, sigma_next)
            estimate, disagreement = (self.symmetric_estimate if symmetric else self.free_estimate)(noisy, t, gen)
            if symmetric and float(sigma) <= JUDGED:
                judged.append(disagreement)
            x = take_step(noisy, self.hold(estimate, sites, float(sigma)), t, sigma_next)
        return x, judged

    def starts(self, seed, n):
        return [(seed * 1000 + j, self.sites) for j in range(n)]

    def sample(self, seed, starts=16):
        """Run the symmetric phase from several starts and finish the one whose windows agree best."""

        def start(start_seed, sites):
            gen = torch.Generator(device=self.device).manual_seed(start_seed)
            x = [s[:, None, :] + self.symmetric_levels[0] * d for s, d in zip(sites, self.noise(gen, True))]
            x, judged = self.run(x, sites, gen, symmetric=True)
            return float(np.mean(judged)), start_seed, sites, x

        _, start_seed, sites, x = min((start(*s) for s in self.starts(seed, starts)), key=lambda s: s[0])
        return self.run(
            x, sites, torch.Generator(device=self.device).manual_seed(start_seed + 500000), symmetric=False
        )[0]

    def rank_score(self, x):
        gen = torch.Generator(device=self.device).manual_seed(12345)
        for sigma in (2.0, 5.0):  # The first pass only advances the RNG and is kept for reproducibility.
            noisy = [v + sigma * d for v, d in zip(x, self.noise(gen, False))]
            _, core = self.denoise_all(noisy, torch.tensor(sigma, device=self.device), gen)
        moved = float(
            torch.cat([((a - b) ** 2).sum(-1)[:, ca].reshape(-1) for a, b, ca in zip(core, x, self.ca)]).mean().sqrt()
        )
        return asymmetry([v[:, ca].cpu().numpy() for v, ca in zip(x, self.ca)], self.rotations) + 5.0 * moved


class SixChainSampler(ShellSampler):
    def __init__(self, target, atom_names, denoisers, device, steps=200):
        # The same 60 rotations as `icosahedral_group`, but results depend on this order.
        rotations = closure(
            [rotation((0, 1, PHI), 2 * np.pi / 5), rotation((1, 1, 1), 2 * np.pi / 3)], lambda a, g: a @ g
        )
        super().__init__(dict(target, v=EVEN_SITES), atom_names, denoisers, device, steps, rotations)
        self.kinds[0].per_call = 12

    def starts(self, seed, n):
        return [(seed * 1000 + j, [sites]) for sites in self.sites for j in range((n + 1) // 2)]

    def distances(self, centres, core):
        return [torch.cdist(centres[0], centres[0])[core[0]]]

    def hold(self, estimate, sites, sigma):
        centres_at_start = [s[:, None, :].expand_as(v).contiguous().mean(1) for v, s in zip(estimate, sites)]
        return super().hold(estimate, centres_at_start, sigma) if sigma > RELEASE else estimate

    def free_estimate(self, x, t, gen):
        return self.denoise_all(x, t, gen)[1], None
