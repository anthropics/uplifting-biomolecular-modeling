# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Choose a symmetry group and copy counts by folding chains next to their copies."""

import numpy as np

from . import axes, nets, notes, search, stretches
from .engines import SIZES

# Offsets subtracted from a shell's score, by assembly kind.
HANDICAPS = dict(T=0.08, O=0.02, C=0.02, D=0.06, H=0.02, net=-0.02, pairs=-0.08)


def near(value, expected, spread):
    return -3.5 * np.log1p((np.log(value / expected) / spread) ** 2 / 6) - np.log(spread)


def net(seen, e, rng):
    w, sizes = seen.w * seen.own, np.array([len(ca) for ca in seen.ca])
    f, main = axes.fitted(w[e], seen.A, seen.B, seen.ca[e], 3, 5.55, rng), np.arange(len(sizes)) == e
    # Rotations cannot determine T, so guess it from the fold.
    phage = f.area > 1690 and 0.24 < seen.helical[e] < 0.52 and sizes[e] < 490
    usual = 7 if phage else 4 if seen.helical[e] > 0.3 else 3
    large, angle, shown = ~main & (sizes > 0.7 * sizes[e]), seen.angle[w.argmax(1)], axes.clear(w.max(1))
    fivefold = ~main & np.where(shown > 0.35, (angle < 83) & ((angle > 67) | large & (angle > angle[e] - 6)), large)
    forms = [
        (np.log(5) * (T == usual), "I", np.where(fivefold, 1, T - main * (fivefold & large).any())) for T in (4, 3, 7)
    ]
    # Keep the search from mistaking these T = 3 copy counts for T = 4 with a penton.
    if nets.plan("I", seen.lengths, three := forms[1][2])[0] == 4:
        three[three == 3] = 2
    dimers = shown[e] * (angle[e] > 162 and f.area < 1690)
    return f.odds + 4.5 * phage * f.main + 4 * dimers + large @ (5 * fivefold * shown - 3) - 1, forms


def kinds(seen, relatives, rng):
    """Yield (assembly kind, log-odds, forms), where a form is (log-odds, group, copies)."""
    w, sizes, ones = seen.w, np.array([len(ca) for ca in seen.ca]), np.ones(len(seen.ca), int)
    fit, longest = lambda p, n: axes.fitted(w, seen.A, seen.B, np.concatenate(seen.ca), p, n, rng), sizes.argmax()
    capsid = -1.3 * np.log(np.clip(relatives[longest], 100, 3000) / 600)
    # Use axis orders just below 4 and 5, since predicted rotations are slightly too large.
    for group, n, odds in ("T", 3, -2), ("O", 3.9, -2), ("I", 4.85, capsid):
        yield group, fit(3, n).odds + odds, [(0, group, ones)]
    for e in np.flatnonzero(sizes >= min(70, sizes.max())):
        odds, forms = net(seen, e, rng)
        yield "net", odds + capsid, forms
    for group, p, least, odds in (
        ("C", 0, 9, lambda f: f.odds - 0.5),
        ("D", 2, 5, lambda f: f.odds - 2.5 - 1.5 * np.log(np.clip(f.n / 6, 1, 5))),
    ):
        f = max((fit(p, n) for n in (5, 6, 7, 8, 9, 10, 12, 15, 20, 27, 36)), key=odds)
        if p or f.n > least - 0.5:
            forms = [
                (2 * (n == 12 and not p) - np.log(n) + near(n, f.n, 0.06), f"{group}{n}", ones)
                for n in range(least, 61)
            ]
            yield group, odds(f), forms
    free, copies, screws = (
        7 * w.max() - 0.5,
        1 + (np.arange(len(ones)) == longest),
        w**2 @ axes.clear(seen.screw, 8) / np.linalg.norm(w),
    )
    yield (
        "pairs",
        free + 4 * np.log(sizes.max() / 350) + capsid - 2 * sum(sizes > 0.7 * sizes.max()),
        [(0, "I", copies)],
    )
    yield "H", free - 1.5 * np.log(sizes.sum() / 350) + 9 * screws, [(0, "H", ones)]


def options(found):
    """Return (log-odds, kind, group, copies) for all forms, most likely first."""
    best, out = max(odds for _, odds, _ in found), []
    for kind, odds, forms in found:
        shares, names, copies = map(np.array, zip(*forms))
        odds = shares - shares.max() - 2 * np.arcsinh((best - odds) / 2)
        out += zip(odds, [kind] * len(forms), names.tolist(), copies.tolist())
    return sorted(out, key=lambda option: -option[0])


def rivals(options, within=2.8):
    return sorted(
        {option[1]: option for option in options[::-1] if option[0] > options[0][0] - within}.values(), reverse=True
    )[:3]


def merit(shell, kind):
    return 20 * (
        shell.score + 0.06 * np.log(shell.contacts.sum() / len(shell.plddt) / 3 + 0.01) - HANDICAPS.get(kind, 0) - 0.68
    )


class Scout(search.Search):
    def __init__(self, engines, seed=0):
        super().__init__(engines, "C1", [1] * len(engines[0].chains), seed)

    def probe(self, engine, tokens):
        crop = self.look(engine, stretches.cut(self.unit, tokens, 1, self.rng), 3)
        return [stretches.read(crop, np.float32(y)) for y in self.free(crop, 14)]

    def probes(self, count):
        L, folds = len(self.unit.ca), []
        for k, engine in enumerate(self.engines):
            tokens = next(
                n for n in SIZES if n >= np.clip(min(1.5 * L + 200, L + 450), search.BALL, engine.most_tokens)
            )
            for _ in range(max(2, round((4 if k else count) * search.BALL / tokens)) * (tokens > L + 200)):
                folds += self.attempt(self.probe, engine, tokens) or []
        return folds

    def read(self, folds):
        if not folds:
            raise RuntimeError(
                "Could not fold the proteins together to choose a symmetry. Set 'group' and "
                "'copies' in the target file."
            )
        entities, fits = self.unit.entities, sum(len(c.sequence) for c in self.chains) <= self.engines[0].most_tokens
        found = kinds(
            axes.interfaces(self.unit, folds), [len(self.engines[0].whole[e]["msa"]) for e in entities], self.rng
        )
        found = options([kind for kind in found if fits or kind[0] != "H"])
        return [
            (*option, [dict(zip(entities, copies)).get(e, max(copies)) for e in range(len(self.chains))])
            for *option, copies in found
        ]

    def choose(self):
        """Return symmetry options, running more folds if the first ones are ambiguous."""
        if len(rivals(self.read(folds := self.probes(12)), 3.5)) > 1:
            self.known = self.ripened(self.unit.entities)
            folds, self.known = folds + self.probes(24), {}
        return self.read(folds)

    def predict(self, options, searching, predicted):
        best, helix = (-np.inf, None, None), None
        for odds, kind, *symmetry in rivals(options):
            if odds > best[0]:
                notes.show(f"Trying group {symmetry[0]} with copies {symmetry[1]}...")
                new = searching(*symmetry)
                if result := self.attempt(predicted, new):
                    odds += max(
                        merit(shell, kind) for shell in [result[1], *(new.ranked()[:1] if kind == "net" else ())]
                    )
                    best = max(best, (odds, tuple(symmetry), result), key=lambda b: b[0])
                    helix = result if kind == "H" else helix
                new.alone = {}  # Clear `alone` to free GPU memory for the next search.
        if not (result := best[2]):
            raise SystemExit(
                "The search failed for every likely symmetry (group, copies): "
                f"{[option[2:] for option in rivals(options)]}"
            )
        group, copies = best[1]
        # Replace a low-scoring shell with a confident helix.
        # Shells whose largest copy count is 2 can score low even when correct.
        if (
            group in ("T", "O", "I")
            and max(copies) != 2
            and merit(result[1], group) < -2
            and any(kind == "H" and odds > -3.5 for odds, kind, *_ in options)
        ):
            notes.show("Comparing the shell with a helix...")
            helix = helix or self.attempt(predicted, searching("H", [1] * len(copies)))
            if (
                helix
                and helix[1].score >= 0.6
                and merit(helix[1], "H")
                > 0.5 + max(merit(shell, group) for shell in [result[1], *result[0].ranked()[:1]])
            ):
                group, copies, result = "H", [1] * len(copies), helix
        self.chosen = list(
            {str(symmetry): symmetry for symmetry in [(group, copies), *(option[2:] for option in options)]}.values()
        )
        notes.say(
            f"Group {group} with copies {copies} is a guess and may be wrong even if the score is high. T numbers and "
            "ring sizes are especially uncertain. Set 'group' and 'copies' if you know them."
        )
        return result
