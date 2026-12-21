# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from shell_fold import align, build, groups, library


def walk(n, seed):
    return np.cumsum(3.8 * groups.normal(np.random.default_rng(seed).standard_normal((n, 3))), 0)


def test_shape_or_sequence_finds_an_alignment_with_a_gap():
    y, (letters, others), kept = (
        walk(120, 0),
        np.random.default_rng(0).integers(20, size=(2, 120)),
        np.r_[10:50, 65:115],
    )
    for x, sure, own in (Rotation.random(rng=0).apply(y[kept]), 1, others), (walk(90, 1), 0.1, letters):
        chains = {"same": (y, letters), "longer": (walk(150, 2), np.resize(letters[::-1], 150))}
        found = align.align(x[:, None], np.full((90, 1), sure), align.profile(own[None, kept]), chains)
        assert (found["same"][2] == kept).mean() > 0.95 and found["same"][0] > 2 * found["longer"][0]


def test_a_shell_laid_on_another_lattice_keeps_its_spacing_and_is_recognised():
    chain = np.repeat((walk(40, 0) - walk(40, 0).mean(0))[:, None], 4, 1) + [0, 0, 130]
    shells = [old := chain @ library.places(3)[:, None].mT, *library.relaid([old], [0], 3, 7)]
    middles = [(x.mean((1, 2)) @ groups.rotations("I")).reshape(-1, 3) for x in shells]
    assert np.isclose(*(cKDTree(m).query(m, 2)[0][:, 1].mean() for m in middles), rtol=0.05)
    assert np.allclose(build.placed(shells[1][::-1] @ groups.rotations("I")[7], 7)[2], shells[1])


def test_a_rare_protein_takes_the_five_fold_place_and_none_is_seated_in_part():
    x, ops = 100 * library.places(4)[::-1, None, None, :, 2], groups.rotations("I")
    assert library.seats(np.ones((2, 1)), np.array([1, 3]), np.array([200, 200]), [x], ops)[-1].tolist() == [0, 0, 3]
    assert not len(library.seats(np.ones((1, 1)), np.array([3]), np.array([200]), [x], ops))
