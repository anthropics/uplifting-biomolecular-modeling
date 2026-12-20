# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for find_sites: each method must rebuild a known shell from small groups of its chains."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("yaml")

import find_sites  # noqa: E402
import fold  # noqa: E402
import fold_shell  # noqa: E402
from sites import net  # noqa: E402
from sites.common import AXES2, AXES5, G, Chain, NoAnswer, Sample, angle_of, images, place, rotation, unit  # noqa: E402
from test_fold import read_option  # noqa: E402

TARGETS = fold.HERE / "shells" / "targets"
UNITS = np.loadtxt(fold.HERE / "tests" / "asymmetric_units.tsv", dtype=str, skiprows=2)
CODES = dict(rings="9I8E", patch="6HTX", tile="9EQW", pentamer="9C3J")


def target_of(method):
    return json.loads((TARGETS / f"{CODES[method]}.json").read_text())


def shell_of(method):
    rows = UNITS[UNITS[:, 0] == CODES[method], 1:].astype(float)
    return [
        Chain(c["entity"], ca, ca, ca, np.full(len(ca), 90.0))
        for i, c in enumerate(target_of(method)["classes"])
        for ca in images(rows[rows[:, 0] == i, 1:])
    ]


def cycle(kind, first, hand=1):
    following, chains = net.Net(hand).next[kind, 1], [first]
    while following[chains[-1]] != first:
        chains.append(following[chains[-1]])
    return chains


def about(axis):
    return [g for g in range(60) if np.allclose(G[g] @ axis, axis)]


def samples_of(method, confidence=0.8):
    shell, rng = shell_of(method), np.random.default_rng(0)
    if method == "rings":
        groups = [cycle(kind, first, hand=-1)[:5] for kind in ("ring", "trimer") for first in (0, 180)]
    elif method == "patch":
        groups = [[j for i in cycle("ring", 60) for j in cycle("dimer", i)]]
    elif method == "tile":
        groups = [[60 * c + g for c in range(2) for g in about(AXES2[0])]]
    else:
        three_folds = sorted(
            (g for g in range(60) if round(angle_of(G[g])) == 120),
            key=lambda g: np.linalg.norm(shell[120 + g].ca - shell[120].ca),
        )
        groups = [
            [60 * c + g for c in range(3) for g in about(AXES5[0])],
            [60 * c + g for c in (1, 2) for g in (0, *three_folds[:2])],
        ]
    motions = [(rotation(unit(rng.normal(size=3)), rng.uniform(0, 180)), rng.normal(size=3) * 50) for _ in groups]
    return [
        Sample(
            seed,
            [place(shell[i], motion) for i in rng.permutation(group)],
            confidence,
            confidence,
            np.full((15, 15), confidence),
        )
        for seed, (group, motion) in enumerate(zip(groups, motions))
    ]


def error(placed, method):
    """Return the largest unsuperposed RMSD from a known shell chain to its nearest rebuilt chain."""
    return max(
        min(
            np.sqrt(((images(new.ca) - old.ca) ** 2).sum(-1).mean(-1)).min()
            for new in placed
            if new.entity == old.entity
        )
        for old in shell_of(method)[::60]
    )


@pytest.mark.parametrize("method", CODES)
def test_the_shell_is_rebuilt(method):
    assert error(find_sites.METHODS[method].find(samples_of(method)), method) < 3.0


@pytest.mark.parametrize("method", CODES)
def test_predictions_without_confidence_give_no_answer(method):
    with pytest.raises(NoAnswer):
        find_sites.METHODS[method].find(samples_of(method, confidence=0.3))


@pytest.mark.parametrize("method", CODES)
def test_chains_that_do_not_touch_give_no_answer(method):
    samples = [
        s._replace(chains=[place(chain, (np.eye(3), 200.0 * i)) for i, chain in enumerate(s.chains)])
        for s in samples_of(method)
    ]
    with pytest.raises(NoAnswer):
        find_sites.METHODS[method].find(samples)


@pytest.mark.parametrize("method", CODES)
def test_window_sizes_are_those_of_the_targets(method):
    assert find_sites.window_size(shell_of(method)[::60]) == target_of(method)["U"]


@pytest.fixture
def run(tmp_path, monkeypatch):
    def start(*options, code=0, confidence=0.8):
        def run_model(command, env, folder):
            assert command[command.index("--use-msa-server") + 1] == "false" and "OPENFOLD3_OPT" not in env
            assert env["MODEL_OPT_LEVERS_OFF"] == "triatt_provider,trimul_provider,L7"
            (folder / "log.txt").write_text("the model's last line\n" + "[openfold3-opt] LEVER name=a\n" * 80)
            if "A12" in read_option(command, "--query-json")["queries"]:
                start.runner = read_option(command, "--runner-yaml")
                head = [
                    f"_atom_site.{name}"
                    for name in "group_PDB label_atom_id label_comp_id label_asym_id B_iso_or_equiv".split()
                ]
                atoms = [
                    f"ATOM {name} {fold.thread.T1[letter]} A{i + 1} 90 {x} {y} {z}"
                    for i, chain in enumerate(samples_of("patch")[0].chains)
                    for letter, (x, y, z) in zip(target_of("patch")["entities"][0]["seq"], chain.ca)
                    for name in fold.ATOMS[letter]
                ]
                (folder / "A12_seed_1_sample_1_model.cif").write_text(
                    "\n".join(head + [f"_atom_site.Cartn_{k}" for k in "xyz"] + atoms)
                )
                fold.write_json(
                    folder / "A12_seed_1_sample_1_confidences_aggregated.json",
                    dict(sample_ranking_score=confidence, iptm=confidence, chain_pair_iptm={}),
                )
            return code

        monkeypatch.setattr(fold, "run_model", run_model)
        monkeypatch.setattr(fold, "check_openfold_version", lambda kit: None)
        monkeypatch.setenv("OPENFOLD3_OPT", "big")
        monkeypatch.setenv("MODEL_OPT_LEVERS_OFF", "L7")
        return find_sites.main(
            [
                "--method", "patch", "--msa", str(TARGETS / "6HTX_Cp.a3m"), "--weights", __file__,
                "--out", str(tmp_path / "out"), *options,
            ]
        )

    return start


def test_the_result_is_a_target(run, tmp_path):
    assert run("--seed-offset", "10") == 0
    target, *_ = fold_shell.read_target(tmp_path / "out" / "target.json", None)
    assert np.abs(np.array(target["v"]) - target_of("patch")["v"]).max() < 3.0
    assert run.runner["experiment_settings"]["seeds"] == [111, 112, 113]


@pytest.mark.parametrize(
    "failure, code, words", [(dict(code=1), 1, "the model's last line"), (dict(confidence=0.3), 3, "No sites")]
)
def test_a_failed_run_writes_no_target(failure, code, words, run, tmp_path, capsys):
    assert run(**failure) == code
    assert words in capsys.readouterr().err and not (tmp_path / "out" / "target.json").exists()


def test_a_method_needs_its_number_of_proteins(run, capsys):
    with pytest.raises(SystemExit):
        run("--method", "pentamer")
    assert "3 different protein(s)" in capsys.readouterr().err
