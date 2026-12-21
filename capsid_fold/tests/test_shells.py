# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for fold_shell.py and its sampler."""

import json
import sys

import numpy as np
import pytest

import fold
import fold_shell
import geometry
from test_fold import read_option

TARGETS = fold_shell.HERE / "targets"
TOY = dict(
    entities=[dict(name="A", seq="GAG"), dict(name="B", seq="AA")],
    classes=[dict(entity=0), dict(entity=1), dict(entity=0)],
    v=[[15, 92, 111], [14, 122, 73], [28, 105, 94]],
    U=[5, 3],
)
ATOM_NAMES = [[a for letter in entity["seq"] for a in fold.ATOMS[letter]] for entity in TOY["entities"]]
N_ATOMS = 60 * (13 + 10 + 13)


@pytest.fixture
def argv(tmp_path, monkeypatch):
    monkeypatch.setattr(fold.importlib.metadata, "version", lambda name: "0.4.1")
    (tmp_path / "weights.pt").touch()

    def make(*options, **changes):
        (tmp_path / "toy.json").write_text(json.dumps(TOY | changes))
        for entity in TOY["entities"]:
            (tmp_path / f"toy_{entity['name']}.a3m").write_text(
                f">query\n{entity['seq']}\n>hit\n-{entity['seq'][1:]}\n"
            )
        return [
            "--target",
            str(tmp_path / "toy.json"),
            "--out",
            str(tmp_path / "out"),
            "--weights",
            str(tmp_path / "weights.pt"),
            *options,
        ]

    return make


def test_the_rotations_are_a_group_in_the_order_of_the_reported_runs():
    G = geometry.icosahedral_group()
    assert G.shape == (60, 3, 3) and np.allclose(np.linalg.det(G), 1)
    assert np.abs((G[:, None] @ G[None])[:, :, None] - G).max((3, 4)).min(2).max() < 1e-9
    assert [round(np.degrees(np.arccos((np.trace(g) - 1) / 2))) for g in G[:6]] == [0, 72, 72, 144, 120, 120]


@pytest.mark.parametrize(
    "pdb, chains, residues",
    [
        ("6HTX", 240, 36240),
        ("9I8E", 240, 66720),
        ("9EQW", 120, 60000),
        ("9C3J", 180, 40500),
        ("9BC8_cargo", 480, 67680),
    ],
)
def test_each_target_gives_a_complete_job(pdb, chains, residues, argv, monkeypatch):
    monkeypatch.setenv("OPENFOLD3_OPT", "exact")
    args = fold_shell.parse_args(argv("--target", str(TARGETS / f"{pdb}.json")))
    (trunk, trunk_env, _), *_, (_, sampler_env, _) = fold_shell.prepare(args)
    lengths = [len(args.target["entities"][c["entity"]]["seq"]) for c in args.target["classes"]]
    assert (60 * len(lengths), 60 * sum(lengths)) == (chains, residues)
    query = read_option(trunk, "--query-json")["queries"]["window"]["chains"]
    assert [len(entity["chain_ids"]) for entity in query] == args.target["U"]
    assert trunk[trunk.index("--use-msa-server") + 1] == "false"
    assert trunk_env["OPENFOLD3_OPT"] == args.mode and "OPENFOLD3_OPT" not in sampler_env


def test_an_alignment_alone_gives_windows_of_six_chains(argv, tmp_path):
    args = fold_shell.parse_args(argv("--msa", str(tmp_path / "toy_A.a3m"))[2:])
    fold_shell.prepare(args)
    assert args.target == dict(entities=[dict(seq="GAG")], classes=[dict(entity=0)], U=[6]) and args.seeds == [0, 1, 2]


@pytest.mark.parametrize("score, code", [(3.0, 0), (9.0, 3)])
def test_six_chain_windows_warn_of_a_poor_rank_score(score, code, argv, tmp_path, monkeypatch):
    monkeypatch.setattr(
        fold,
        "run_model",
        lambda *_: np.savez(tmp_path / "out" / "seed_0.npz", xyz=np.zeros((60 * 13, 3)), rank_score=score),
    )
    assert fold_shell.main(argv("--msa", str(tmp_path / "toy_A.a3m"), "--seeds", "0")[2:]) == code


@pytest.mark.parametrize(
    "changes, words",
    [
        (dict(U=[1, 3]), "'U' must"),
        (dict(U=[20, 7]), "'U' must"),
        (dict(v=[[1, 2, 3]]), "'v' must"),
        (dict(classes=[dict(entity=0)] * 3), "every entity"),
        (dict(classes=[{}]), "not a valid target file"),
        (dict(classes=[dict(entity=0)] * 2 + [dict(entity=1, window=[[2, 0], [0, 0]])]), "'window' must"),
        (dict(entities=[dict(name="A", seq="GGG"), TOY["entities"][1]]), "No alignment has"),
    ],
)
def test_a_bad_target_is_refused(changes, words, argv, capsys):
    with pytest.raises(SystemExit) as stop:
        fold_shell.parse_args(argv(**changes))
    assert stop.value.code == 2 and words in capsys.readouterr().err


@pytest.mark.parametrize(
    "write",
    [
        lambda path: fold.write_cif(path, np.zeros((30, 4, 3)), "G", "x"),
        lambda path: fold_shell.write_cif(path, np.zeros((99, 3)), TOY),
    ],
)
def test_a_write_that_breaks_off_leaves_no_shell(write, tmp_path):
    with pytest.raises((IndexError, ValueError)):
        write(tmp_path / "a.cif")
    assert not (tmp_path / "a.cif").exists()


def test_what_a_target_ignores_gets_a_warning(argv, tmp_path, capsys):
    for path in TARGETS.glob("*.json"):
        fold_shell.read_target(path, None)
    assert not capsys.readouterr().err
    changes = dict(
        entities=[TOY["entities"][0], dict(name="B", seq="AG", msa=None)],
        classes=[*TOY["classes"][:2], dict(entity=0, windows=[])],
        template="a.tsv",
    )
    fold_shell.parse_args(argv("--msa", str(tmp_path / "toy_A.a3m"), "--msa", str(tmp_path / "toy_B.a3m"), **changes))
    assert (
        ".json: template, windows" in (said := capsys.readouterr().err) and "Ignoring the alignment for AA..." in said
    )


@pytest.mark.parametrize("scores, code", [([3.5, 3.1, 3.3, 3.2], 0), ([3.5, 3.1], 1), ([9.5, 6.1, 8.3, 7.2], 3)])
def test_the_lowest_rank_score_of_a_complete_run_is_chosen(scores, code, argv, tmp_path, monkeypatch):
    def run_model(command, env, folder):
        (folder / "log.txt").touch()
        for seed, score in enumerate(scores if "sample" in command else []):
            np.savez(folder / f"seed_{seed}.npz", xyz=np.full((N_ATOMS, 3), seed), rank_score=score)
        return 0

    monkeypatch.setattr(fold, "run_model", run_model)
    assert fold_shell.main(argv()) == code and (tmp_path / "out" / "chosen.cif").exists() == (code != 1)
    if code == 0:
        rows = [
            line.split()
            for line in (tmp_path / "out" / "chosen.cif").read_text().splitlines()
            if line.startswith("ATOM")
        ]
        assert len(rows) == N_ATOMS and {row[10] for row in rows} == {"1.000"}
        assert list({row[6]: row[7] for row in rows}.values()) == ["1"] * 60 + ["2"] * 60 + ["1"] * 60


def test_the_trunk_is_refused_without_the_kits_start_up_hook(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import model_steps

    monkeypatch.delitem(sys.modules, "openfold3_opt._autoload", raising=False)
    with pytest.raises(SystemExit, match="kit is not installed"):
        model_steps.save_trunk(tmp_path)


def test_the_sampler_puts_every_chain_on_its_site():
    torch = pytest.importorskip("torch")
    from shell_sampler import ShellSampler

    def shrink_each_chain_to_a_point(x, t):
        return torch.cat([chain.mean(1, keepdim=True).expand_as(chain) for chain in x.split([13] * 5 + [10] * 3, 1)], 1)

    sampler = ShellSampler(TOY, ATOM_NAMES, [shrink_each_chain_to_a_point], "cpu")
    x = [
        sites[:, None] + d
        for sites, d in zip(sampler.sites, sampler.noise(torch.Generator().manual_seed(0), symmetric=True))
    ]
    for estimate in (sampler.symmetric_estimate, sampler.free_estimate):
        for chain, point in zip(x, estimate(x, torch.tensor(1.0), torch.Generator().manual_seed(1))[0]):
            assert torch.allclose(point, chain.mean(1, keepdim=True).expand_as(chain), atol=1e-3)
    # The windows agree.
    assert sampler.symmetric_estimate(x, torch.tensor(1.0), torch.Generator().manual_seed(1))[1] < 1e-2
    x = sampler.sample(seed=0, starts=2)
    assert np.isfinite(sampler.rank_score(x))
    # Loose tolerance because small chains drift once free (shell radius 145 A).
    for chain, sites in zip(x, sampler.sites):
        assert (chain.mean(1) - sites).norm(dim=-1).mean() < 60 and chain.std(1).max() < 0.1


def test_the_six_chain_sampler_starts_from_both_mirror_images():
    torch = pytest.importorskip("torch")
    from shell_sampler import SixChainSampler

    sampler = SixChainSampler(
        dict(entities=TOY["entities"][:1], classes=[dict(entity=0)], U=[6]),
        ATOM_NAMES[:1],
        [lambda x, t: x],
        "cpu",
        steps=20,
    )
    (_, [one]), (_, [other]) = sampler.starts(seed=0, n=2)
    assert torch.allclose(one.norm(dim=-1), torch.tensor(105.0))
    assert torch.cdist(one, -other).min(1).values.max() < 0.5 < 5 < torch.cdist(one, other).min()
    assert sampler.sample(seed=0, starts=2)[0].shape == (60, 13, 3)
