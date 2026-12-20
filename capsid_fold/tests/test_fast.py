# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for fold_fast.py, using a stub denoiser that fits the template to each window."""

import sys
import types

import numpy as np
import pytest

import fold_fast
from capsid_fast import sampler
from capsid_template import thread
from capsid_window.windows import kabsch, site_group

SITES = np.loadtxt(fold_fast.HERE / "data" / "sites.tsv", dtype=np.float32)
ROTATIONS = np.float32(site_group(SITES)[0]).swapaxes(1, 2)
PATCH = np.array(
    [
        [r["atoms"]["CA"] for r in chain]
        for chain in thread.read_structure(fold_fast.HERE / "data" / "template.cif").values()
    ]
)
WINDOW = [0, 19, 35, 12, 26]  # Capsid sites of the template's five chains.


def denoise(windows, sigma):
    fits = [kabsch(PATCH.reshape(-1, 3), window.reshape(-1, 3)) for window in windows.swapaxes(2, 3)]
    return np.float32([PATCH @ R.T + t for R, t, _ in fits]).swapaxes(2, 3)


def test_a_patch_finds_its_sites_even_with_a_misplaced_chain():
    rng = np.random.default_rng(0)
    patch = PATCH @ sampler.random_rotations(1, rng) + 50
    assert sampler.match(patch, SITES[0], ROTATIONS, rng).tolist() == WINDOW
    patch[4] = patch[1, ::-1] + 5
    found = sampler.match(patch, SITES[0], ROTATIONS, rng).tolist()
    assert found[:4] == WINDOW[:4] and len(set(found)) == 5


def test_packing_prefers_the_right_orientation():
    centre = PATCH[0].mean(0)
    wrong = (PATCH[0] - centre) @ sampler.random_rotations(3, np.random.default_rng(0)) + centre
    right, *others = (sampler.packing(chain @ ROTATIONS, [PATCH]) for chain in (PATCH[0], *wrong))
    assert right > max(others) + 100


@pytest.mark.parametrize("held", [slice(None), np.arange(519) >= 100])
def test_the_tether_holds_a_chain_on_its_site(held):
    x, _ = sampler.descend(
        denoise, PATCH[:1], np.zeros((1, 5), int), ROTATIONS[None, WINDOW], sampler.TETHERED,
        np.random.default_rng(0), SITES[0], held,
    )
    assert np.allclose(x[:, held].mean(1), SITES[0], atol=0.01)


def test_the_best_packed_start_goes_on(monkeypatch):
    descend, calls = sampler.descend, []

    def spoil(*arguments):
        calls.append(arguments[1])
        chains = PATCH[0] * np.where(np.arange(sampler.BATCH) == 3, 1, 0.5)[:, None, None]
        return descend(*arguments) if len(calls) == 1 else (chains, chains)

    monkeypatch.setattr(sampler, "descend", spoil)
    sampler.sample(denoise, SITES, np.ones(PATCH.shape[1], bool), np.random.default_rng(0))
    assert np.allclose(calls[2], PATCH[0] @ ROTATIONS, atol=0.01)


def test_the_sampler_builds_the_shell_and_leaves_it_unsymmetrised():
    xyz = sampler.sample(denoise, SITES, np.ones(PATCH.shape[1], bool), np.random.default_rng(0))
    assert kabsch(xyz.reshape(-1, 3), (PATCH[0] @ ROTATIONS).reshape(-1, 3))[2] < 3
    assert kabsch(xyz.reshape(-1, 3), (xyz[0] @ ROTATIONS).reshape(-1, 3))[2] > 0.01


def test_a_tails_outward_shift_does_not_inflate_the_shell():
    def shifted(windows, sigma):
        estimates = denoise(windows, sigma)  # Residue 20 is on the inner face, and 370 on a spike.
        return estimates + (estimates[..., [370]] - estimates[..., [20]]).mean(1, keepdims=True) / 100

    plain, pushed = (
        sampler.sample(model, SITES, np.ones(519, bool), np.random.default_rng(0), np.arange(519) >= 5).std()
        for model in (denoise, shifted)
    )
    assert pushed / plain < 1.005


@pytest.fixture(autouse=True)
def kit(monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.4.1")
    monkeypatch.setenv("OPENFOLD3_CKPT", __file__)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "")


@pytest.fixture
def run(tmp_path, monkeypatch):
    def call(xyz, *options):
        asked = []
        network = types.SimpleNamespace(
            denoiser=lambda feats, table, passes, rng: asked.append((feats, table is not None, passes))
        )
        module = types.SimpleNamespace(
            Network=lambda checkpoint: network, featurise=lambda sequence, alignment, seed: alignment[1]
        )
        monkeypatch.setitem(sys.modules, "capsid_fast.network", module)
        monkeypatch.setattr(sampler, "sample", lambda *_: np.repeat(xyz[:, None], 9, axis=1))
        for name in "ab":
            (tmp_path / f"{name}.a3m").write_text(f">{name}\nGA\n>hit\n-A\n")
        alignments = [str(tmp_path / f"{name}.a3m") for name in "ab"]
        return fold_fast.main(["--msa", *alignments, "--out", str(tmp_path / "out"), *options]), asked

    return call


def test_no_link_in_the_output_directory_is_followed(run, tmp_path):
    (tmp_path / "out").mkdir()
    for name in "a.cif.part", "b.cif":
        (tmp_path / "out" / name).symlink_to(tmp_path / "elsewhere")
    assert run(SITES)[0] == 0 and not (tmp_path / "elsewhere").exists()


def test_a_file_that_appears_during_the_run_is_kept(run, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fold_fast, "unlike_aav2", lambda *_: not (tmp_path / "out" / "b.cif").write_text("other"))
    assert run(SITES)[0] == 0 and (tmp_path / "out" / "b.cif").read_text() == "other"
    assert str(next(tmp_path.glob("out/*.part"))) in capsys.readouterr().err


def test_each_alignment_gives_a_file_that_is_never_overwritten(run, tmp_path):
    assert run(SITES, "--template") == (0, [(name, True, [5, 5, 5, 5]) for name in "ab"])
    assert [len(thread.read_structure(tmp_path / "out" / f"{name}.cif")) for name in "ab"] == [60, 60]
    with pytest.raises(SystemExit, match="2"):
        run(SITES)


def test_msa_can_be_repeated_and_a_list_of_sequences_gets_a_warning(run, tmp_path, capsys):
    (tmp_path / "c.fasta").write_text(">c\nGA\n>d\nAG\n")
    assert [name for name, *_ in run(SITES, "--msa", str(tmp_path / "c.fasta"))[1]] == ["a", "b", "c"]
    assert capsys.readouterr().err.count("does not look like an alignment") == 1


def test_the_shell_is_centred(run, tmp_path):
    run(SITES + [3, 4, 5])
    assert np.allclose(
        [chain[0]["atoms"]["CA"] for chain in thread.read_structure(tmp_path / "out" / "a.cif").values()],
        SITES,
        atol=0.01,
    )


def test_a_cut_chain_keeps_its_numbers(run, tmp_path, monkeypatch):
    monkeypatch.setattr(fold_fast, "read_chain", lambda *_: ("GA", ">a", 40))
    run(SITES)
    assert (tmp_path / "out" / "a.cif").read_text().endswith(" 42 BH 1\n#\n")


def test_overlapping_chains_exit_with_3(run):
    assert run(SITES / 1000) == (3, [(name, False, [3, 5, 5, 5, 5]) for name in "ab"])


def test_a_shell_unlike_aav2_exits_with_3(run, monkeypatch, capsys):
    monkeypatch.setattr(fold_fast, "unlike_aav2", lambda ca, sequence: ca.shape == (60, len(sequence), 3))
    assert run(SITES, "--template")[0] == 3 and "not arranged like" in capsys.readouterr().err


@pytest.mark.parametrize(
    "tries, verdicts, code, on_three",
    [([], [True, True, False, False], 0, [1, 3, 5, 1]), (["--tries", "1"], [True, False], 3, [1, 1])],
)
def test_such_a_shell_is_folded_again_without_the_template(tries, verdicts, code, on_three, run, monkeypatch, tmp_path):
    monkeypatch.setattr(fold_fast, "unlike_aav2", lambda *_, left=iter(verdicts): next(left))
    found, asked = run(SITES, *tries)
    assert found == code and [one[1:] for one in asked] == [(False, [3] * n + [5] * 4) for n in on_three]
    assert ["probably wrong" in (tmp_path / "out" / f"{name}.cif").read_text() for name in "ab"] == [code == 3, False]


@pytest.mark.parametrize("options, length", [([], 519), (["--keep-tail"], 559)])
def test_a_tail_is_left_out_unless_it_is_wanted(options, length, tmp_path):
    sequence = "K" * 40 + thread.sequence_of(thread.read_structure(fold_fast.HERE / "data" / "template.cif")["A"])
    (tmp_path / "a.a3m").write_text(f">a\n{sequence}\n>hit\n{sequence[:-1]}-\n")
    args = fold_fast.parse_args(["--msa", str(tmp_path / "a.a3m"), "--out", str(tmp_path), *options])
    assert args.capsids[tmp_path / "a.cif"][0] == sequence[-length:]


def test_a_chain_too_long_for_the_gpu_is_refused(run, monkeypatch):
    monkeypatch.setattr(fold_fast, "LONGEST", 1)
    with pytest.raises(SystemExit, match="2"):
        run(SITES)


def test_an_unwritable_directory_is_refused(run, tmp_path, monkeypatch):
    monkeypatch.setattr("os.access", lambda path, mode: path != tmp_path)
    with pytest.raises(SystemExit, match="2"):
        run(SITES, "--out", str(tmp_path))
