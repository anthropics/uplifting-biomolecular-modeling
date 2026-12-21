# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of fold.py with a stub openfold3 package."""

import itertools
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fold
from capsid_template import fill
from capsid_window import of3, run_stock, sampler
from test_fold import AAV2, SHELL, SITES, argv, read  # noqa: F401
from test_sampler import WINDOW

SEQUENCE = AAV2[100:120]
ATOMS = [len(fold.ATOMS[letter]) for letter in SEQUENCE]
CAPSID = SHELL[:, np.linspace(0, 518, sum(ATOMS)).astype(int)]  # Shell coordinates with one point per atom of SEQUENCE.


@pytest.fixture
def model(monkeypatch):
    """Return a stub OpenFold3 model for five chains of CAPSID."""
    n = 5 * len(SEQUENCE)
    shapes = dict(
        restype=(n, 32), pseudo_beta_mask=(n,), backbone_frame_mask=(n,), distogram=(n, n, 39), unit_vector=(n, n, 3)
    )
    batch = {f"template_{name}": torch.zeros(1, 4, *shape) for name, shape in shapes.items()}
    batch.update(asym_id=torch.arange(n)[None] // len(SEQUENCE), token_mask=None, atom_mask=None)
    model = SimpleNamespace(batch=batch, answers=[CAPSID[WINDOW]], atoms=ATOMS, passes=2, memory=20, seen=[], outward=0)

    class Embedder:
        def forward(self, batch, z):
            model.seen.append(batch)

    class Sampler:
        gamma_0, gamma_min, noise_scale, step_scale = 0.8, 1.0, 1.003, 1.5

        def diffusion_module(self, xl_noisy, t, zij_trunk, **_):
            if xl_noisy.shape[1] > model.memory:
                raise torch.OutOfMemoryError("no memory")
            estimates = []
            for x, answer in zip(xl_noisy[0].numpy(), itertools.cycle(model.answers)):
                R, shift, _ = fold.kabsch(answer.reshape(-1, 3), x)
                error = zij_trunk * float(t) * np.cos(x / 50) + model.outward * R @ answer.mean((0, 1))
                estimates.append(answer.reshape(-1, 3) @ R.T + shift + error)
            return torch.tensor(np.float32([estimates]))

    def predict(args, prog_name):
        assert "--use-msa-server false --use-templates false" in " ".join(args)
        for _ in range(model.passes):
            Embedder().forward(batch=batch, z=None)
        batch["atom_to_token_index"] = torch.arange(n).repeat_interleave(torch.tensor(model.atoms * 5))
        model.output = Sampler().forward(
            batch=batch, zij_trunk=0.02, noise_schedule=torch.logspace(2, -2, 30), no_rollout_samples=1
        )

    def run_model(command, env, out):
        monkeypatch.setenv("CAPSID_WINDOW_CONFIG", env["CAPSID_WINDOW_CONFIG"])
        try:
            run_stock.main(command[3:])
        except RuntimeError:  # OpenFold3 logs an error and exits with 0.
            pass
        return 0

    package = SimpleNamespace(
        SampleDiffusion=Sampler,
        TemplateEmbedderAllAtom=Embedder,
        cli=SimpleNamespace(main=predict),
        create_template_distogram=lambda pb, mask, pairs, *bins: torch.ones(1, n, n, 39) * pairs,
        create_template_unit_vector=lambda frames, mask, pairs: torch.ones(1, n, n, 3) * pairs,
    )
    for name in (
        "run_openfold",
        "core.model.structure.diffusion_module",
        "core.model.latent.template_module",
        "core.data.primitives.featurization.template",
    ):
        monkeypatch.setitem(sys.modules, f"openfold3.{name}", package)
    # Let monkeypatch restore layer_norm, since run_stock wraps it during the run.
    monkeypatch.setattr(torch.nn.functional, "layer_norm", torch.nn.functional.layer_norm)
    monkeypatch.setattr(fill, "FIRST_SLOT", {})
    monkeypatch.setattr(fold, "run_model", run_model)
    return model


@pytest.mark.parametrize("memory, chunks", [(20, ["20", "5"]), (1, ["1", "1"])])
def test_a_model_of_five_chains_folds_all_60(memory, chunks, model, argv, tmp_path, capsys, monkeypatch):
    model.memory = memory
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: setattr(model, "memory", min(memory, 9)))
    assert fold.main(argv("openfold3", "--seeds", "1", "2", sequence=SEQUENCE)) == 0
    assert re.findall(r"(\d+) windows at a time", capsys.readouterr().err) == chunks
    xyz = np.array(
        [
            line.split()[10:13]
            for line in (tmp_path / "out" / "chosen.cif").read_text().splitlines()
            if line.startswith("ATOM")
        ],
        float,
    )
    assert fold.kabsch(xyz, CAPSID.reshape(-1, 3))[2] < 3 and all(batch is model.batch for batch in model.seen)
    five = xyz.reshape(CAPSID.shape)[WINDOW].reshape(1, 1, -1, 3)
    assert model.output.shape == five.shape and np.allclose(model.output, five - five.mean(2), atol=0.01)
    trajectory, chains = (
        np.load(tmp_path / "out" / "trajectory_1.npy"),
        fold.thread.read_structure(tmp_path / "out" / "sample_1.cif").values(),
    )
    assert len(trajectory) == 29 and np.allclose(
        trajectory[-1, 1], [[residue["atoms"]["CA"] for residue in chain] for chain in chains], atol=0.01
    )


def test_a_run_on_another_window_gives_the_same_coordinates_as_ever(model, argv, tmp_path):
    model.answers = [CAPSID[[0, 52, 9, 19, 43]]]
    assert fold.main(argv("openfold3", "--search-sites", "14", sequence=SEQUENCE)) == 0
    first_and_last = np.load(tmp_path / "out" / "trajectory_67000.npy")[[0, -1], 1, 59, 0]
    assert np.allclose(first_and_last, [[72.625, -27.656, -40.035], [74.331, -5.147, -49.116]], atol=0.02)


def test_a_long_tail_or_insert_does_not_count_toward_a_chains_centre(model, argv, tmp_path, monkeypatch):
    held = np.arange(sum(ATOMS)) % 4 > 0
    model.answers[0][:, ~held] = np.random.default_rng(0).normal(0, 50, (5, 1, 3))
    monkeypatch.setattr(fold, "check_chain", lambda *_: held)
    monkeypatch.setattr(sampler, "TETHER", 1)
    monkeypatch.setattr(sampler, "RELEASE", 0)
    fold.main(argv("openfold3", sequence=SEQUENCE))
    xyz = np.array(
        [
            line.split()[10:13]
            for line in (tmp_path / "out" / "chosen.cif").read_text().splitlines()
            if line.startswith("ATOM")
        ],
        float,
    )
    assert np.allclose(xyz.reshape(CAPSID.shape)[:, held].mean(1), SITES, atol=0.01)


@pytest.mark.parametrize("name, held", [("openfold3", slice(9, None)), ("openbind0", slice(None))])
def test_an_outward_shift_of_each_window_does_not_inflate_the_shell(name, held, model, argv, tmp_path, monkeypatch):
    model.outward = 0.005
    monkeypatch.setattr(fold, "check_chain", lambda *_: held)
    fold.main(argv(name, sequence=SEQUENCE))
    ca = np.load(tmp_path / "out" / "trajectory_67000.npy")[-1]
    assert abs(ca.std() / CAPSID[:, sampler.alpha_carbons(dict(atoms=ATOMS))].std() - 1) < 0.01


def test_the_template_fills_the_first_slot_across_chains_for_the_embedder_alone(model, argv):
    assert fold.main(argv("openfold3", "--template", sequence=SEQUENCE)) == 0 and len(model.seen) == 2
    for batch in model.seen:
        assert len(batch["asym_id"].unique()) == 1 and len(model.batch["asym_id"].unique()) == 5
        assert batch["template_distogram"][0, 0].all() and batch["template_unit_vector"][0, 0].all()
        for name in (name for name in batch if name.startswith("template_")):
            assert batch[name][0, 0].any() and not batch[name][0, 1:].any() and not model.batch[name].any()


@pytest.mark.parametrize(
    "change, words",
    [
        (dict(answers=[CAPSID[WINDOW], CAPSID[WINDOW[::-1]]]), "Could not reliably match"),
        (dict(answers=[CAPSID[WINDOW] * [1, 2, 1]]), "Could not reliably match"),
        # One chain is reversed.
        (dict(answers=[np.r_[CAPSID[WINDOW[:4]], CAPSID[WINDOW[4:], ::-1]]]), "Could not reliably match"),
        (dict(passes=0), "did not use the template"),
        (dict(atoms=ATOMS[::-1]), "do not have the atoms"),
        (dict(memory=0), "no memory"),
    ],
)
def test_a_run_that_would_be_wrong_stops(change, words, model, argv, tmp_path, capsys):
    vars(model).update(change)
    assert fold.main(argv("openfold3", "--template", sequence=SEQUENCE)) == 1
    assert words in capsys.readouterr().err and not list(tmp_path.glob("out/*.cif"))


@pytest.mark.parametrize("end", [0, len(AAV2) - 4])
def test_a_short_tail_does_not_stop_a_run(end, argv, tmp_path, monkeypatch):
    chain, tail = AAV2[2:-2], "G" + "K" * 23 + "L"  # The tail's far end aligns to AAV2 by chance.
    fold.prepare(fold.parse_args(argv("openfold3", "--keep-tail", sequence=chain[:end] + tail + chain[end:])))
    job, five = read(tmp_path / "out" / "input" / "sampler.json"), SHELL[WINDOW, 2:-2]
    five = np.insert(five, [end] * 25, five[:, :1] + np.random.default_rng(0).normal(0, 100, (5, 1, 3)), 1)
    monkeypatch.setattr(sampler, "rollout", lambda *_: torch.tensor(np.repeat([five, five], job["atoms"], 2)))
    assert of3.find_window(job, lambda *_: None, torch.ones(1), {}) == WINDOW


def test_layer_norm_never_gets_more_than_it_can_take(model, argv, monkeypatch):
    sizes = []
    monkeypatch.setattr(torch.nn.functional, "layer_norm", lambda x, *_: sizes.append(x.numel()) or x)
    fold.main(argv("openfold3", sequence=SEQUENCE))
    for residues in (819, 820):
        torch.nn.functional.layer_norm(torch.empty(1, 4, 5 * residues, 5 * residues, 64, device="meta"), (64,))
    assert max(sizes) == sizes[0] == 4 * 4095**2 * 64 < sum(sizes[1:])
