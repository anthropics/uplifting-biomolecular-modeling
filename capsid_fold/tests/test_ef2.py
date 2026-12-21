# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of fold.py with a stub ESMFold2."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

import fold
from capsid_window import ef2, sampler
from test_fold import argv  # noqa: F401
from test_of3 import ATOMS, CAPSID, SEQUENCE
from third_party.transformers.window_steps import CONDITIONING, superpose


@pytest.fixture
def model(monkeypatch):
    """Return a stub ESMFold2 whose denoiser outputs five capsid chains and three dummy atoms."""
    answer = torch.tensor(np.r_[CAPSID[fold.ESM_WINDOW].reshape(-1, 3), np.full((3, 3), 1e4)]).float()
    tokens = torch.arange(5 * len(ATOMS) + 1).repeat_interleave(torch.tensor(ATOMS * 5 + [3]))[None]
    given = {name: torch.zeros_like(tokens) for name in CONDITIONING} | dict(
        tok_idx=tokens, ref_mask=tokens < 5 * len(ATOMS)
    )

    class Head:
        gamma_0, gamma_min, noise_scale, step_scale = 0.8, 1.0, 1.003, 1.5

        def sample(self, max_inference_sigma=250.0, **_):
            pytest.fail("the model's own sampler ran")

        def inference_noise_schedule(self, steps, device):
            return torch.logspace(3, -2, steps)

        def diffusion_module(self, x_noisy, t_hat, inference_cache, **_):
            if not inference_cache:
                model.events.append(round(float(t_hat[0])))
            assert inference_cache.setdefault("shape", x_noisy.shape) == x_noisy.shape
            return dict(x_denoised=answer.expand_as(x_noisy))

    class Builder:
        def fold(self, model, input):
            return model.structure_head.sample(**input, num_sampling_steps=200)["sample_atom_coords"]

    def run_model(command, env, out):
        monkeypatch.setenv("CAPSID_WINDOW_CONFIG", env["CAPSID_WINDOW_CONFIG"])
        try:
            model.output = Builder().fold(model, given)
        except RuntimeError:
            return 1
        return 0

    model = SimpleNamespace(structure_head=Head(), given=given, events=[])
    ef2.install(Builder)
    kit = SimpleNamespace(sampler_fold_prologue=lambda pair_bias_epoch: model.events.append("renewed"))
    monkeypatch.setitem(sys.modules, "ef2_opt", kit)
    monkeypatch.setattr(fold, "run_model", run_model)
    return model


@pytest.mark.parametrize("words", [[], ["--model-seed", "44"]])
def test_only_a_given_model_seed_turns_on_deterministic_algorithms(words, model, argv):
    with mock.patch("torch.use_deterministic_algorithms") as switch, mock.patch("torch.utils.deterministic"):
        assert fold.main([*argv("esmfold2", sequence=SEQUENCE), "--seeds", "1", *words]) == 0
    assert switch.called == bool(words)


def test_a_model_of_five_chains_folds_all_60_with_new_caches_for_each_seed(model, argv, tmp_path):
    with mock.patch.object(sampler, "symmetry_average", wraps=sampler.symmetry_average) as average:
        assert fold.main(argv("esmfold2", sequence=SEQUENCE)) == 0
    assert average.called and model.events == ["renewed", 450] * 2
    xyz = np.array(
        [
            line.split()[10:13]
            for line in (tmp_path / "out" / "sample_1.cif").read_text().splitlines()
            if line.startswith("ATOM")
        ],
        float,
    )
    five = xyz.reshape(CAPSID.shape)[fold.ESM_WINDOW].reshape(-1, 3)
    assert fold.kabsch(xyz, CAPSID.reshape(-1, 3))[2] < 1 and np.allclose(
        model.output[1, :-3].numpy(), five - five.mean(0), atol=0.01
    )


def test_the_kits_sampler_is_still_called(model, argv):
    head = model.structure_head
    head._dit_inner_sample = head.sample
    head.sample = kit = mock.Mock(side_effect=lambda **given: head._dit_inner_sample(**given))
    assert fold.main(argv("esmfold2", "--seeds", "1", sequence=SEQUENCE)) == 0 and kit.called


def test_unexpected_atoms_stop_the_run(model, argv, capsys):
    model.given["tok_idx"][0, -4] += 1
    assert fold.main(argv("esmfold2", sequence=SEQUENCE)) == 1 and "do not have the atoms" in capsys.readouterr().err


def test_superposing_never_mirrors():
    R, t, _ = fold.kabsch(-CAPSID[0], CAPSID[1])
    assert np.allclose(
        superpose(torch.tensor(-CAPSID[:1]), torch.tensor(CAPSID[1:2])).numpy(), -CAPSID[0] @ R.T + t, atol=1e-3
    )


@pytest.fixture
def env(argv, tmp_path, monkeypatch):
    """Return the model's environment with a stub esm package."""
    (package := tmp_path / "esm" / "models" / "esmfold2").mkdir(parents=True)
    (tmp_path / "esm" / "__init__.py").write_text("import sys; assert 'torch' not in sys.modules")
    (package / "processor.py").write_text("class ESMFold2InputBuilder:\n    def fold(self, model, num_loops=20): pass")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    return fold.prepare(fold.parse_args(argv("esmfold2")))[1]


def test_the_hook_waits_for_the_import_and_keeps_the_signature(env):
    program = (
        "import inspect, esm.models.esmfold2.processor as p; f = p.ESMFold2InputBuilder.fold; "
        "print(f.__module__, inspect.signature(f))"
    )
    assert (
        subprocess.check_output([sys.executable, "-c", program], env=env, text=True)
        == "capsid_window.ef2 (self, model, num_loops=20)\n"
    )
