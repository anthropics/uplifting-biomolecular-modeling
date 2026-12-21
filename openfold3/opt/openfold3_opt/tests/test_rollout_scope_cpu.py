"""CPU tests of where `rollout_bf16` runs in bf16 and where it keeps fp32."""

import types

import pytest

torch = pytest.importorskip("torch")

from openfold3_opt.cells import rollout as R


class _Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_conditioning = torch.nn.Linear(4, 4)
        self.atom_attn_enc = torch.nn.Linear(4, 4)
        self.diffusion_transformer = torch.nn.Linear(4, 4)
        self.atom_attn_dec = torch.nn.Linear(4, 4)

    def forward(self, x):
        for name in ("diffusion_conditioning", "atom_attn_enc", "diffusion_transformer", "atom_attn_dec"):
            x = getattr(self, name)(x)
        return x


@pytest.fixture()
def fresh():
    R.STATE.update(
        {"installed": False, "denoiser_calls": 0, "regions": 0, "islands": 0, "graphed_step": 0, "dtype": "bfloat16"}
    )
    del R._REGIONS[:]
    del R._ISLANDS[:]
    yield R
    del R._REGIONS[:]
    del R._ISLANDS[:]


def _probe(d, lst):
    seen = {}
    for name in ("diffusion_conditioning", "diffusion_transformer", "atom_attn_enc", "atom_attn_dec"):
        getattr(d, name).register_forward_pre_hook(
            lambda m, a, name=name: seen.__setitem__(name, (len(lst), lst[-1] if lst else None))
        )
    return seen


def test_islands_are_the_atom_attention_modules_only(fresh):
    assert R.FP32_ISLANDS == ("atom_attn_enc", "atom_attn_dec")
    d = _Denoiser()
    assert R.attach_islands(torch, d) == 2 and R.attach_islands(torch, d) == 0 and R.STATE["islands"] == 2
    seen = _probe(d, R._ISLANDS)
    R.region_enter(torch)
    d(torch.zeros(2, 4))
    R.region_leave()
    assert seen["atom_attn_enc"][0] == 1 and seen["atom_attn_enc"][1] is not None
    assert seen["atom_attn_dec"][0] == 1 and seen["atom_attn_dec"][1] is not None
    assert seen["diffusion_conditioning"] == (0, None) and seen["diffusion_transformer"] == (0, None)
    assert R.STATE["regions"] == 1 and not R._REGIONS and not R._ISLANDS


def test_not_serving_enters_neither_region_nor_islands(fresh):
    d = _Denoiser()
    flag = {"serve": False}
    R.attach_islands(torch, d, serving=lambda: flag["serve"])
    seen = _probe(d, R._ISLANDS)
    R.region_enter(torch, flag["serve"])
    d(torch.zeros(2, 4))
    R.region_leave()
    assert R.STATE["regions"] == 0 and seen["atom_attn_enc"] == (1, None) and not R._ISLANDS and not R._REGIONS
    flag["serve"] = True
    R.region_enter(torch, flag["serve"])
    d(torch.zeros(2, 4))
    R.region_leave()
    assert R.STATE["regions"] == 1 and seen["atom_attn_enc"][1] is not None and not R._ISLANDS and not R._REGIONS


def test_graphed_step_call_is_wrapped_once_and_runs_in_the_region(fresh):
    inflight = []

    class GraphedStep:  # Stub for of3_graphs.GraphedStep.
        def __call__(self, *a, **kw):
            inflight.append(len(R._REGIONS))
            return "out"

    mods = {R.GRAPHS_MODULE: types.SimpleNamespace(**{R.GRAPHS_STEP: GraphedStep})}
    assert R.wrap_graphed_step(torch, modules={}) is False and R.STATE["graphed_step"] == 0
    assert R.wrap_graphed_step(torch, modules=mods) is True and R.wrap_graphed_step(torch, modules=mods) is False
    step = GraphedStep()
    assert step(1, x=2) == "out" and inflight == [1] and R.STATE["regions"] == 1 and not R._REGIONS
    flag = {"serve": False}
    mods2 = {
        R.GRAPHS_MODULE: types.SimpleNamespace(
            **{R.GRAPHS_STEP: type("GraphedStep", (), {"__call__": lambda self: len(R._REGIONS)})}
        )
    }
    R.wrap_graphed_step(torch, serving=lambda: flag["serve"], modules=mods2)
    g = mods2[R.GRAPHS_MODULE].GraphedStep()
    assert g() == 1 and R.STATE["regions"] == 1
    flag["serve"] = True
    assert g() == 1 and R.STATE["regions"] == 2 and not R._REGIONS


def test_census_words(fresh):
    R.STATE["installed"] = True
    line = R.census_line()
    for word in (
        "LEVER name=rollout_bf16 state=on",
        "denoiser_calls=0",
        "bf16_regions=0",
        "fp32_islands=0",
        "graphed_step=0",
        "dtype=bfloat16",
    ):
        assert word in line
    assert R.requested({}) is False and R.requested({R.ENV: "bf16"}) is True
    with pytest.raises(ValueError):
        R.requested({R.ENV: "fp16"})


def test_install_wraps_the_two_classes_once_and_registers_no_process_wide_hooks(fresh, monkeypatch):
    import sys

    hooks_mod = torch.nn.modules.module
    n_pre, n_post = len(hooks_mod._global_forward_pre_hooks), len(hooks_mod._global_forward_hooks)

    class SampleDiffusion(torch.nn.Module):
        def forward(self, x):
            return self.dm(x)

    class DiffusionModule(_Denoiser):
        pass

    dm_mod = types.ModuleType("openfold3.core.model.structure.diffusion_module")
    dm_mod.SampleDiffusion, dm_mod.DiffusionModule, dm_mod.centre_random_augmentation = (
        SampleDiffusion,
        DiffusionModule,
        torch.matmul,
    )
    monkeypatch.setitem(sys.modules, "openfold3.core.model.structure.diffusion_module", dm_mod)
    monkeypatch.setattr(R.atexit, "register", lambda f: None)
    st = R.install({R.ENV: "bf16"})
    assert st["installed"] and st["wrapped"] == ["DiffusionModule.forward", "SampleDiffusion.forward"]
    assert R.wrap_classes(torch, SampleDiffusion, DiffusionModule) == []
    assert (len(hooks_mod._global_forward_pre_hooks), len(hooks_mod._global_forward_hooks)) == (n_pre, n_post)
    s = SampleDiffusion()
    s.dm = DiffusionModule()
    seen = _probe(s.dm, R._REGIONS)
    s(torch.zeros(2, 4))
    s(torch.zeros(2, 4))
    assert (
        R.STATE["denoiser_calls"] == 2
        and R.STATE["regions"] == 2
        and R.STATE["islands"] == 2
        and not R._REGIONS
        and not R._ISLANDS
    )
    assert seen["diffusion_transformer"][0] == 1 and seen["atom_attn_enc"][0] == 1
    assert "hooks=class" in R.census_line()
