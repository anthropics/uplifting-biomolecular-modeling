"""Tests for mode activation and the checkpoint-load hook, on stubs without a GPU."""

import os
import sys

import pytest

from . import _stubs


def _box(monkeypatch, stack, **kw):
    _stubs.install_torch()
    PD = _stubs.install_upstream()
    _stubs.fake_box(monkeypatch, stack, **kw)
    return PD


def test_exact_activates_exports_env_and_arms_hook(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack)
    monkeypatch.setenv("PXD_HOIST_MODE", "rows")
    rep = stack.activate("exact")
    assert rep["active"] and rep["mode"] == "exact" and rep["applied"] == "deferred"
    assert rep["levers_planned"] == ["h1", "h2", "h3", "h4", "h5"]
    assert (
        os.environ["PXD_HOIST_MODE"] == "shape"
        and os.environ["PXD_HOIST"] == "1"
        and os.environ["PXD_HOIST_MASK"] == "1"
    )
    assert rep["unset"] == ["PXD_HOIST_MODE"]
    err = capsys.readouterr().err
    assert "[pxdesign-opt] ACTIVE mode=exact" in err and "levers=h1,h2,h3,h4,h5" in err and "applied=deferred" in err
    from pxdesign.runner.inference import InferenceRunner

    assert getattr(InferenceRunner.load_checkpoint, "_pxdesign_opt_hook", False)
    assert stack.activate("exact")["active"]
    r2 = stack.activate("off")
    assert not r2["active"] and r2.get("refused") and "already active" in r2["reason"]
    with pytest.raises(stack.ActivationError):
        stack.activate("off", strict=True)


def test_hook_applies_the_kits_install_after_checkpoint_load(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack)
    stack.activate("exact")
    from pxdesign.runner.inference import InferenceRunner

    runner = InferenceRunner(configs=None)  # Loading the checkpoint triggers the hook, which installs the kit.
    import pxd_hoisting.hoist as H

    assert H._STATE["installed"] is True
    assert runner.model.diffusion_module._pxd_hoist_ready is True
    from protenix.model.modules.diffusion import DiffusionModule
    from protenix.model.modules.transformer import AttentionPairBias, ConditionedTransitionBlock
    import protenix.model.modules.primitives as PR
    import pxdesign.model.pxdesign as P

    assert DiffusionModule.f_forward is H._f_forward_hoisted and AttentionPairBias.forward is H._apb_forward_hoisted
    assert (
        ConditionedTransitionBlock.forward is H._ctb_forward_hoisted
        and PR._local_attention is H._local_attention_hoisted
    )
    assert getattr(P.sample_diffusion, "_pxd_hoist_wrapper", False)
    rep = stack.status()
    assert (
        rep["applied"] == "installed"
        and rep["levers_applied"] == ["h1", "h2", "h3", "h4", "h5"]
        and rep["levers_fallback"] == []
    )
    assert rep["applications"][0]["index"] == 1
    err = capsys.readouterr().err
    assert "[pxdesign-opt] APPLIED model#1 levers=h1,h2,h3,h4,h5 fallbacks=none" in err
    dm = runner.model.diffusion_module
    assert all(
        b.attention_pair_bias._pxd_cache_slot == ("tok", i) for i, b in enumerate(dm.diffusion_transformer.blocks)
    )


def test_late_activation_refused_once_a_model_exists(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    PD = _box(monkeypatch, stack)
    m = PD()  # Model built before activation.
    rep = stack.activate("exact")
    assert not rep["active"] and "ProtenixDesign was built before activation" in rep["reason"]
    assert "[pxdesign-opt] NOT ACTIVE:" in capsys.readouterr().err
    with pytest.raises(stack.ActivationError):
        stack.activate("exact", strict=True)
    del m


def test_refused_when_the_kit_already_installed(fresh_stack, monkeypatch):
    stack = fresh_stack
    _box(monkeypatch, stack)
    sys.path.insert(0, stack.kit_home())
    import pxd_hoisting.hoist as H

    H._STATE["installed"] = True
    try:
        rep = stack.activate("exact")
        assert not rep["active"] and "install() has already run" in rep["reason"]
    finally:
        H._STATE["installed"] = False


def test_no_gpu_and_stock_pin_refuse_by_name(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack, cuda=False)
    rep = stack.activate("exact")
    assert not rep["active"] and rep["reason"].startswith("no visible GPU")
    stack.reset_for_tests()
    _box(monkeypatch, stack, pinned=False)
    rep = stack.activate("exact")
    assert not rep["active"] and rep["reason"].startswith(
        "the installed PXDesign or one of its dependencies does not match the required version: pxdesign 0.1.0: "
        "installed from git commit deadbeef"
    )
    assert rep["stock_pins"] == {
        "pinned": False,
        "bad": ["pxdesign 0.1.0: installed from git commit deadbeef; want f788441"],
    }
    assert stack.pins_line(stack.pins_report()).startswith(
        "PINS pinned=0 stack=OPEN differs=pxdesign 0.1.0: installed from git commit deadbeef"
    )
    err = capsys.readouterr().err
    assert (
        "[pxdesign-opt] NOT ACTIVE: the installed PXDesign or one of its dependencies does not "
        "match the required version" in err
    )
    stack.reset_for_tests()
    rep = stack.activate("off")  # The `off` mode is not rejected for an unpinned upstream.
    assert (
        not rep["active"]
        and rep["reason"] == "mode off: running the original code, no optimizations applied"
        and not rep.get("refused")
    )
    stack.reset_for_tests()
    rep = stack.activate("exact", dry_run=True)
    assert rep["would_refuse"].startswith(
        "the installed PXDesign or one of its dependencies does not match the required version"
    )


def test_environment_uncertainty_is_named_on_the_activation_line_never_refused(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack)
    rep = stack.activate("exact")
    assert rep["active"] and rep["notes"] == []
    err = capsys.readouterr().err
    assert "[pxdesign-opt] ACTIVE mode=exact" in err and "notes=" not in err
    stack.reset_for_tests()
    _box(monkeypatch, stack, cc=(10, 0), name="NVIDIA B200", torch="2.7.0+cu128")
    monkeypatch.setenv(stack.ENV_TARGET_GPU, "H100")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    rep = stack.activate("fast")
    assert (
        rep["active"]
        and rep["levers_planned"] == ["h1", "h2", "h3", "h4", "h5"]
        and rep["package_levers"] == ["featdiet", "padmask", "tf32", "sdedup"]
    )
    notes = rep["notes"]
    assert (
        notes[0]
        == "GPU NVIDIA B200 (sm100) is not one of the tested GPU types (sm80, sm90): "
        "accuracy and speed have not been measured on it"
    )
    assert notes[1] == "torch 2.7.0+cu128 differs from the expected version 2.3.1+cu121 (stock/PINS.json)"
    assert notes[2] == "MODEL_OPT_TARGET_GPU=H100 but the visible GPU is NVIDIA B200"
    assert notes[3].startswith("TF32 override set in the environment (NVIDIA_TF32_OVERRIDE=0)")
    err = capsys.readouterr().err
    line = next(l for l in err.splitlines() if "] ACTIVE mode=fast" in l)
    assert (
        line.endswith(" notes=" + "; ".join(notes))
        and " tier=2 notes=GPU NVIDIA B200 (sm100) is not one of the tested GPU types" in line
    )
    stack.reset_for_tests()
    rep = stack.activate("off")
    line = next(l for l in capsys.readouterr().err.splitlines() if "] STOCK mode=off" in l)
    assert line.endswith("env=none notes=" + "; ".join(rep["notes"])) and len(rep["notes"]) == 4
    stack.reset_for_tests()
    for k in ("PXD_HOIST", "PXD_HOIST_MODE", "PXD_HOIST_MASK"):
        os.environ.pop(k, None)
    rep = stack.activate("big", dry_run=True)
    assert rep["would_refuse"] is None and len(rep["notes"]) == 4
    assert "] DRY-RUN mode=big" in capsys.readouterr().err
    assert (
        not hasattr(stack, "SUPPORTED_CC") and not hasattr(stack, "ENV_MIN_MEM") and stack.MEASURED_CC == ("8.0", "9.0")
    )


def test_off_is_stock_nothing_applied(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack)
    rep = stack.activate("off")
    assert not rep["active"] and rep["mode"] == "off" and rep["levers_planned"] == [] and rep["env"] == {}
    assert "PXD_HOIST" not in os.environ
    assert "mode=off stock" in capsys.readouterr().err
    from pxdesign.runner.inference import InferenceRunner

    assert not getattr(InferenceRunner.load_checkpoint, "_pxdesign_opt_hook", False)
    assert "pxd_hoisting.hoist" not in sys.modules


def test_dry_run_applies_nothing(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack)
    rep = stack.activate("exact", dry_run=True)
    assert rep["dry_run"] and not rep["active"] and rep["would_refuse"] is None
    assert "PXD_HOIST" not in os.environ and stack.status()["reason"].startswith("enable() has not run")
    from pxdesign.runner.inference import InferenceRunner

    assert not getattr(InferenceRunner.load_checkpoint, "_pxdesign_opt_hook", False)
    assert "[pxdesign-opt] DRY-RUN mode=exact" in capsys.readouterr().err
    stack.reset_for_tests()
    _box(monkeypatch, stack, cuda=False)
    rep = stack.activate("exact", dry_run=True)
    assert rep["would_refuse"].startswith("no visible GPU")


def test_hook_arms_at_import_when_runner_module_not_yet_imported(fresh_stack, monkeypatch):
    stack = fresh_stack
    _box(monkeypatch, stack)
    sys.modules.pop("pxdesign.runner.inference")
    rep = stack.activate("exact")
    assert rep["hook"] == "wrap at import"
    assert any(isinstance(f, stack._ModuleFinder) and f.module_name == stack.RUNNER_MODULE for f in sys.meta_path)


def _partial_install(monkeypatch):
    """Replace the patched `_local_attention` after install() so `h5` falls back."""
    import pxd_hoisting.hoist as H
    import protenix.model.modules.primitives as PR

    real = H.install

    def install(model):
        out = real(model)
        PR._local_attention = lambda *a, **k: None
        return out

    monkeypatch.setattr(H, "install", install)


def test_a_mode_is_all_of_its_levers_partial_application_refuses_by_name(fresh_stack, monkeypatch, capsys):
    from pxdesign_opt import report

    stack = fresh_stack
    _box(monkeypatch, stack)
    stack.activate("exact")
    _partial_install(monkeypatch)
    assert not hasattr(stack, "gate_partial") and "gate" not in stack._HOOK
    from pxdesign.runner.inference import InferenceRunner

    with pytest.raises(stack.ActivationError, match="some optimizations could not be applied"):
        InferenceRunner(configs=None)
    rep = stack.status()
    assert (
        rep["partial"] is True
        and rep["apply_failed"] is True
        and rep["levers_fallback"] == ["h5"]
        and rep["levers_applied"] == ["h1", "h2", "h3", "h4"]
    )
    assert list(rep["partial_reasons"]) == ["h5"] and rep["refusal_logged"] is True
    err = capsys.readouterr().err
    assert "APPLIED model#1 levers=h1,h2,h3,h4 fallbacks=h5" in err
    assert (
        "[pxdesign-opt] NOT ACTIVE: some optimizations could not be applied: {'h5': " in err
        and "PARTIAL" not in err
        and "run goes on" not in err
    )
    assert "partial=1 fallbacks=h5" in report.exit_tally()


def test_partial_application_ends_the_process_on_the_env_route(fresh_stack, monkeypatch, capsys):
    stack = fresh_stack
    _box(monkeypatch, stack)
    stack.activate("exact", trigger="pxdesign")
    _partial_install(monkeypatch)
    from pxdesign.runner.inference import InferenceRunner

    with pytest.raises(SystemExit) as ex:
        InferenceRunner(configs=None)
    assert ex.value.code == 3
    err = capsys.readouterr().err
    assert (
        "APPLIED model#1 levers=h1,h2,h3,h4 fallbacks=h5" in err
        and "[pxdesign-opt] NOT ACTIVE: some optimizations could not be applied" in err
    )


def test_warm_returns_designs_not_active_code(monkeypatch, capsys):
    from pxdesign_opt import cli, warm

    monkeypatch.setattr(
        warm,
        "run",
        lambda *a, **k: {
            "status": "FAIL",
            "exit_code": 3,
            "killed": False,
            "reason": "design exited 3 (NOT ACTIVE: the lever was not applied, or not wholly)",
            "mode": "exact",
        },
    )
    monkeypatch.setattr(warm, "summary_line", lambda res: "WARM FAIL")
    assert cli.main(["warm", "--mode", "exact"]) == cli.EXIT_NOT_ACTIVE
    monkeypatch.setattr(
        warm,
        "run",
        lambda *a, **k: {
            "status": "FAIL",
            "exit_code": 1,
            "killed": False,
            "reason": "design exited 1",
            "mode": "exact",
        },
    )
    assert cli.main(["warm", "--mode", "exact"]) == cli.EXIT_FAIL
    monkeypatch.setattr(
        warm,
        "run",
        lambda *a, **k: {"status": "FAIL", "exit_code": 3, "killed": True, "reason": "timeout", "mode": "exact"},
    )
    assert cli.main(["warm", "--mode", "exact"]) == cli.EXIT_FAIL
