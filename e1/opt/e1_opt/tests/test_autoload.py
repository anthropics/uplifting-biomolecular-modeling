"""Tests for the E1_OPT import hook that enables the kit."""

import os
import subprocess
import sys
import types

from e1_opt import _autoload, cli, stack
from e1_opt.tests import _stubs


def test_install_only_for_a_set_switch():
    assert (
        _autoload.install({}) is None
        and _autoload.install({"E1_OPT": "off"}) is None
        and _autoload.install({"E1_OPT": " OFF "}) is None
    )
    f = _autoload.install({"E1_OPT": "exact"})
    try:
        assert isinstance(f, _autoload.Finder) and f.mode == "exact" and f in sys.meta_path and f.armed
        assert _autoload.install({"E1_OPT": "exact"}) is f
        assert f.find_spec("json") is None and f.find_spec("E1.other") is None
    finally:
        sys.meta_path.remove(f)


def _fire(box, mode, extra_env=None, code="import E1.predictor"):
    env = _stubs.child_env(box, E1_OPT=mode, **(extra_env or {}))
    p = subprocess.run(
        [sys.executable, "-c", "import e1_opt._autoload\n" + code + "\nprint('REACHED')"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return p


def test_trigger_refuses_an_unknown_mode_and_needs_no_variant(monkeypatch, tmp_path):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    p = _fire(box, "faster", {"E1_VARIANT": box["variant"]})
    assert p.returncode == 3 and "NOT ACTIVE: unknown mode 'faster'" in p.stdout and "REACHED" not in p.stdout
    p = _fire(box, "exact")
    assert p.returncode == 0 and "REACHED" in p.stdout
    p = _fire(box, "off")
    assert p.returncode == 0 and "REACHED" in p.stdout and "[e1-opt]" not in p.stdout
    p = _fire(box, "exact", {"E1_VARIANT": box["variant"]}, code="import json")
    assert p.returncode == 0 and "REACHED" in p.stdout and "[e1-opt]" not in p.stdout


def test_trigger_fires_and_names_what_is_untested(monkeypatch, tmp_path):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    p = _fire(box, "exact", {"E1_VARIANT": box["variant"]})
    # In a subprocess, the stub kernel snapshot mismatches its pinned hash, which is reported, not rejected.
    act = [s for s in p.stdout.splitlines() if s.startswith("[e1-opt] ACTIVE ")]
    assert p.returncode == 0 and len(act) == 1 and ' notes="RMSNorm kernel ' in act[0] and "REACHED" in p.stdout, (
        p.stdout + p.stderr
    )
    p = _fire(box, "exact", {"E1_VARIANT": box["variant"], "HF_HOME": str(tmp_path / "elsewhere")})
    assert p.returncode == 0 and "REACHED" in p.stdout, p.stdout + p.stderr
    folder = tmp_path / box["pins"].weights_snapshot("600m", str(tmp_path / "elsewhere"))
    folder.mkdir(parents=True)
    # Naming a size whose folder exists checks its weights, which are missing here.
    p = _fire(box, "exact", {"E1_VARIANT": "600m", "HF_HOME": str(tmp_path / "elsewhere")})
    assert p.returncode == 3 and "NOT ACTIVE: weights:" in p.stdout and "REACHED" not in p.stdout, p.stdout + p.stderr
    (folder / "config.json").write_text('{"other": 1}')
    p = _fire(box, "exact", {"HF_HOME": str(tmp_path / "elsewhere")})
    assert p.returncode == 3 and "[e1-opt] NOT ACTIVE: weights:" in p.stdout and "REACHED" not in p.stdout, (
        p.stdout + p.stderr
    )


def test_armed_wrap_applies_the_kit_once_with_the_variant(monkeypatch, tmp_path):
    import e1_opt

    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    calls = []
    fake_kit = types.SimpleNamespace(
        _state={"applied": False, "record": None},
        apply=lambda model, **kw: (
            calls.append((model, kw)),
            fake_kit._state.update(applied=True),
            {"kit": "vTEST", "mode": "eager", "size": kw.get("size"), "n_on": 3, "lines": []},
        )[-1],
    )
    monkeypatch.setitem(sys.modules, stack.KIT_MODULE, fake_kit)
    monkeypatch.setattr(sys, "argv", ["prog"])
    rep = e1_opt.enable("exact", box["variant"])
    assert rep["active"] and rep["armed"] == ["E1Predictor"] and rep["route"] == "api"
    import E1.predictor as P
    from E1.modeling import E1ForMaskedLM

    assert getattr(P.E1Predictor.__init__, "_e1_opt_wrapped", False)
    m = E1ForMaskedLM.from_pretrained("x")
    monkeypatch.setenv(stack.ENV_DET, "1")
    from e1_opt import det as _det

    # Set the deterministic environment that autoload exports at startup.
    for k, v in _det.env_for(stack.load_pins(), 1).items():
        monkeypatch.setenv(k, v)
    P.E1Predictor(m)
    P.E1Predictor(m)
    assert len(calls) == 1 and calls[0][0] is m and calls[0][1] == {"size": box["variant"], "det": True}
    assert e1_opt.status()["applied"] == {
        "kit": "vTEST",
        "mode": "eager",
        "size": box["variant"],
        "levers_on": 3,
        "lines": [],
    }
    assert e1_opt.enable("exact", box["variant"])["active"]
    assert "already activated" in e1_opt.enable("exact", "600m")["reason"]


def test_late_activation_refused_when_an_instance_exists(monkeypatch, tmp_path):
    import e1_opt

    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    fake_kit = types.SimpleNamespace(_state={"applied": False}, apply=lambda model, **kw: {"mode": "eager"})
    monkeypatch.setitem(sys.modules, stack.KIT_MODULE, fake_kit)
    import E1.predictor as P
    from E1.modeling import E1ForMaskedLM

    keep = P.E1Predictor(E1ForMaskedLM.from_pretrained("x"))
    rep = e1_opt.enable("exact", box["variant"])
    assert (
        rep["active"] is False and "enable the kit before creating" in rep["reason"] and "E1Predictor" in rep["reason"]
    )
    del keep


def test_install_exports_the_recipe_env_at_interpreter_start(monkeypatch, tmp_path):
    """Check that install() exports the deterministic environment only when E1_OPT_DET=1."""
    box = _stubs.setup_box(monkeypatch, tmp_path)
    env = {"E1_OPT": "exact", "E1_OPT_DET": "1"}
    for f in list(sys.meta_path):
        if isinstance(f, _autoload.Finder):
            sys.meta_path.remove(f)
    f = _autoload.install(env)
    assert f is not None
    want = stack.load_pins().DET_RECIPE["env"]
    assert want and all(env.get(k) == str(v) for k, v in want.items()), env
    sys.meta_path.remove(f)
    env2 = {"E1_OPT": "exact"}
    f2 = _autoload.install(env2)
    assert f2 is not None and not any(k in env2 for k in want)
    sys.meta_path.remove(f2)


def test_det_on_without_the_recipe_environment_is_refused_by_name(monkeypatch, tmp_path, capsys):
    import e1_opt

    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    fake_kit = types.SimpleNamespace(
        _state={"applied": False, "record": None}, apply=lambda model, **kw: {"mode": "eager", "size": kw.get("size")}
    )
    monkeypatch.setitem(sys.modules, stack.KIT_MODULE, fake_kit)
    monkeypatch.setattr(sys, "argv", ["prog"])
    stack._reset_for_tests()
    rep = e1_opt.enable("exact", box["variant"])
    assert rep["active"]
    monkeypatch.setenv(stack.ENV_DET, "1")
    want = stack.load_pins().DET_RECIPE["env"]
    for k in want:
        monkeypatch.delenv(k, raising=False)
    import E1.predictor as P
    from E1.modeling import E1ForMaskedLM

    m = E1ForMaskedLM.from_pretrained("x")
    try:
        P.E1Predictor(m)
        assert False, "the trigger must exit 3"
    except SystemExit as e:
        assert e.code == 3
    out = capsys.readouterr().out
    assert (
        "[e1-opt] NOT ACTIVE: deterministic runs need other environment settings: CUBLAS_WORKSPACE_CONFIG=None" in out
    ), out
    assert e1_opt.status()["active"] is False and "other environment settings" in e1_opt.status()["reason"]


def test_det_value_outside_0_1_is_refused_by_name(monkeypatch, tmp_path, capsys):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    stack._reset_for_tests()
    env = {"E1_OPT": "exact", "E1_OPT_DET": "yes"}
    for f in list(sys.meta_path):
        if isinstance(f, _autoload.Finder):
            sys.meta_path.remove(f)
    died = []
    # Stub for os._exit.
    monkeypatch.setattr(_autoload, "_die", lambda code: died.append(code) or (_ for _ in ()).throw(SystemExit(code)))
    try:
        _autoload.install(env)
        assert False, "install must exit 3"
    except SystemExit as e:
        assert e.code == 3 and died == [3]
    assert "[e1-opt] NOT ACTIVE: E1_OPT_DET must be 0 or 1, got 'yes'" in capsys.readouterr().out
    for f in list(sys.meta_path):
        if isinstance(f, _autoload.Finder):
            sys.meta_path.remove(f)
    monkeypatch.setenv(stack.ENV_DET, "on")
    stack._reset_for_tests()
    rc = cli.main(["check", "--variant", box["variant"], "--mode", "exact"])
    assert rc == 3 and "E1_OPT_DET must be 0 or 1, got 'on'" in capsys.readouterr().out
