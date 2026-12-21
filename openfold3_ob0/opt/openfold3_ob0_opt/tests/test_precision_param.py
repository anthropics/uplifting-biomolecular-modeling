"""Test that fast mode runs in bf16."""

import os
import sys
import types

import pytest

from openfold3_ob0_opt import _autoload, cli, modes, precision
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()
CLEAN = {k: v for k, v in os.environ.items() if not k.startswith(modes.SWITCH_PREFIXES + ("OPENFOLD3_OB0_OPT",))}


def test_fast_is_bf16():
    assert modes.FAST_PRECISION == "bf16" and ("fast", None) not in modes.LINE_PARAMS
    r = modes.resolve("fast", HOME, environ=dict(CLEAN))
    assert r.precision == "bf16" and not r.conflicts
    assert modes.resolve("exact", HOME, environ=dict(CLEAN)).precision is None
    from openfold3_ob0_opt import stock_pred

    fast = modes.LINES[("fast", None)]
    assert cli.row_yaml(HOME, fast, mode="fast") == os.path.join(HOME, modes.STOCK_YAML)
    assert stock_pred.effective_precision(cli.row_yaml(HOME, fast, mode="fast")) == precision.BF16_MIXED == "bf16-mixed"


def test_no_precision_flag_or_variable():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["pred", "--mode", "fast", "--precision", "bf16", "--query-json", "q.json", "--output-dir", "o"]
        )
    assert "OPENFOLD3_OB0_OPT_PRECISION" not in _autoload.DECLARED
    with pytest.raises(SystemExit) as e:
        _autoload.install({"OPENFOLD3_OB0_OPT": "exact", "OPENFOLD3_OB0_OPT_PRECISION": "fp32"})
    assert e.value.code == 3


def test_env_route_fast_arms_the_finder():
    from opt_core.autoload import Finder

    f = _autoload.install({"OPENFOLD3_OB0_OPT": "fast"})
    try:
        assert isinstance(f, Finder) and f.mode == "fast" and f.armed
    finally:
        sys.meta_path.remove(f)


def _stub_runner_module(monkeypatch, default="32-true"):
    """Install a stub openfold3.entry_points.experiment_runner module.

    The stub follows experiment_runner.py ExperimentRunner.__init__.
    """
    mod = types.ModuleType(precision.TARGET)

    class PlTrainerArgs:
        def __init__(self, precision=default):
            self.precision = precision

    class ExperimentRunner:
        def __init__(self, experiment_config):
            self.experiment_config = experiment_config
            self.pl_trainer_args = experiment_config.pl_trainer_args

    class InferenceExperimentRunner(ExperimentRunner):
        def __init__(self, experiment_config, extra=None):
            super().__init__(experiment_config)
            self.extra = extra

    mod.PlTrainerArgs, mod.ExperimentRunner, mod.InferenceExperimentRunner = (
        PlTrainerArgs,
        ExperimentRunner,
        InferenceExperimentRunner,
    )
    monkeypatch.setitem(sys.modules, precision.TARGET, mod)
    return mod


def _fresh_patch():
    from opt_core import autoload as core_autoload

    p = core_autoload._PATCHES.pop((precision.TARGET, precision.ATTR), None)
    if p is not None:
        p.restore() if p.state == "installed" else p.disarm()


def test_fast_precision_wins_where_the_trainer_reads_it(monkeypatch, capsys):
    """Check that fast mode overrides an fp32 config and logs one line."""
    _fresh_patch()
    mod = _stub_runner_module(monkeypatch)
    try:
        p = precision.install()
        assert p.state == "installed" and precision.PATCH is p
        cfg = types.SimpleNamespace(pl_trainer_args=mod.PlTrainerArgs("32-true"))
        r = mod.InferenceExperimentRunner(cfg, extra=1)
        assert r.pl_trainer_args.precision == "bf16-mixed" == precision.BF16_MIXED and r.extra == 1
        err = capsys.readouterr().err
        assert (
            err.count("\n") == 1
            and err
            == "[openfold3_ob0-opt] fast: changing pl_trainer_args.precision from '32-true' to "
            "'bf16-mixed', as fast mode requires\n"
        ), err
    finally:
        _fresh_patch()


def test_fast_precision_is_silent_under_the_composed_yaml(monkeypatch, capsys):
    """Check that a bf16-mixed config is left unchanged without logging."""
    _fresh_patch()
    mod = _stub_runner_module(monkeypatch)
    try:
        precision.install()
        r = mod.ExperimentRunner(types.SimpleNamespace(pl_trainer_args=mod.PlTrainerArgs("bf16-mixed")))
        assert r.pl_trainer_args.precision == "bf16-mixed" and capsys.readouterr().err == ""
    finally:
        _fresh_patch()


def test_fast_precision_names_a_changed_upstream_shape(monkeypatch):
    _fresh_patch()
    mod = _stub_runner_module(monkeypatch)

    class Bare:
        def __init__(self, experiment_config):
            self.experiment_config = experiment_config

    mod.ExperimentRunner = Bare
    try:
        precision.install()
        with pytest.raises(
            RuntimeError,
            match=(
                "precision_bf16: openfold3.entry_points.experiment_runner.ExperimentRunner has no "
                "pl_trainer_args.precision"
            ),
        ):
            mod.ExperimentRunner(types.SimpleNamespace())
    finally:
        _fresh_patch()


def test_fast_activation_installs_the_precision_patch_and_other_modes_do_not():
    src = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "stack.py"), encoding="utf-8").read()
    head = src.split("_precision.install()")[0].splitlines()
    assert src.count("_precision.install()") == 1 and any(
        l.strip().startswith('if mode == "fast":') for l in head[-3:]
    ), head[-3:]
