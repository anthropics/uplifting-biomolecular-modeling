"""Test the precision that modes resolve to, and that there is no precision flag or variable."""

import os
import subprocess
import sys

from openfold3_ob0_opt import cli, modes, report, stock_pred
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()
CLEAN = {k: v for k, v in os.environ.items() if not k.startswith(modes.SWITCH_PREFIXES + ("OPENFOLD3_OB0_OPT",))}


def test_the_fast_line_runs_on_the_stock_runner_yaml():
    fast = modes.LINES[("fast", None)]
    assert fast.runner_yaml == modes.STOCK_YAML
    assert cli.line_member(fast, "fast") == modes.STOCK_YAML == cli.line_member(None, "fast")
    assert cli.row_yaml(HOME, fast, mode="fast") == os.path.join(HOME, modes.STOCK_YAML)
    assert stock_pred.effective_precision(os.path.join(HOME, modes.STOCK_YAML)) == "bf16-mixed"
    res = modes.resolve("fast", HOME, environ=CLEAN)
    assert res.precision == modes.FAST_PRECISION == "bf16"
    line = report.activation_line(
        {
            "active": True,
            "mode": "fast",
            "line": None,
            "openfold3_version": _stubs.PIN,
            "precision": res.precision,
            "levers_requested": [],
            "hooks": [],
        }
    )
    assert " precision=bf16 " in line or line.endswith(" precision=bf16")
    big = modes.resolve("big", HOME, environ=CLEAN)
    assert (
        big.precision
        == stock_pred.effective_precision(os.path.join(HOME, modes.LINES[("big", big.line)].runner_yaml))
        == "bf16-mixed"
    )
    assert modes.resolve("exact", HOME, environ=CLEAN).precision is None


def test_there_is_no_precision_switch():
    assert not any("--precision" in getattr(act, "option_strings", ()) for act in cli.build_parser()._actions)
    for sub in [act for act in cli.build_parser()._actions if act.__class__.__name__ == "_SubParsersAction"]:
        for name, sp in sub.choices.items():
            assert not any("--precision" in getattr(act, "option_strings", ()) for act in sp._actions), name
    code = "import os; from openfold3_ob0_opt import _autoload; _autoload.install(dict(os.environ))"
    env = {
        **CLEAN,
        "OPENFOLD3_OB0_OPT": "fast",
        "OPENFOLD3_OB0_OPT_PRECISION": "bf16",
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 3 and "unknown variable(s) OPENFOLD3_OB0_OPT_PRECISION" in r.stderr, r.stderr
