"""Tests for the kit's opt_core settings, build backend and run.sh."""

import os
import shutil
import subprocess
import sys

import pytest

from ._paths import ROOT as MODEL_OPT

OPT = os.path.join(MODEL_OPT, "opt")
CORE = os.path.normpath(os.path.join(OPT, "..", "..", "common", "opt_core"))


def _pin_table():
    import tomllib

    with open(os.path.join(OPT, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)["tool"]["opt_core"]


def test_pin_names_the_imported_core():
    opt_core = pytest.importorskip("opt_core")
    from opt_core.gates import core_pin, core_pin_check

    pin = core_pin(os.path.join(OPT, "pyproject.toml"))
    assert {"path", "version", "abs_path"} <= set(pin)
    from opt_core.gates import version_tuple

    assert version_tuple(opt_core.__version__) >= version_tuple(pin["version"])
    assert os.path.normpath(pin["abs_path"]) == CORE
    g = core_pin_check(os.path.join(OPT, "pyproject.toml"))
    assert g.ok and g.details["imported"]["version"] and g.details["imported"]["package_dir"]


def test_core_gate_refuses_by_name_without_the_core(tmp_path):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": OPT,
        "MODEL_OPT": MODEL_OPT,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    r = subprocess.run(
        [sys.executable, "-S", "-m", "ef2inv_opt", "check", "--mode", "exact"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    assert (
        r.returncode == 3 and "NOT ACTIVE: reason=core_missing:opt_core" in r.stderr and "Traceback" not in r.stderr
    ), r.stderr[-400:]


def test_pyproject_declares_the_custom_backend_and_ships_no_pth():
    text = open(os.path.join(OPT, "pyproject.toml"), encoding="utf-8").read()
    assert 'build-backend = "_build_backend"' in text and 'backend-path = ["."]' in text
    assert not [f for f in os.listdir(OPT) if f.endswith("_autoload.pth")]


def test_run_sh_parses_and_names_the_core():
    run_sh = os.path.join(MODEL_OPT, "run.sh")
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n", run_sh], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        r = subprocess.run(
            ["bash", "-n", os.path.join(MODEL_OPT, "configs", "h100.env")], capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
    text = open(run_sh, encoding="utf-8").read()
    assert 'python -c "import opt_core"' in text and "common/opt_core -e" in text
    r = subprocess.run(["bash", run_sh], capture_output=True, text=True)
    assert r.returncode == 2 and "run.sh design" in r.stderr
