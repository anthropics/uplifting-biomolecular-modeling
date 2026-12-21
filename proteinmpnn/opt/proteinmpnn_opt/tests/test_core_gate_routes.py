"""Test that entry points exit with one NOT ACTIVE line if opt_core is missing or mismatched."""

import glob
import json
import os
import re
import shutil
import site
import subprocess
import sys
import sysconfig

import pytest

from proteinmpnn_opt import TAG, _core_gate
from proteinmpnn_opt.tests import code_of

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TAG_LINE = "[%s] NOT ACTIVE" % TAG
PIN = _core_gate.read_table(os.path.join(KIT, "opt", "pyproject.toml"), "tool." + _core_gate.PIN_TABLE)
PINNED_VERSION = PIN["version"]
STALE_VERSION = "0.2.5"
CORES = ["absent", "stale", "unversioned"]


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """Build a kit copy without opt_core, plus stale and unversioned opt_core stubs."""
    tmp = str(tmp_path_factory.mktemp("gate"))
    kit = os.path.join(tmp, "proteinmpnn")
    os.makedirs(os.path.join(kit, "opt"))
    shutil.copytree(
        os.path.join(KIT, "opt", "proteinmpnn_opt"),
        os.path.join(kit, "opt", "proteinmpnn_opt"),
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    for rel in ("opt/pyproject.toml", "opt/_build_backend.py", "run.sh"):
        shutil.copy(os.path.join(KIT, *rel.split("/")), os.path.join(kit, *rel.split("/")))
    shutil.copytree(os.path.join(KIT, "configs"), os.path.join(kit, "configs"))
    stale = os.path.join(tmp, "stale")
    os.makedirs(os.path.join(stale, "opt_core"))
    open(os.path.join(stale, "opt_core", "__init__.py"), "w").write(f'__version__ = "{STALE_VERSION}"\n')
    unversioned = os.path.join(tmp, "unversioned")
    os.makedirs(os.path.join(unversioned, "opt_core"))
    open(os.path.join(unversioned, "opt_core", "__init__.py"), "w").write("# no __version__ literal\n")
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir)
    wrapper = os.path.join(bindir, "python")
    open(wrapper, "w").write(f'#!/bin/sh\nexec {sys.executable} -S "$@"\n')
    os.chmod(wrapper, 0o755)
    assert not os.path.exists(os.path.join(tmp, "common"))
    return {
        "tmp": tmp,
        "kit": kit,
        "opt": os.path.join(kit, "opt"),
        "stale": stale,
        "unversioned": unversioned,
        "bin": bindir,
    }


def _env(tree, core, extra=None):
    pp = [tree["opt"]] if core == "absent" else [tree[core], tree["opt"]]
    env = {
        "PATH": tree["bin"] + os.pathsep + os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join(pp),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": tree["tmp"],
        "LANG": "C.UTF-8",
    }
    env.update(extra or {})
    return env


def _assert_refused(r, core, marker=None):
    want = "NOT ACTIVE: reason=core_missing:opt_core" if core == "absent" else "NOT ACTIVE: reason=core_mismatch:"
    assert r.returncode == 3, (r.returncode, r.stderr[-800:], r.stdout[-300:])
    assert r.stderr.count("NOT ACTIVE") == 1 and want in r.stderr and r.stderr.count(TAG_LINE) == 1, r.stderr[-800:]
    assert "v" + PINNED_VERSION in r.stderr, r.stderr[-800:]
    if core == "stale":
        assert "found v%s at" % STALE_VERSION in r.stderr, r.stderr[-800:]
    if core == "unversioned":
        assert "found v? at" in r.stderr, r.stderr[-800:]
    assert (
        "Traceback" not in r.stderr
        and "ModuleNotFoundError" not in r.stderr
        and "Error processing line" not in r.stderr
    ), r.stderr[-800:]
    if marker:
        assert marker not in r.stdout, r.stdout[-300:]


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "argv",
    [["check", "--mode", "exact"], ["design", "--mode", "off", "--input", "x", "--out", "o"], ["help"]],
    ids=["check-exact", "design-off", "help"],
)
def test_python_dash_m(tree, core, argv):
    r = subprocess.run(
        ["python", "-m", "proteinmpnn_opt", *argv],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core)


@pytest.mark.parametrize("core", CORES)
def test_console_script_body(tree, core):
    r = subprocess.run(
        [
            "python",
            "-c",
            "import re, sys; from proteinmpnn_opt.__main__ import main; sys.exit(main())",
            "check",
            "--mode",
            "exact",
        ],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core)


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "call",
    ["k.enable('exact', 'soluble')", "k.enable()", "k.status()", "import proteinmpnn_opt.stage"],
    ids=["enable-exact", "enable-env", "status", "stage-import"],
)
def test_in_process_entries(tree, core, call):
    r = subprocess.run(
        ["python", "-c", f"import proteinmpnn_opt as k; {call}; print('BODY RAN')"],
        env=_env(tree, core, {"PROTEINMPNN_OPT": "exact"}),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core, marker="BODY RAN")


@pytest.mark.parametrize("core", CORES)
def test_package_import_stays_core_free(tree, core):
    r = subprocess.run(
        [
            "python",
            "-c",
            (
                "import proteinmpnn_opt as k, sys; assert 'opt_core' not in sys.modules, sorted(sys.modules); assert "
                "[m for m in sys.modules if m.startswith('proteinmpnn_opt')] == ['proteinmpnn_opt'], "
                f"sorted(sys.modules); assert k.TAG == {TAG!r}; print('INERT')"
            ),
        ],
        env=_env(tree, core, {"PROTEINMPNN_OPT": "exact"}),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    assert r.returncode == 0 and "INERT" in r.stdout and "NOT ACTIVE" not in r.stderr, (r.returncode, r.stderr[-600:])


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "argv",
    [
        ["check", "--mode", "exact"],
        ["design", "--mode", "off", "--input", "x", "--out", "o"],
        ["check"],
        ["check", "--config", "h100", "--mode", "exact"],
    ],
    ids=["check-exact", "design-off", "check-default-mode", "check-config-h100"],
)
def test_run_sh(tree, core, argv):
    r = subprocess.run(
        ["bash", os.path.join(tree["kit"], "run.sh"), *argv],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core)


@pytest.mark.parametrize("core", CORES)
def test_source_h100_env(tree, core):
    r = subprocess.run(
        ["bash", "-c", f"source {os.path.join(tree['kit'], 'configs', 'h100.env')} || exit $?; echo REACHED"],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core, marker="REACHED")


def _without_comments(path):
    with open(path, encoding="utf-8") as fh:
        return re.sub(r"(?m)(^|[ \t])#.*", "", fh.read())


def test_run_sh_install_and_usage_are_not_gated(tree):
    r = subprocess.run(
        ["bash", os.path.join(tree["kit"], "run.sh"), "frobnicate"],
        env=_env(tree, "absent"),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    assert r.returncode == 2 and TAG_LINE not in r.stderr and "usage" not in r.stdout, (r.returncode, r.stderr[-400:])
    assert r.stderr.startswith("Usage: bash run.sh "), r.stderr[:400]
    src = _without_comments(os.path.join(tree["kit"], "run.sh"))
    install = [l for l in src.splitlines() if l.startswith('if [ "${1:-}" = install ]')]
    assert len(install) == 1 and src.index(install[0]) < src.index("python -m pip install -e") < src.index(
        "core_gate()"
    ), install


def test_cli_only_no_autoload():
    assert not (
        glob.glob(os.path.join(KIT, "**", "*.pth"), recursive=True)
        + glob.glob(os.path.join(KIT, "**", "_autoload.py"), recursive=True)
    )
    pyproject = _without_comments(os.path.join(KIT, "opt", "pyproject.toml"))
    assert "autoload.pth" not in pyproject
    assert "include-package-data = false" in pyproject
    sites = {
        sysconfig.get_paths()["purelib"],
        sysconfig.get_paths()["platlib"],
        *site.getsitepackages(),
        site.getusersitepackages(),
    }
    assert not [p for s in sites if os.path.isdir(s) for p in glob.glob(os.path.join(s, "proteinmpnn_opt*autoload*"))]
    assert not glob.glob(os.path.join(KIT, "opt", "forward", "**", "*.patch"), recursive=True)
    pkg = os.path.join(KIT, "opt", "proteinmpnn_opt")
    readers = sorted(
        n
        for n in os.listdir(pkg)
        if n.endswith(".py")
        and (
            'os.environ.get(ENV_MODE)' in open(os.path.join(pkg, n), encoding="utf-8").read()
            or 'ENV_MODE = "PROTEINMPNN_OPT"' in open(os.path.join(pkg, n), encoding="utf-8").read()
        )
    )
    assert "stack.py" in readers, readers
    for rel in (
        ("stock", "src", "protein_mpnn_run.py"),
        ("opt", "forward", "mpnn_exact_worker", "addon", "mpnn_worker2.py"),
    ):
        assert "PROTEINMPNN_OPT" not in code_of(open(os.path.join(KIT, *rel), encoding="utf-8").read()), rel
