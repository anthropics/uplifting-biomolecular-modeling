"""Check that every entry point exits 3 if opt_core is missing or stale."""

import glob
import os
import shutil
import subprocess
import sys
import venv

import pytest

from . import core_src
from mosaic_opt import _core_gate

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # mosaic/
PIN = _core_gate.read_table(os.path.join(KIT, "opt", "pyproject.toml"), "tool." + _core_gate.PIN_TABLE)
PINNED_VERSION = PIN["version"]


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """Build a temporary kit copy without opt_core, plus stub packages and a venv."""
    tmp = str(tmp_path_factory.mktemp("gate"))
    kit = os.path.join(tmp, "mosaic")
    os.makedirs(os.path.join(kit, "opt"))
    shutil.copytree(
        os.path.join(KIT, "opt", "mosaic_opt"),
        os.path.join(kit, "opt", "mosaic_opt"),
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    for rel in ("opt/pyproject.toml", "opt/_build_backend.py", "opt/mosaic_opt_autoload.pth", "run.sh"):
        shutil.copy(os.path.join(KIT, *rel.split("/")), os.path.join(kit, *rel.split("/")))
    shutil.copytree(os.path.join(KIT, "configs"), os.path.join(kit, "configs"))
    shadow = os.path.join(tmp, "shadow")
    os.makedirs(os.path.join(shadow, "opt_core"))
    open(os.path.join(shadow, "opt_core", "__init__.py"), "w").write('__version__ = "0.2.5"\n')
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir)
    wrapper = os.path.join(bindir, "python")
    open(wrapper, "w").write(f'#!/bin/sh\nexec {sys.executable} -S "$@"\n')
    os.chmod(wrapper, 0o755)
    fake = os.path.join(tmp, "fake")
    os.makedirs(os.path.join(fake, "mosaic"))
    open(os.path.join(fake, "mosaic", "__init__.py"), "w").write("")
    site_dir = os.path.join(tmp, "site")
    os.makedirs(site_dir)
    shutil.copy(os.path.join(KIT, "opt", "mosaic_opt_autoload.pth"), site_dir)
    vdir = os.path.join(tmp, "venv")
    venv.create(vdir, with_pip=False, symlinks=True)
    vsite = glob.glob(os.path.join(vdir, "lib", "python*", "site-packages"))[0]
    shutil.copy(os.path.join(KIT, "opt", "mosaic_opt_autoload.pth"), vsite)
    open(os.path.join(vsite, "_kit_tree.pth"), "w").write(os.path.join(kit, "opt") + "\n")
    assert not os.path.exists(os.path.join(tmp, "common"))
    return {
        "tmp": tmp,
        "kit": kit,
        "opt": os.path.join(kit, "opt"),
        "shadow": shadow,
        "bin": bindir,
        "fake": fake,
        "site": site_dir,
        "vbin": os.path.join(vdir, "bin"),
    }


CORES = ["absent", "stale"]


def _paths(tree, core):
    return {"absent": [], "stale": [tree["shadow"]], "pinned": [core_src()]}[core] + [tree["opt"]]


def _env(tree, core, extra=None):
    env = {
        "PATH": tree["bin"] + os.pathsep + os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join(_paths(tree, core)),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": tree["tmp"],
        "LANG": "C.UTF-8",
    }
    env.update(extra or {})
    return env


def _assert_refused(r, core, marker=None):
    want = "NOT ACTIVE: reason=core_missing:opt_core" if core == "absent" else "NOT ACTIVE: reason=core_mismatch:"
    assert r.returncode == 3, (r.returncode, r.stderr[-800:], r.stdout[-300:])
    assert r.stderr.count("NOT ACTIVE") == 1 and want in r.stderr and r.stderr.count("[mosaic-opt] NOT ACTIVE") == 1, (
        r.stderr[-800:]
    )
    assert "v" + PINNED_VERSION in r.stderr, r.stderr[-800:]
    if core == "stale":
        assert "v0.2.5" in r.stderr, r.stderr[-800:]
    assert (
        "Traceback" not in r.stderr and "Error processing line" not in r.stderr and "Fatal Python error" not in r.stderr
    ), r.stderr[-800:]
    if marker:
        assert marker not in r.stdout, r.stdout[-300:]


@pytest.mark.parametrize("core", CORES)
def test_python_dash_m(tree, core):
    r = subprocess.run(
        ["python", "-m", "mosaic_opt", "check", "--mode", "exact"],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core)


@pytest.mark.parametrize("core", CORES)
def test_console_script_body(tree, core):
    """Run the same code as the `mosaic-opt` console script."""
    r = subprocess.run(
        [
            "python",
            "-c",
            "import re, sys; from mosaic_opt.__main__ import main; sys.exit(main())",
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
    "call", ["k.enable('exact')", "k.enable('off')", "k.status()", "k.stack", "k.report", "k.det", "k.warm"]
)
def test_in_process_entries(tree, core, call):
    r = subprocess.run(
        ["python", "-c", f"import mosaic_opt as k; {call}; print('BODY RAN')"],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core, marker="BODY RAN")


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "stmt", ["from mosaic_opt import stack", "from mosaic_opt import *"], ids=["from-import-stack", "star-import"]
)
def test_import_statements_of_core_backed_names(tree, core, stmt):
    r = subprocess.run(
        ["python", "-c", f"{stmt}; print('BODY RAN')"],
        env=_env(tree, core),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core, marker="BODY RAN")


@pytest.mark.parametrize("core", CORES)
def test_in_process_entry_under_the_variable(tree, core):
    r = subprocess.run(
        ["python", "-c", "import mosaic_opt as k; k.enable('exact'); print('BODY RAN')"],
        env=_env(tree, core, {"MOSAIC_OPT": "exact"}),
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    _assert_refused(r, core, marker="BODY RAN")


@pytest.mark.parametrize("core", CORES)
def test_package_import_autoload_and_mode_table_stay_core_free(tree, core):
    """Check that importing the package does not load opt_core.report."""
    prog = (
        "import mosaic_opt as k, mosaic_opt._autoload, sys; assert k.MODES == ('fast', 'exact', 'big', 'off'); "
        "mods = [getattr(k, n).__name__ for n in k.CORE_FREE]; assert len(mods) == len(k.CORE_FREE), mods; "
        "assert 'opt_core.report' not in sys.modules and 'mosaic_opt._core_gate' not in sys.modules, "
        "sorted(sys.modules); print('INERT')"
    )
    r = subprocess.run(["python", "-c", prog], env=_env(tree, core), capture_output=True, text=True, cwd=tree["tmp"])
    assert r.returncode == 0 and "INERT" in r.stdout and "NOT ACTIVE" not in r.stderr, (r.returncode, r.stderr[-600:])


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "argv",
    [["check", "--mode", "exact"], ["check", "--mode", "off"], ["design", "--mode", "off", "--out", "o"], ["warm"]],
    ids=["check-exact", "check-off", "design-off", "warm-nomode"],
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


def _venv_env(tree, core):
    env = {
        "PATH": tree["vbin"] + os.pathsep + os.environ.get("PATH", ""),
        "MOSAIC_OPT": "exact",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": tree["tmp"],
        "LANG": "C.UTF-8",
    }
    broken = _paths(tree, core)[:-1]
    if broken:
        env["PYTHONPATH"] = os.pathsep.join(broken)
    return env


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "cmd",
    [["bash", "run.sh", "check"], ["bash", "-c", "source configs/h100.env || exit $?; echo REACHED"]],
    ids=["run.sh-check", "source-h100.env"],
)
def test_variable_form_on_an_installed_pth(tree, core, cmd):
    r = subprocess.run(cmd, env=_venv_env(tree, core), capture_output=True, text=True, cwd=tree["kit"])
    _assert_refused(r, core, marker="REACHED")
    assert "not importable" not in r.stderr, r.stderr[-800:]


def test_variable_form_probe_is_inert_on_the_venv(tree):
    env = dict(_venv_env(tree, "absent"), MOSAIC_OPT="")
    r = subprocess.run(
        ["python", "-c", "import mosaic_opt, sys; print(mosaic_opt.__file__); assert 'opt_core' not in sys.modules"],
        env=env,
        capture_output=True,
        text=True,
        cwd=tree["tmp"],
    )
    assert r.returncode == 0 and r.stdout.startswith(os.path.join(tree["opt"], "mosaic_opt")) and r.stderr == "", (
        r.returncode,
        r.stdout,
        r.stderr[-600:],
    )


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


def _pth_child(tree, core, mode_env, prog_tail="import mosaic; print('stock ran')"):
    paths = _paths(tree, core) + [tree["fake"]]
    prog = f"import sys, site; sys.path[:0] = {paths!r}; site.addsitedir({tree['site']!r}); {prog_tail}"
    env = {"PATH": os.environ.get("PATH", ""), "HOME": tree["tmp"], "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update(mode_env)
    return subprocess.run([sys.executable, "-S", "-c", prog], env=env, capture_output=True, text=True, cwd=tree["tmp"])


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_real_pth_under_a_set_variable(tree, core, mode):
    _assert_refused(_pth_child(tree, core, {"MOSAIC_OPT": mode}), core, marker="stock ran")


@pytest.mark.parametrize("core", CORES)
def test_real_pth_off_and_unset_stay_inert_whatever_the_core(tree, core):
    for mode_env in ({"MOSAIC_OPT": "off"}, {"MOSAIC_OPT": ""}, {}):
        r = _pth_child(
            tree,
            core,
            mode_env,
            prog_tail="import mosaic, sys; assert 'opt_core.report' not in sys.modules; print('stock ran')",
        )
        assert (
            r.returncode == 0
            and "stock ran" in r.stdout
            and "NOT ACTIVE" not in r.stderr
            and "Error processing line" not in r.stderr
        ), (mode_env, r.returncode, r.stderr[-600:])


def test_real_pth_on_the_pinned_core_arms_the_hook_and_the_program_runs(tree):
    r = _pth_child(
        tree,
        "pinned",
        {"MOSAIC_OPT": "exact"},
        prog_tail=(
            "import sys; print('finder armed' if any(type(f).__name__ == 'Finder' for f in "
            "sys.meta_path) else 'no finder')"
        ),
    )
    assert r.returncode == 0 and "finder armed" in r.stdout and "NOT ACTIVE" not in r.stderr, (
        r.returncode,
        r.stdout[-300:],
        r.stderr[-600:],
    )
