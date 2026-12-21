"""Check that entry points exit with an error when opt_core is missing or too old."""

import os
import shutil
import subprocess
import sys

import pytest

from .. import _core_gate, stack

KIT = stack.tree_home()
OPT = stack.opt_home()
PIN = _core_gate.read_table(os.path.join(OPT, "pyproject.toml"), "tool.opt_core")
PINNED_V = "v" + PIN["version"]
STALE_V = "v0.2.5"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("gate"))
    kit = os.path.join(tmp, "caliby")
    os.makedirs(os.path.join(kit, "opt"))
    shutil.copytree(
        os.path.join(OPT, "caliby_opt"),
        os.path.join(kit, "opt", "caliby_opt"),
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    for rel in ("opt/pyproject.toml", "opt/_build_backend.py", "opt/caliby_opt_autoload.pth", "run.sh"):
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
    os.makedirs(os.path.join(fake, "caliby"))
    open(os.path.join(fake, "caliby", "__init__.py"), "w").write("print('BODY RAN')\n")
    site_dir = os.path.join(tmp, "site")
    os.makedirs(site_dir)
    shutil.copy(os.path.join(OPT, "caliby_opt_autoload.pth"), site_dir)
    work = os.path.join(tmp, "work")
    os.makedirs(work)
    assert not os.path.exists(os.path.join(tmp, "common")) and not os.path.exists(
        os.path.join(kit, "opt", "caliby_opt", "tests")
    )
    return {
        "tmp": tmp,
        "kit": kit,
        "opt": os.path.join(kit, "opt"),
        "shadow": shadow,
        "bin": bindir,
        "fake": fake,
        "site": site_dir,
        "work": work,
    }


CORES = ["absent", "stale"]


def _paths(tree, core):
    return {"absent": [], "stale": [tree["shadow"]]}[core] + [tree["opt"]]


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


def _run(argv, tree, core, extra=None):
    return subprocess.run(
        argv, env=_env(tree, core, extra), capture_output=True, text=True, cwd=tree["work"], timeout=120
    )


def _assert_refused(r, core, marker=None):
    want = "NOT ACTIVE: reason=core_missing:opt_core" if core == "absent" else "NOT ACTIVE: reason=core_mismatch:"
    assert r.returncode == 3, (r.returncode, r.stderr[-800:], r.stdout[-300:])
    assert (
        r.stderr.count("NOT ACTIVE") == 1 and want in r.stderr and r.stderr.count(f"[{stack.TAG}] NOT ACTIVE") == 1
    ), r.stderr[-800:]
    assert PINNED_V in r.stderr, r.stderr[-800:]
    if core == "stale":
        assert STALE_V in r.stderr, r.stderr[-800:]
    assert "Traceback" not in r.stderr and "Error processing line" not in r.stderr, r.stderr[-800:]
    assert "BODY RAN" not in r.stdout, r.stdout[-300:]
    if marker:
        assert marker not in r.stdout, r.stdout[-300:]


@pytest.mark.parametrize("core", CORES)
def test_python_dash_m(tree, core):
    _assert_refused(_run(["python", "-m", "caliby_opt", "check", "--mode", "fast", "--no-gpu"], tree, core), core)


@pytest.mark.parametrize("core", CORES)
def test_console_script_body(tree, core):
    r = _run(
        [
            "python",
            "-c",
            "import re, sys; from caliby_opt.__main__ import main; sys.exit(main())",
            "check",
            "--mode",
            "fast",
            "--no-gpu",
        ],
        tree,
        core,
    )
    _assert_refused(r, core)


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "call",
    [
        "k.enable('fast')",
        "k.enable('off')",
        "k.status()",
        "k.check('fast', need_gpu=False)",
        "k.check('off', need_gpu=False)",
    ],
)
def test_in_process_entries(tree, core, call):
    _assert_refused(
        _run(["python", "-c", f"import caliby_opt as k; {call}; print('BODY RAN')"], tree, core),
        core,
        marker="BODY RAN",
    )


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "argv",
    [
        [
            "-m", "caliby_opt.design_run", "--mode", "fast", "--variant", "single", "--out_dir", "o_child",
            "--", "--inputs", "x.cif",
        ],
        ["-s", "-m", "caliby_opt.stock_design", "--variant", "single", "--out_dir", "o_child", "--"],
    ],
    ids=["design_run", "stock_design"],
)
def test_design_children_started_by_hand(tree, core, argv):
    _assert_refused(_run(["python", *argv], tree, core), core)
    assert not os.path.exists(os.path.join(tree["work"], "o_child")), "the child wrote before the gate"


@pytest.mark.parametrize("mode_env", [{}, {"CALIBY_OPT": "fast"}, {"CALIBY_OPT": "off"}], ids=["unset", "fast", "off"])
def test_package_import_and_autoload_stay_core_free(tree, mode_env):
    prog = (
        "import caliby_opt, caliby_opt._autoload, sys; assert 'opt_core' not in sys.modules and sorted(m for m "
        "in sys.modules if m.startswith('caliby_opt')) == ['caliby_opt', 'caliby_opt._autoload'], "
        "sorted(sys.modules); print('INERT')"
    )
    r = _run(["python", "-c", prog], tree, "absent", mode_env)
    assert r.returncode == 0 and "INERT" in r.stdout and "NOT ACTIVE" not in r.stderr, (
        mode_env,
        r.returncode,
        r.stderr[-600:],
    )


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize(
    "argv",
    [
        ["check", "--mode", "fast"],
        ["check", "--mode", "off"],
        ["check"],
        ["design", "--mode", "off", "--input", "x.cif", "--out_dir", "o"],
        ["warm", "--mode", "fast"],
    ],
    ids=["check-fast", "check-off(stock route)", "check(no --mode)", "design-off(stock route)", "warm-fast"],
)
def test_run_sh(tree, core, argv):
    _assert_refused(_run(["bash", os.path.join(tree["kit"], "run.sh"), *argv], tree, core), core)


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("verb", ["check", "design"])
def test_run_sh_mode_from_the_environment(tree, core, verb):
    argv = [verb] if verb == "check" else [verb, "--input", "x.cif", "--out_dir", "o_env"]
    _assert_refused(
        _run(["bash", os.path.join(tree["kit"], "run.sh"), *argv], tree, core, {"CALIBY_OPT": "fast"}), core
    )
    assert not os.path.exists(os.path.join(tree["work"], "o_env"))


@pytest.mark.parametrize("core", CORES)
def test_run_sh_with_config(tree, core):
    _assert_refused(
        _run(["bash", os.path.join(tree["kit"], "run.sh"), "check", "--config", "h100", "--mode", "fast"], tree, core),
        core,
    )


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("mode_env", [{}, {"CALIBY_OPT": "fast"}], ids=["no-env-mode", "CALIBY_OPT=fast"])
def test_source_h100_env(tree, core, mode_env):
    r = _run(
        ["bash", "-c", f"source {os.path.join(tree['kit'], 'configs', 'h100.env')} || exit $?; echo REACHED"],
        tree,
        core,
        mode_env,
    )
    _assert_refused(r, core, marker="REACHED")


def _pth_child(tree, core, mode_env):
    """In a `python -S` subprocess, load the autoload .pth and import a stub caliby."""
    paths = _paths(tree, core) + [tree["fake"]]
    prog = (
        f"import sys, site; sys.path[:0] = {paths!r}; site.addsitedir({tree['site']!r}); import caliby; "
        "print('stock would run here')"
    )
    env = {"PATH": os.environ.get("PATH", ""), "HOME": tree["tmp"], "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update(mode_env)
    return subprocess.run(
        [sys.executable, "-S", "-c", prog], env=env, capture_output=True, text=True, cwd=tree["work"], timeout=120
    )


@pytest.mark.parametrize("core", CORES)
def test_real_pth_trigger_under_the_kit_mode(tree, core):
    _assert_refused(_pth_child(tree, core, {"CALIBY_OPT": "fast"}), core, marker="stock would run here")


@pytest.mark.parametrize("core", CORES)
def test_real_pth_off_and_unset_stay_inert_whatever_the_core(tree, core):
    for mode_env in ({"CALIBY_OPT": "off"}, {"CALIBY_OPT": ""}, {}):
        r = _pth_child(tree, core, mode_env)
        assert r.returncode == 0 and "BODY RAN" in r.stdout and "stock would run here" in r.stdout, (
            mode_env,
            r.returncode,
            r.stderr[-600:],
        )
        assert "NOT ACTIVE" not in r.stderr and "Error processing line" not in r.stderr, (mode_env, r.stderr[-600:])


@pytest.mark.parametrize("core", CORES)
def test_real_pth_unknown_mode_refused_at_the_trigger_before_the_gate(tree, core):
    r = _pth_child(tree, core, {"CALIBY_OPT": "turbo"})
    assert (
        r.returncode == 3
        and r.stderr.count("NOT ACTIVE") == 1
        and f"[{stack.TAG}] NOT ACTIVE: unknown CALIBY_OPT='turbo'" in r.stderr
    ), r.stderr[-600:]
    assert "BODY RAN" not in r.stdout and "stock would run here" not in r.stdout and "Traceback" not in r.stderr, (
        r.stdout[-300:],
        r.stderr[-600:],
    )
