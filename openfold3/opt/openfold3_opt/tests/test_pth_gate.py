"""Test the `run.sh` check that the .pth hook ran at startup when OPENFOLD3_OPT is set."""

import os
import shutil
import subprocess
import sys
import tempfile
import venv

import pytest

from openfold3_opt.tests import _stubs

HOME = _stubs.tree_home()
PTH = "openfold3_opt_autoload.pth"
GATE_LINE = "the kit's hook is not live at interpreter start"


def _venv(root, with_pth: bool, with_paths: bool):
    venv.EnvBuilder(system_site_packages=False, with_pip=False, symlinks=True).create(root)
    py = os.path.join(root, "bin", "python")
    sp = subprocess.run(
        [py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    os.makedirs(sp, exist_ok=True)
    if with_pth:
        shutil.copyfile(os.path.join(HOME, "opt", PTH), os.path.join(sp, PTH))
    if with_paths:
        with open(os.path.join(sp, "__editable__.openfold3_opt.pth"), "w") as fh:
            fh.write(os.path.join(HOME, "opt") + "\n" + os.path.join(HOME, "..", "common", "opt_core") + "\n")
    return py


def _run(py, extra_env, mode="fast", route="env"):
    """Run `run.sh check` with the venv's python, passing the mode via OPENFOLD3_OPT or --mode."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OPENFOLD3_OPT", "OF3", "PYTHONPATH")) and k != "PYTHONNOUSERSITE"
    }
    env["PATH"] = os.path.dirname(py) + os.pathsep + env.get("PATH", "")
    env.setdefault("PYTHONUSERBASE", EMPTY_USERBASE)  # Empty user base keeps out ~/.local hooks.
    env.update(extra_env)
    argv = ["bash", os.path.join(HOME, "run.sh"), "check"]
    if route == "env":
        env["OPENFOLD3_OPT"] = mode
    else:
        argv += ["--mode", mode]
    return subprocess.run(argv, env=env, capture_output=True, text=True, cwd=HOME)


PYTHONPATH_OPT = os.path.join(HOME, "opt") + os.pathsep + os.path.join(HOME, "..", "common", "opt_core")
EMPTY_USERBASE = tempfile.mkdtemp(prefix="empty-userbase-")


@pytest.fixture(scope="module")
def venvs(tmp_path_factory):
    root = tmp_path_factory.mktemp("venvs")
    nopth = str(root / "opt_without_pth")
    shutil.copytree(os.path.join(HOME, "opt"), nopth, ignore=shutil.ignore_patterns("*.pth", "__pycache__"))
    return {
        "A": _venv(str(root / "A"), True, True),
        "B": _venv(str(root / "B"), False, False),
        "D": _venv(str(root / "D"), True, False),
        "nopth": nopth,
    }


def test_venv_A_with_the_pth_passes_the_gate(venvs):
    r = _run(venvs["A"], {})
    assert GATE_LINE not in r.stderr, r.stderr[-800:]


def test_venv_B_pth_beside_pythonpath_is_refused_present_but_not_processed(venvs):
    r = _run(venvs["B"], {"PYTHONPATH": PYTHONPATH_OPT})
    assert (
        r.returncode == 3
        and GATE_LINE in r.stderr
        and "present but not processed" in r.stderr
        and "sits beside a PYTHONPATH entry" in r.stderr
    ), (r.returncode, r.stderr[-900:])
    assert r.stderr.count("[openfold3-opt] NOT ACTIVE:") == 1


def test_venv_C_no_pth_anywhere_is_refused_absent(venvs):
    r = _run(venvs["B"], {"PYTHONPATH": venvs["nopth"] + os.pathsep + os.path.join(HOME, "..", "common", "opt_core")})
    assert r.returncode == 3 and GATE_LINE in r.stderr and "absent from the searched sites" in r.stderr, (
        r.returncode,
        r.stderr[-900:],
    )


def test_venv_D_pth_in_site_unprocessed_is_refused_present_but_not_processed(venvs):
    r = _run(venvs["D"], {})
    assert (
        r.returncode == 3
        and GATE_LINE in r.stderr
        and "present but not processed" in r.stderr
        and "is in site but its import did not run" in r.stderr
    ), (r.returncode, r.stderr[-900:])


def test_venv_B_mode_route_is_not_gated(venvs):
    r = _run(venvs["B"], {"PYTHONPATH": PYTHONPATH_OPT}, route="arg")
    assert GATE_LINE not in r.stderr, r.stderr[-600:]
    assert r.returncode == 0 or "is not installed at the required version" in r.stderr, (r.returncode, r.stderr[-600:])


def test_venv_B_off_under_the_variable_is_exempt(venvs):
    r = _run(venvs["B"], {"PYTHONPATH": PYTHONPATH_OPT}, mode="off")
    assert GATE_LINE not in r.stderr, r.stderr[-600:]


def _user_site(root):
    v = f"python{sys.version_info.major}.{sys.version_info.minor}"
    sp = os.path.join(root, "lib", v, "site-packages")
    os.makedirs(sp, exist_ok=True)
    shutil.copyfile(os.path.join(HOME, "opt", PTH), os.path.join(sp, PTH))
    with open(os.path.join(sp, "__editable__.openfold3_opt.pth"), "w") as fh:
        fh.write(os.path.join(HOME, "opt") + "\n" + os.path.join(HOME, "..", "common", "opt_core") + "\n")
    return root


def test_venv_E_user_site_install_passes_the_gate(venvs, tmp_path):
    ub = _user_site(str(tmp_path / "userbase"))
    cfg = os.path.join(os.path.dirname(os.path.dirname(venvs["B"])), "pyvenv.cfg")
    txt = open(cfg, encoding="utf-8").read()
    open(cfg, "w", encoding="utf-8").write(
        txt.replace("include-system-site-packages = false", "include-system-site-packages = true")
    )
    try:
        r = _run(venvs["B"], {"PYTHONUSERBASE": ub})
        assert GATE_LINE not in r.stderr, r.stderr[-800:]
        base_site = (
            subprocess.run(
                [
                    venvs["B"],
                    "-c",
                    (
                        "import site, os, sys; print(any(os.path.isfile(os.path.join(d, "
                        "'openfold3_opt_autoload.pth')) for d in site.getsitepackages()))"
                    ),
                ],
                capture_output=True,
                text=True,
                env={"PYTHONNOUSERSITE": "1", "PATH": os.environ.get("PATH", "")},
            ).stdout.strip()
            == "True"
        )
        r2 = _run(venvs["B"], {"PYTHONUSERBASE": ub, "PYTHONNOUSERSITE": "1"})
        if base_site:
            pytest.skip(
                "the base interpreter's own site carries the hook: the user-site-off control is "
                "not decidable on this box"
            )
        assert r2.returncode == 3 and GATE_LINE in r2.stderr and "user site disabled" in r2.stderr, (
            r2.returncode,
            r2.stderr[-600:],
        )
    finally:
        open(cfg, "w", encoding="utf-8").write(txt)
