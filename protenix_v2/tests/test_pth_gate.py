"""Test that, without --mode, run.sh needs the kit's startup hook for a non-off PROTENIX_OPT."""

import json
import os
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

import pytest

from conftest import HAS_DURABLE_OPT_CORE

HERE = Path(__file__).resolve().parent.parent
RUN = HERE / "run.sh"
OPT = HERE / "opt"
PTH = "protenix_opt_autoload.pth"
GATE_LINE = "NOT ACTIVE: PROTENIX_OPT="


def _venv(tmp_path, name):
    d = tmp_path / name
    venv.EnvBuilder(with_pip=False, symlinks=True).create(d)
    py = d / "bin" / "python"
    site = subprocess.run(
        [str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    # Share this interpreter's packages, but not the startup hook of a kit installed there.
    Path(site, "packages.pth").write_text(f"{sysconfig.get_path('purelib')}\n{HERE.parent / 'common' / 'opt_core'}\n")
    return d, py, Path(site)


def _run(py_dir, cmd, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROTENIX_OPT") and k != "PYTHONPATH"}
    env["PATH"] = f"{py_dir / 'bin'}:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # configs/h100.env requires the weights root, though nothing here reads weights.
    env.setdefault("PROTENIX_ROOT_DIR", str(py_dir / "weights"))
    env.update(extra_env or {})
    r = subprocess.run(["bash", str(RUN), *cmd], env=env, capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def _hook_live(py, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROTENIX_OPT") and k != "PYTHONPATH"}
    env.update(extra_env or {})
    r = subprocess.run(
        [str(py), "-c", "import sys; print('protenix_opt._autoload' in sys.modules)"],
        env=env,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() == "True"


@pytest.fixture(scope="module")
def venvs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("venvs")
    a, py_a, site_a = _venv(tmp, "A")
    b, py_b, site_b = _venv(tmp, "B")
    r = subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "--ignore-installed",
            "--prefix", str(a), "-e", str(OPT),
        ],
        capture_output=True,
        text=True,
    )
    # If pip can't build the editable install, write the .pth files by hand.
    if r.returncode != 0 or not (site_a / PTH).is_file():
        site_a.mkdir(parents=True, exist_ok=True)
        (site_a / PTH).write_text((OPT / PTH).read_text())
        (site_a / "protenix_opt_tree.pth").write_text(str(OPT) + "\n")
    assert (site_a / PTH).is_file() and _hook_live(py_a), (
        "venv A must carry the kit's .pth in site and the hook must be live"
    )
    assert not (site_b / PTH).exists() and not _hook_live(py_b)
    return {"A": (a, py_a, site_a), "B": (b, py_b, site_b)}


def test_venv_A_env_route_passes_the_gate(venvs):
    a, py_a, site_a = venvs["A"]
    rc, out = _run(a, ["check", "--config", "h100"], {"PROTENIX_OPT": "exact"})
    assert GATE_LINE not in out, out[-800:]


def test_venv_B_env_route_refuses_by_name(venvs):
    b, py_b, site_b = venvs["B"]
    for verb in ("pred", "check", "warm"):
        rc, out = _run(b, [verb, "--config", "h100"], {"PROTENIX_OPT": "exact", "PYTHONPATH": str(OPT)})
        lines = [l for l in out.splitlines() if GATE_LINE in l]
        assert rc == 3 and len(lines) == 1, (verb, rc, out[-800:])
        assert "absent from the searched sites" in lines[0] and str(site_b) in lines[0] and "pip install -e" in lines[0]


def test_venv_B_mode_route_is_not_gated(venvs):
    b, py_b, site_b = venvs["B"]
    rc, out = _run(b, ["check", "--config", "h100", "--mode", "exact"], {"PYTHONPATH": str(OPT)})
    assert GATE_LINE not in out, out[-800:]
    if subprocess.run([str(py_b), "-c", "import protenix, torch"], capture_output=True).returncode == 0:
        assert "[protenix-opt] DRY-RUN" in out or "[protenix-opt] NOT ACTIVE: no CUDA device" in out, out[-800:]


def test_off_is_exempt_in_venv_B(venvs):
    b, py_b, site_b = venvs["B"]
    rc, out = _run(b, ["check", "--config", "h100"], {"PROTENIX_OPT": "off", "PYTHONPATH": str(OPT)})
    assert GATE_LINE not in out, out[-800:]


def test_copy_on_pythonpath_is_refused_as_never_processed(venvs, tmp_path):
    b, py_b, site_b = venvs["B"]
    d = tmp_path / "pp"
    d.mkdir()
    (d / PTH).write_text((OPT / PTH).read_text())
    (d / "protenix_opt").symlink_to(OPT / "protenix_opt")
    rc, out = _run(b, ["pred", "--config", "h100"], {"PROTENIX_OPT": "exact", "PYTHONPATH": str(d)})
    assert (
        rc == 3
        and "NOT ACTIVE: reason=core_pin_unreadable: no pyproject.toml with [tool.opt_core] at or above "
        + str(d / "protenix_opt")
        in out
    ), out[-800:]
    if not HAS_DURABLE_OPT_CORE:
        pytest.skip(
            "opt_core is reachable only via this process's own PYTHONPATH, not a durable site "
            "install; configs/h100.env's own stack-key probe needs the real thing before this "
            "scenario's gate line is ever reached"
        )
    (d / "pyproject.toml").symlink_to(OPT / "pyproject.toml")
    rc, out = _run(b, ["pred", "--config", "h100"], {"PROTENIX_OPT": "exact", "PYTHONPATH": str(d)})
    lines = [l for l in out.splitlines() if GATE_LINE in l]
    assert rc == 3 and len(lines) == 1 and "a copy on PYTHONPATH at" in lines[0] and str(d / PTH) in lines[0], out[
        -800:
    ]


def test_broken_pth_in_site_is_refused_as_present_but_not_processed(tmp_path):
    c, py_c, site_c = _venv(tmp_path, "C")
    site_c.mkdir(parents=True, exist_ok=True)
    (site_c / PTH).write_text("import protenix_opt_no_such_module_autoload\n")
    rc, out = _run(c, ["pred", "--config", "h100"], {"PROTENIX_OPT": "exact", "PYTHONPATH": str(OPT)})
    lines = [l for l in out.splitlines() if GATE_LINE in l]
    assert rc == 3 and len(lines) == 1 and "present but not processed" in lines[0] and str(site_c / PTH) in lines[0], (
        out[-800:]
    )


def test_user_site_install_passes_the_gate(tmp_path):
    py = Path(sys.executable)
    ub = tmp_path / "userbase"
    env0 = {"PYTHONUSERBASE": str(ub), "PYTHONPATH": str(OPT)}
    r = subprocess.run(
        [str(py), "-c", "import site, json; print(json.dumps([site.ENABLE_USER_SITE, site.getusersitepackages()]))"],
        env={**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, **env0},
        capture_output=True,
        text=True,
    )
    enabled, usp = json.loads(r.stdout.strip())
    if not enabled:
        pytest.skip(
            f"{py}: the user site is disabled for this interpreter (a venv) — the user-site form does not exist here"
        )
    Path(usp).mkdir(parents=True, exist_ok=True)
    (Path(usp) / PTH).write_text((OPT / PTH).read_text())
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "python").symlink_to(py)
    assert _hook_live(py, env0), "the user-site .pth must make the hook live in the route's own python"
    rc, out = _run(tmp_path, ["check", "--config", "h100"], {"PROTENIX_OPT": "exact", **env0})
    assert GATE_LINE not in out, out[-800:]


def test_exported_selection_does_not_kill_the_presence_probes(venvs, tmp_path):
    """Check that, with PROTENIX_OPT exported, a mismatched opt_core is not reported as a missing protenix_opt."""
    a, py_a, site_a = venvs["A"]
    shadow = tmp_path / "shadow" / "opt_core"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text('__version__ = "0.0.0-shadow"\n')
    for argv in (
        ["pred", "--config", "h100", "--input", "x", "--out_dir", str(tmp_path / "o")],
        ["check", "--config", "h100"],
        ["check"],
    ):
        rc, out = _run(a, argv, {"PROTENIX_OPT": "exact", "PYTHONPATH": str(tmp_path / "shadow")})
        assert "is not installed" not in out, (argv, rc, out[-600:])
        assert (
            rc == 3
            and "[protenix-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core " in out
            and "0.0.0-shadow" in out
        ), (argv, rc, out[-600:])
