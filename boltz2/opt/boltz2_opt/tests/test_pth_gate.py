"""Test that run.sh needs the .pth hook for a mode other than `off` set only by BOLTZ2_OPT."""

import os
import re
import shutil
import subprocess
import sys
import venv

from .. import stack

TREE = stack.tree_dir()
GATE = os.path.join(TREE, "opt", "boltz2_opt", "pth_gate.py")
RUN = os.path.join(TREE, "run.sh")
OPT = os.path.join(TREE, "opt")
CORE = os.path.normpath(os.path.join(TREE, "..", "common", "opt_core"))
PTH = "boltz2_opt_autoload.pth"


def _venv(path, with_pth):
    venv.EnvBuilder(with_pip=False, system_site_packages=False, symlinks=True).create(path)
    py = os.path.join(path, "bin", "python")
    sp = subprocess.run(
        [py, "-I", "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if with_pth:
        import opt_core

        core_parent = os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))
        with open(os.path.join(sp, PTH), "w") as fh:
            fh.write(OPT + "\n" + core_parent + "\nimport boltz2_opt._autoload\n")
    return py, sp


def _run_sh(py, args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("BOLTZ2_OPT", "PYTHONPATH")}
    env["PATH"] = os.path.dirname(py) + os.pathsep + env.get("PATH", "")
    env.update(env_extra or {})
    return subprocess.run(["bash", RUN, *args], capture_output=True, text=True, env=env, timeout=120)


PRED = ["pred", "--input", "x.yaml", "--out_dir", "o"]


def test_gate_script_is_hook_live_and_names_the_diagnostic(tmp_path):
    py_a, _ = _venv(str(tmp_path / "A"), with_pth=True)
    py_b, sp_b = _venv(str(tmp_path / "B"), with_pth=False)
    a = subprocess.run(
        [py_a, GATE], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}
    )
    assert a.returncode == 0 and a.stderr == "", a.stderr
    b = subprocess.run(
        [py_b, GATE],
        capture_output=True,
        text=True,
        env={**{k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}, "PYTHONPATH": OPT},
    )
    assert (
        b.returncode == 3
        and b.stderr.startswith(
            f"run.sh: NOT ACTIVE: the kit's startup hook boltz2_opt._autoload is not set up correctly for {py_b}"
        )
        and "run.sh install" in b.stderr
    ), b.stderr
    assert (
        f"{os.path.join(OPT, PTH)} is in a sys.path or PYTHONPATH directory" in b.stderr
        and "does not process .pth files" in b.stderr
    ), b.stderr
    pkg_copy = tmp_path / "pkgcopy"
    shutil.copytree(os.path.join(OPT, "boltz2_opt"), pkg_copy / "boltz2_opt")
    b2 = subprocess.run(
        [py_b, GATE],
        capture_output=True,
        text=True,
        env={**{k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}, "PYTHONPATH": str(pkg_copy)},
    )
    assert b2.returncode == 3 and "not found in site-packages" in b2.stderr and sp_b in b2.stderr, b2.stderr
    beside = tmp_path / "pp"
    beside.mkdir()
    shutil.copy(os.path.join(OPT, PTH), beside / PTH)
    c = subprocess.run(
        [py_b, GATE],
        capture_output=True,
        text=True,
        env={
            **{k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"},
            "PYTHONPATH": str(beside) + os.pathsep + OPT,
        },
    )
    assert (
        c.returncode == 3
        and f"{beside / PTH} is in a sys.path or PYTHONPATH directory" in c.stderr
        and "does not process .pth files" in c.stderr
    ), c.stderr


def test_run_sh_gates_the_env_route_only(tmp_path):
    py_a, _ = _venv(str(tmp_path / "A"), with_pth=True)
    py_b, _ = _venv(str(tmp_path / "B"), with_pth=False)
    r = _run_sh(py_b, PRED, {"BOLTZ2_OPT": "exact", "PYTHONPATH": OPT})
    assert (
        r.returncode == 3
        and "run.sh: NOT ACTIVE:" in r.stderr
        and "boltz is not installed at the required version" not in r.stderr
    ), r.stderr
    r = _run_sh(py_b, ["check", "--mode", "exact"], {"PYTHONPATH": OPT})
    assert (
        "is not set up correctly" not in r.stderr
        and r.returncode == 3
        and "boltz is not installed at the required version" in r.stderr
    ), r.stderr
    r = _run_sh(py_b, PRED + ["--mode", "exact"], {"BOLTZ2_OPT": "exact", "PYTHONPATH": OPT})
    assert (
        "is not set up correctly" not in r.stderr
        and r.returncode == 3
        and "boltz is not installed at the required version" in r.stderr
    ), r.stderr
    r = _run_sh(py_a, PRED, {"BOLTZ2_OPT": "exact"})
    assert (
        "is not set up correctly" not in r.stderr
        and r.returncode == 3
        and "boltz is not installed at the required version" in r.stderr
    ), r.stderr
    r = _run_sh(py_b, PRED + ["--mode", "off"], {"PYTHONPATH": OPT})
    assert (
        "is not set up correctly" not in r.stderr
        and r.returncode == 3
        and "boltz is not installed at the required version" in r.stderr
    ), r.stderr
    r = _run_sh(py_b, PRED, {"BOLTZ2_OPT": "off", "PYTHONPATH": OPT})
    assert (
        "is not set up correctly" not in r.stderr
        and r.returncode == 3
        and "boltz is not installed at the required version" in r.stderr
    ), r.stderr


def _kit_free_python_with_boltz():
    """Return a base interpreter with pinned boltz and no kit install, or None."""
    if sys.prefix == sys.base_prefix:
        return None
    py = os.path.join(sys.base_prefix, "bin", "python3")
    if not os.path.isfile(py):
        return None
    pins = subprocess.run(
        [py, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--quiet"], capture_output=True, text=True
    )
    hook = subprocess.run(
        [py, GATE], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}
    )
    return py if pins.returncode == 0 and hook.returncode == 3 else None


def test_mode_route_passes_with_no_install_and_the_env_route_refuses(tmp_path):
    import pytest

    py = _kit_free_python_with_boltz()
    if py is None:
        pytest.skip(
            "needs an interpreter with boltz at the pin and no kit install (the kit installed into a "
            "venv over the system site)"
        )
    pp = OPT + os.pathsep + CORE
    r = _run_sh(py, ["check", "--config", "h100", "--mode", "exact"], {"PYTHONPATH": pp})
    assert "is not set up correctly" not in r.stderr, r.stderr[-600:]
    if r.returncode == 0:
        assert "[boltz2-opt] DRY-RUN mode=exact route=worker" in r.stdout, r.stdout[-600:]
    else:
        assert r.returncode == 3 and "no NVIDIA GPU found by nvidia-smi" in r.stdout + r.stderr, (
            r.returncode,
            r.stdout[-400:],
            r.stderr[-400:],
        )
    r = _run_sh(py, ["check", "--config", "h100"], {"PYTHONPATH": pp, "BOLTZ2_OPT": "exact"})
    assert (
        r.returncode == 3
        and "run.sh: NOT ACTIVE:" in r.stderr
        and f"{os.path.join(OPT, PTH)} is in a sys.path or PYTHONPATH directory" in r.stderr
        and "DRY-RUN" not in r.stdout
    ), (r.stdout[-300:], r.stderr[-600:])


def test_user_site_install_is_live(tmp_path):
    import pytest

    py = os.path.join(sys.base_prefix, "bin", "python3")  # Venvs disable the user site, so use the base interpreter.
    if not os.path.isfile(py):
        pytest.skip("no base interpreter at sys.base_prefix/bin/python3")
    ubase = tmp_path / "ubase"
    env = {
        **{k: v for k, v in os.environ.items() if k not in ("BOLTZ2_OPT", "PYTHONNOUSERSITE", "PYTHONPATH")},
        "PYTHONUSERBASE": str(ubase),
    }
    usite = subprocess.run(
        [py, "-c", "import site; print(site.getusersitepackages()); print(site.ENABLE_USER_SITE)"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout.split()
    if usite[1] != "True":
        pytest.skip(f"the user site is disabled for {py}")
    sitepk = subprocess.run(
        [py, "-s", "-c", "import site; print('\\n'.join(site.getsitepackages()))"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout.split()
    if any(os.path.isfile(os.path.join(p, PTH)) for p in sitepk):
        pytest.skip(
            f"{PTH} is installed in the system site of {py}: -s cannot isolate the user-site install on this box"
        )
    os.makedirs(usite[0], exist_ok=True)
    with open(os.path.join(usite[0], PTH), "w") as fh:
        fh.write(OPT + "\nimport boltz2_opt._autoload\n")
    live = subprocess.run([py, GATE], capture_output=True, text=True, env=env)
    assert live.returncode == 0 and live.stderr == "", live.stderr
    off = subprocess.run([py, "-s", GATE], capture_output=True, text=True, env=env)
    assert (
        off.returncode == 3
        and f"{os.path.join(usite[0], PTH)} is in the user site-packages directory, but that directory is disabled"
        in off.stderr
    ), off.stderr


def test_config_probe_leaves_the_hooks_refusals_to_the_route(tmp_path):
    py_a, _ = _venv(str(tmp_path / "A"), with_pth=True)
    py_c, _ = _venv(str(tmp_path / "C"), with_pth=False)

    def source(py, extra):
        env = {
            **{
                k: v
                for k, v in os.environ.items()
                if k not in ("BOLTZ2_OPT", "PYTHONPATH") and not k.startswith("BOLTZ2_OPT_")
            },
            "PATH": os.path.dirname(py) + os.pathsep + os.environ.get("PATH", ""),
            "MODEL_OPT": TREE,
        }
        env.update(extra)
        # Source the config as run.sh does.
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f'source "{TREE}/configs/h100.env" || exit $?; echo CONFIG_OK'],
            capture_output=True,
            text=True,
            env=env,
        )

    r = source(py_a, {"BOLTZ2_OPT": "bogus"})
    assert "CONFIG_OK" in r.stdout and "NOT ACTIVE" not in r.stderr, (r.returncode, r.stderr[-400:])
    r = subprocess.run(
        [py_a, "-c", "import boltz2_opt"],
        capture_output=True,
        text=True,
        env={**{k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"}, "BOLTZ2_OPT": "bogus"},
    )
    assert r.returncode == 3 and "[boltz2-opt] NOT ACTIVE: unknown BOLTZ2_OPT='bogus'" in r.stderr, (
        r.returncode,
        r.stderr[-400:],
    )
    r = source(py_a, {"BOLTZ2_OPT_TYPO": "1"})
    assert (
        r.returncode == 0
        and "CONFIG_OK" in r.stdout
        and "[boltz2-opt] NOTE BOLTZ2_OPT_TYPO" in r.stderr
        and "is not installed" not in r.stderr
    ), (r.returncode, r.stderr[-400:])
    r = source(py_c, {})
    assert r.returncode == 2 and "[boltz2-opt] NOT ACTIVE: boltz2_opt is not installed on" in r.stderr, (
        r.returncode,
        r.stderr[-400:],
    )


def test_run_sh_reaches_the_hooks_line_for_an_unknown_or_undeclared_env_mode(tmp_path):
    import pytest

    if (
        sys.prefix == sys.base_prefix
        or subprocess.run(
            [sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--quiet"], capture_output=True
        ).returncode
        != 0
    ):
        pytest.skip("needs the kit venv over a site with boltz at the pin")
    if (
        subprocess.run(
            [sys.executable, GATE],
            capture_output=True,
            text=True,
            env={k: v for k, v in os.environ.items() if k != "BOLTZ2_OPT"},
        ).returncode
        != 0
    ):
        pytest.skip("the hook is not live in this interpreter")
    r = _run_sh(sys.executable, ["check", "--config", "h100"], {"BOLTZ2_OPT": "exact", "BOLTZ2_OPT_TYPO": "1"})
    assert (
        r.returncode == 2
        and any("[boltz2-opt] usage: " in line and "BOLTZ2_OPT_TYPO" in line for line in r.stderr.splitlines())
        and "is not installed" not in r.stderr
    ), (r.returncode, r.stderr[-500:])
    r = _run_sh(sys.executable, ["check", "--config", "h100"], {"BOLTZ2_OPT": "bogus"})
    assert (
        r.returncode == 3
        and "[boltz2-opt] NOT ACTIVE: unknown BOLTZ2_OPT='bogus'" in r.stderr
        and "is not installed" not in r.stderr
    ), (r.returncode, r.stdout[-300:], r.stderr[-300:])


def test_probes_neutralise_the_mode_and_the_hook_names_its_refusal_at_interpreter_start(tmp_path):
    """Check that Python probes unset BOLTZ2_OPT, since with it set an opt_core mismatch exits."""
    for f in [RUN] + sorted(
        os.path.join(TREE, "configs", c) for c in os.listdir(os.path.join(TREE, "configs")) if c.endswith(".env")
    ):
        code = [
            re.split(r"\s{2,}# ", l, maxsplit=1)[0]
            for l in open(f).read().splitlines()
            if not l.lstrip().startswith("#")
        ]
        probes = [c for c in code if re.search(r"\bpython3? +(-I +)?(-c +|\S*(pth_gate|check_pins)\.py)", c)]
        assert probes and all(re.search(r"env -u BOLTZ2_OPT +python", c) for c in probes), (f, probes)
    py_a, _ = _venv(str(tmp_path / "A"), with_pth=True)
    shadow = tmp_path / "shadow"
    (shadow / "opt_core").mkdir(parents=True)
    (shadow / "opt_core" / "__init__.py").write_text('__version__ = "0.2.5"\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith("BOLTZ2_OPT") and k != "PYTHONPATH"}
    r = subprocess.run(
        [py_a, "-c", "pass"],
        env={**env, "BOLTZ2_OPT": "exact", "PYTHONPATH": str(shadow)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        r.returncode == 3
        and "[boltz2-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core " in r.stderr
        and "found v0.2.5 at " in r.stderr
    ), (r.returncode, r.stderr[-600:])
    probe = "import importlib.util as u, sys; sys.exit(0 if u.find_spec('boltz2_opt') else 5)"
    assert probe in open(RUN).read()
    r = subprocess.run(
        ["env", "-u", "BOLTZ2_OPT", py_a, "-c", probe],
        env={**env, "BOLTZ2_OPT": "exact", "PYTHONPATH": str(shadow)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, (r.returncode, r.stderr[-400:])
    r = subprocess.run(
        [py_a, "-m", "boltz2_opt", "check", "--mode", "exact"],
        env={**env, "BOLTZ2_OPT": "exact", "PYTHONPATH": str(shadow)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 3 and "NOT ACTIVE: reason=core_mismatch" in r.stderr and "Traceback" not in r.stderr, (
        r.returncode,
        r.stderr[-600:],
    )
