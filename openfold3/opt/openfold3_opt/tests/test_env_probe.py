"""Tests for the import probe in run.sh and configs/*.env."""

import os
import re
import shutil
import subprocess
import sys
import venv

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
KIT = os.path.dirname(OPT)
PTH = os.path.join(OPT, "openfold3_opt_autoload.pth")


def _core_root():
    import opt_core

    return os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))


def _venv(tmp_path, core_root):
    vdir = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False, system_site_packages=False, symlinks=True).create(str(vdir))
    py = str(vdir / "bin" / "python")
    site = subprocess.run(
        [py, "-c", "import site, sys; print([p for p in site.getsitepackages() if p.startswith(sys.prefix)][0])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    shutil.copyfile(PTH, os.path.join(site, os.path.basename(PTH)))
    with open(os.path.join(site, "_of3_editable_paths.pth"), "w") as fh:
        fh.write(OPT + "\n" + core_root + "\n")
    return vdir, py


def _source_h100(py_dir, extra_env):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENFOLD3_OPT", "OF3", "PYTHONPATH", "MODEL_OPT"))}
    env.update(extra_env)
    env["PATH"] = str(py_dir) + os.pathsep + env.get("PATH", "")
    return subprocess.run(
        ["bash", "-c", f"source {KIT}/configs/h100.env && echo SOURCED-OK"],
        capture_output=True,
        text=True,
        env=env,
        cwd=KIT,
    )


def _mismatched_core(tmp_path):
    """Return the root of an opt_core copy whose __version__ is below openfold3's pin."""
    src_root = _core_root()
    dst_root = tmp_path / "othercore"
    shutil.copytree(
        os.path.join(src_root, "opt_core"), dst_root / "opt_core", ignore=shutil.ignore_patterns("__pycache__")
    )
    init_py = dst_root / "opt_core" / "__init__.py"
    text, n = re.subn(r'__version__\s*=\s*"[^"]*"', '__version__ = "0.2.5"', init_py.read_text(encoding="utf-8"))
    assert n == 1, "opt_core/__init__.py __version__ literal not found to substitute"
    init_py.write_text(text, encoding="utf-8")
    return str(dst_root)


def test_probe_is_quiet_under_an_exported_mode_with_the_pinned_core(tmp_path):
    vdir, py = _venv(tmp_path, _core_root())
    r = _source_h100(vdir / "bin", {"OPENFOLD3_OPT": "exact"})
    assert r.returncode == 0 and "SOURCED-OK" in r.stdout and "NOT ACTIVE" not in r.stderr, (
        r.returncode,
        r.stderr[-800:],
        r.stdout[-200:],
    )


def test_probe_forwards_the_hooks_refusal_by_name_under_an_exported_mode(tmp_path):
    vdir, py = _venv(tmp_path, _mismatched_core(tmp_path))
    r = _source_h100(vdir / "bin", {"OPENFOLD3_OPT": "exact"})
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert (
        "[openfold3-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core" in r.stderr
        and "package_missing" not in r.stderr
        and "SOURCED-OK" not in r.stdout
    ), r.stderr[-800:]
    assert r.stderr.count("NOT ACTIVE") == 1, r.stderr[-800:]


def test_probe_forwards_an_undeclared_variable_refusal(tmp_path):
    vdir, py = _venv(tmp_path, _core_root())
    r = _source_h100(vdir / "bin", {"OPENFOLD3_OPTX": "1"})  # Misspelled environment variable.
    assert (
        r.returncode == 3
        and "NOT ACTIVE: unknown variable(s) OPENFOLD3_OPTX" in r.stderr
        and "package_missing" not in r.stderr
    ), (r.returncode, r.stderr[-600:])


def test_probe_names_a_genuinely_missing_package(tmp_path):
    # Bare venv without the hook. Symlink the interpreter, as a copy would lose its shared libpython.
    vdir = tmp_path / "bare"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(str(vdir))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENFOLD3_OPT", "OF3", "PYTHONPATH", "MODEL_OPT"))}
    py = str(vdir / "bin" / "python")
    started = subprocess.run([py, "-c", "pass"], capture_output=True, text=True, env=env)
    if started.returncode != 0:
        pytest.skip(
            f"the bare venv's interpreter does not start on this machine (exit code {started.returncode}: "
            f"{started.stderr.strip()[-160:]}): package_missing cannot be tested here"
        )
    if subprocess.run([py, "-c", "import openfold3_opt"], capture_output=True, env=env).returncode == 0:
        pytest.skip(
            "the bare venv still imports openfold3_opt (the base interpreter's site-packages provides it): "
            "package_missing cannot be tested on this machine"
        )
    r = _source_h100(vdir / "bin", {"OPENFOLD3_OPT": "fast"})
    assert (
        r.returncode == 3
        and "NOT ACTIVE: reason=package_missing: openfold3_opt cannot be imported" in r.stderr
        and "ModuleNotFoundError" in r.stderr
    ), (r.returncode, r.stderr[-600:])


def test_run_sh_and_every_config_env_carry_the_same_probe():
    a = [l for l in open(os.path.join(KIT, "run.sh")).read().splitlines() if l.startswith("_of3_err=$(python -c")]
    envs = sorted(f for f in os.listdir(os.path.join(KIT, "configs")) if f.endswith(".env"))
    assert envs == ["a100.env", "b200.env", "b300.env", "h100.env", "h200.env"], envs
    body = {}
    for f in envs:
        ls = open(os.path.join(KIT, "configs", f)).read().splitlines()
        b = [l.replace("PYTHONSAFEPATH=1 ", "") for l in ls if l.startswith("_of3_err=$(PYTHONSAFEPATH=1 python -c")]
        assert len(a) == 1 and len(b) == 1 and a[0].split("||")[0] == b[0].split("||")[0], f
        body[f] = [l for l in ls if not l.startswith("#") and not l.startswith("export MODEL_OPT_TARGET_GPU=")]
        assert sum(l.startswith("export MODEL_OPT_TARGET_GPU=${MODEL_OPT_TARGET_GPU:-") for l in ls) == 1, f
    for f in envs:
        assert body[f] == body["h100.env"], f
    b = [
        l.replace("PYTHONSAFEPATH=1 ", "")
        for l in open(os.path.join(KIT, "configs", "h100.env")).read().splitlines()
        if l.startswith("_of3_err=$(PYTHONSAFEPATH=1 python -c")
    ]
    norm = (
        lambda l: l.split("   #")[0]
        .replace("$MODEL_OPT", "$HERE")
        .replace("return 3 2>/dev/null || exit 3", "exit 3")
        .replace('return "$_of3_rc" 2>/dev/null || exit "$_of3_rc"', 'exit "$_of3_rc"')
    )  # noqa: E731
    assert norm(a[0]) == norm(b[0])
    assert "ModuleNotFoundError: No module named 'openfold3_opt'" in a[0] and 'exit "$_of3_rc"' in a[0]


def _shadow_venv(tmp_path):
    shadow = tmp_path / "shadow"
    (shadow / "openfold3_opt").mkdir(parents=True)
    (shadow / "openfold3_opt" / "__init__.py").write_text('raise RuntimeError("simulated broken install")\n')
    vdir, py = _venv(tmp_path, _core_root())
    site = subprocess.run(
        [py, "-c", "import site, sys; print([p for p in site.getsitepackages() if p.startswith(sys.prefix)][0])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    with open(os.path.join(site, "_of3_editable_paths.pth"), "w") as fh:
        fh.write(str(shadow) + "\n" + _core_root() + "\n")
    return vdir


def test_probe_forwards_an_import_error_verbatim_with_its_own_rc(tmp_path):
    vdir = _shadow_venv(tmp_path)
    r = _source_h100(vdir / "bin", {})
    assert (
        r.returncode == 1
        and "RuntimeError: simulated broken install" in r.stderr
        and "package_missing" not in r.stderr
        and "SOURCED-OK" not in r.stdout
    ), (r.returncode, r.stderr[-600:])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENFOLD3_OPT", "OF3", "PYTHONPATH", "MODEL_OPT"))}
    env["PATH"] = str(vdir / "bin") + os.pathsep + env.get("PATH", "")
    r = subprocess.run(
        ["bash", os.path.join(KIT, "run.sh"), "check", "--config", "h100", "--mode", "fast"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    assert (
        r.returncode == 1
        and "RuntimeError: simulated broken install" in r.stderr
        and "package_missing" not in r.stderr
        and "not installed" not in r.stderr
    ), (r.returncode, r.stderr[-600:])
