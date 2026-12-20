"""Tests for run.sh's checks that the package imports and the autoload .pth hook is active.

The hook check applies only when PROTENIX_V1_OPT names a mode other than `off` and no --mode is given.
"""

import os
import shutil
import subprocess
import sys
import venv

import pytest

from protenix_v1_opt import kit as K
from protenix_v1_opt import report as R

HOOK_LINE = "NOT ACTIVE: autoload: protenix_v1_opt._autoload is not loaded when"
RUN_SH = os.path.join(K.tree_home(), "run.sh")
CORE = os.path.join(K.tree_home(), "..", "common", "opt_core")


def _venv(tmp_path, name, with_pth):
    d = tmp_path / name
    venv.EnvBuilder(with_pip=False, system_site_packages=False, symlinks=True).create(str(d))
    py = d / "bin" / "python"
    sp = subprocess.run(
        [str(py), "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (d / "site").mkdir(exist_ok=True)
    # Add the kit and opt_core to sys.path before the autoload .pth runs.
    with open(os.path.join(sp, "00_kit_paths.pth"), "w") as fh:
        fh.write(K.opt_home() + "\n" + os.path.abspath(CORE) + "\n")
    if with_pth:
        shutil.copy(K.autoload_pth_source(), sp)
    return d, sp


def _run(d, args, env_extra, cwd=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PROTENIX_V1_OPT", "PYTHONPATH", "MODEL_OPT")}
    env["PATH"] = str(d / "bin") + os.pathsep + env.get("PATH", "")
    env.update(env_extra)
    return subprocess.run(["bash", RUN_SH] + args, capture_output=True, text=True, env=env, cwd=cwd)


def _hook_lines(r):
    return [l for l in (r.stdout + r.stderr).splitlines() if HOOK_LINE in l]


def test_venv_a_env_route_passes_the_guard(tmp_path):
    d, sp = _venv(tmp_path, "A", with_pth=True)
    probe = subprocess.run(
        [str(d / "bin" / "python"), "-c", "import sys; print('protenix_v1_opt._autoload' in sys.modules)"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert probe == "True", probe
    r = _run(d, ["check"], {"PROTENIX_V1_OPT": "exact"})
    assert not _hook_lines(r), r.stderr[-800:]
    assert '"gates"' in r.stdout or R.PREFIX in r.stderr


def test_venv_b_env_route_is_refused_absent(tmp_path):
    d, sp = _venv(tmp_path, "B", with_pth=False)
    cmd = ["check"]
    r = _run(d, cmd, {"PROTENIX_V1_OPT": "exact"})
    lines = _hook_lines(r)
    assert (
        r.returncode == R.EXIT_NOT_ACTIVE == 3
        and len(lines) == 1
        and "Autoload .pth file not found in site-packages" in lines[0]
        and "run.sh install" in lines[0]
    ), (cmd, r.stderr[-600:])
    assert [l for l in r.stderr.splitlines() if l.startswith(R.PREFIX)] == lines
    assert "Traceback" not in r.stderr


def test_venv_b_pth_beside_pythonpath_is_present_but_not_processed(tmp_path):
    d, sp = _venv(tmp_path, "B2", with_pth=False)
    # site.py does not process .pth files on PYTHONPATH.
    extra = tmp_path / "extra"
    extra.mkdir()
    shutil.copy(K.autoload_pth_source(), extra)
    r = _run(d, ["check"], {"PROTENIX_V1_OPT": "exact", "PYTHONPATH": str(extra)})
    lines = _hook_lines(r)
    assert (
        r.returncode == 3
        and len(lines) == 1
        and "is not in a site-packages directory, so Python ignores it" in lines[0]
        and str(extra) in lines[0]
    ), r.stderr[-600:]


def test_venv_a_stale_copy_is_refused_by_name(tmp_path):
    d, sp = _venv(tmp_path, "A2", with_pth=True)
    stale = os.path.join(sp, os.path.basename(K.autoload_pth_source()))
    with open(stale, "w") as fh:
        fh.write("import protenix_v1_opt._autoload_retired\n")
    probe = subprocess.run(
        [str(d / "bin" / "python"), "-c", "import sys; print('protenix_v1_opt._autoload' in sys.modules)"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert probe == "False", probe
    r = _run(d, ["check"], {"PROTENIX_V1_OPT": "exact"})
    lines = _hook_lines(r)
    assert r.returncode == 3 and len(lines) == 1 and "is out of date" in lines[0] and stale in lines[0], r.stderr[-600:]


def test_venv_b_mode_route_is_not_gated_pythonpath_no_install(tmp_path):
    d = tmp_path / "C"
    venv.EnvBuilder(with_pip=False, system_site_packages=False, symlinks=True).create(str(d))
    r = _run(d, ["check", "--mode", "exact"], {"PYTHONPATH": K.opt_home() + os.pathsep + os.path.abspath(CORE)})
    assert not _hook_lines(r), r.stderr[-600:]
    assert '"gates"' in r.stdout or [l for l in r.stderr.splitlines() if l.startswith(R.PREFIX)], (
        r.stdout[-300:],
        r.stderr[-300:],
    )
    r = _run(
        d,
        ["check", "--mode", "exact"],
        {"PYTHONPATH": K.opt_home() + os.pathsep + os.path.abspath(CORE), "PROTENIX_V1_OPT": "exact"},
    )
    assert not _hook_lines(r), r.stderr[-600:]


def test_stock_route_is_exempt(tmp_path):
    d, sp = _venv(tmp_path, "B3", with_pth=False)
    r = _run(d, ["pred", "--input", "x.json", "--out_dir", str(tmp_path / "o")], {"PROTENIX_V1_OPT": "off"})
    assert not _hook_lines(r), r.stderr[-600:]
    r = _run(d, ["check", "--mode", "off"], {"PROTENIX_V1_OPT": "exact"})
    assert not _hook_lines(r), r.stderr[-600:]
    assert r.returncode == 2


def test_guard_reads_the_cli_mode_before_the_merge():
    s = open(RUN_SH).read()
    assert (
        s.index("CLIMODE=$MODE")
        < s.index("MODE=${MODE:-${PROTENIX_V1_OPT:-}}")
        < s.index('if [ -z "$CLIMODE" ] && [ -n "${PROTENIX_V1_OPT:-}" ] && [ "$PROTENIX_V1_OPT" != off ]')
    )
    assert "kit.autoload_hook_main()" in s and s.count("autoload_hook_main") == 1


def _user_site_layout(userbase):
    return subprocess.run(
        [sys.executable, "-c", "import site; print(site.getusersitepackages())"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONUSERBASE=str(userbase)),
        check=True,
    ).stdout.strip()


def test_probe_processes_the_user_site_when_enabled(tmp_path, monkeypatch):
    if sys.prefix != sys.base_prefix:
        pytest.skip("a venv interpreter: its user site is disabled by construction (site.ENABLE_USER_SITE False)")
    userbase = tmp_path / "userbase"
    usite = _user_site_layout(userbase)
    os.makedirs(usite, exist_ok=True)
    shutil.copy(K.autoload_pth_source(), usite)
    env = dict(os.environ, PYTHONUSERBASE=str(userbase))
    env.pop("PROTENIX_V1_OPT", None)
    env.pop("PYTHONNOUSERSITE", None)
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, site; print(site.ENABLE_USER_SITE, site.getusersitepackages() in sys.path, "
                "'protenix_v1_opt._autoload' in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
    ).stdout.split()
    monkeypatch.delenv("PYTHONNOUSERSITE", raising=False)
    assert probe == ["True", "True", "True"], probe
    pr = K.autoload_hook_probe()
    assert pr["user_enabled"] is True and pr["live"] is True, pr
    r = _run_sys(["check"], {"PROTENIX_V1_OPT": "exact", "PYTHONUSERBASE": str(userbase)})
    assert not _hook_lines(r), r.stderr[-600:]


def test_venv_user_site_copy_is_named_disabled(tmp_path):
    d, sp = _venv(tmp_path, "B4", with_pth=False)
    userbase = tmp_path / "ub"
    usite = subprocess.run(
        [str(d / "bin" / "python"), "-c", "import site; print(site.getusersitepackages())"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONUSERBASE=str(userbase)),
        check=True,
    ).stdout.strip()
    os.makedirs(usite, exist_ok=True)
    shutil.copy(K.autoload_pth_source(), usite)
    r = _run(d, ["check"], {"PROTENIX_V1_OPT": "exact", "PYTHONUSERBASE": str(userbase)})
    lines = _hook_lines(r)
    assert (
        r.returncode == 3
        and len(lines) == 1
        and "is in the user site directory" in lines[0]
        and "which is disabled" in lines[0]
    ), r.stderr[-600:]


def _run_sys(args, env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PROTENIX_V1_OPT", "PYTHONPATH", "MODEL_OPT")}
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    env.update(env_extra)
    return subprocess.run(["bash", RUN_SH] + args, capture_output=True, text=True, env=env)


def test_the_installed_pth_never_kills_run_shs_import_probe_silently(tmp_path):
    d, sp = _venv(tmp_path, "A3", with_pth=True)
    py = str(d / "bin" / "python")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PROTENIX_V1_OPT") and k not in ("PYTHONPATH", "MODEL_OPT")
    }
    p = subprocess.run(
        [py, "-c", "import protenix_v1_opt; print('IMPORTED')"],
        capture_output=True,
        text=True,
        env=dict(env, PROTENIX_V1_OPT="fast"),
    )
    assert p.returncode == 0 and "IMPORTED" in p.stdout, p.stderr[-400:]
    for extra in ({"PROTENIX_V1_OPT": "fsat"}, {"PROTENIX_V1_OPT": "fast", "PROTENIX_V1_OPT_MOOD": "1"}):
        r = _run(d, ["check"], extra)
        assert r.returncode == 3, (extra, r.returncode, r.stderr[-500:])
        assert "[protenix-v1-opt] NOT ACTIVE:" in r.stderr and "is not installed" not in r.stderr, (
            extra,
            r.stderr[-500:],
        )


def test_the_config_route_keeps_the_pths_refusal_by_name(tmp_path):
    d, sp = _venv(tmp_path, "P1", with_pth=True)
    for extra in ({"PROTENIX_V1_OPT": "fast", "PROTENIX_V1_OPT_MOOD": "1"}, {"PROTENIX_V1_OPT": "fsat"}):
        r = _run(d, ["--config", "h100", "check"], extra)
        assert (
            r.returncode == 3 and "[protenix-v1-opt] NOT ACTIVE:" in r.stderr and "is not installed" not in r.stderr
        ), (extra, r.returncode, r.stderr[-500:])
        env = {k: v for k, v in os.environ.items() if k not in ("PROTENIX_V1_OPT", "PYTHONPATH", "MODEL_OPT")}
        env["PATH"] = str(d / "bin") + os.pathsep + env.get("PATH", "")
        env.update(extra)
        r = subprocess.run(
            [
                "bash",
                "-c",
                (
                    f'source "{os.path.join(K.tree_home(), "configs", "h100.env")}" || exit $?; '
                    'echo SOURCED-PAST-THE-PROBE'
                ),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert (
            r.returncode == 3
            and "SOURCED-PAST-THE-PROBE" not in r.stdout
            and "[protenix-v1-opt] NOT ACTIVE:" in r.stderr
            and "is not installed" not in r.stderr
        ), (extra, r.returncode, r.stderr[-500:])


def test_an_import_time_refusal_keeps_its_own_code_and_words(tmp_path):
    d, sp = _venv(tmp_path, "P2", with_pth=False)
    fake = tmp_path / "fakepkg" / "protenix_v1_opt"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(
        "import sys\n"
        "sys.stderr.write('[protenix-v1-opt] NOT ACTIVE: a refusal raised while importing\\n')\n"
        "raise SystemExit(5)\n"
    )
    with open(os.path.join(sp, "00_kit_paths.pth"), "w") as fh:  # Use a fake package that exits on import.
        fh.write(str(tmp_path / "fakepkg") + "\n")
    r = _run(d, ["probe"], {})
    assert (
        r.returncode == 5 and "a refusal raised while importing" in r.stderr and "is not installed" not in r.stderr
    ), (r.returncode, r.stderr[-400:])


def test_an_absent_package_is_not_installed_rc_2(tmp_path):
    d = tmp_path / "P3"
    venv.EnvBuilder(with_pip=False, system_site_packages=False, symlinks=True).create(str(d))
    r = _run(d, ["probe"], {})
    assert r.returncode == 2 and "NOT ACTIVE: protenix_v1_opt is not installed" in r.stderr, (
        r.returncode,
        r.stderr[-400:],
    )
    r = _run(d, ["--config", "h100", "check", "--mode", "exact"], {})
    assert r.returncode == 2 and "NOT ACTIVE: protenix_v1_opt is not installed" in r.stderr, (
        r.returncode,
        r.stderr[-400:],
    )


def test_an_importable_package_passes_the_probe(tmp_path):
    d, sp = _venv(tmp_path, "P4", with_pth=True)
    r = _run(d, ["probe"], {"PROTENIX_V1_OPT": "fast"})
    assert r.returncode == 0 and "NOT ACTIVE" not in r.stderr, (r.returncode, r.stderr[-400:])
