"""Tests for the startup hook that activates a mode on `import openfold3`."""

import os
import subprocess

import pytest
import sys

from openfold3_ob0_opt import modes, _autoload
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()


def test_import_is_light():
    code = (
        "import sys; import openfold3_ob0_opt; print(sorted(m for m in sys.modules if "
        "m.startswith('openfold3_ob0_opt') or m in ('torch','openfold3')))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": _stubs.subprocess_pythonpath(HOME)},
    )
    assert r.returncode == 0, r.stderr
    loaded = eval(r.stdout.strip())
    assert set(loaded) <= {"openfold3_ob0_opt", "openfold3_ob0_opt._autoload"}, r.stdout


def test_install_only_for_a_mode():
    from opt_core.autoload import Finder

    for f in list(sys.meta_path):
        if isinstance(f, Finder):
            sys.meta_path.remove(f)
    assert _autoload.install({}) is None and _autoload.install({"OPENFOLD3_OB0_OPT": "off"}) is None
    with pytest.raises(SystemExit) as e:
        _autoload.install({"OPENFOLD3_OB0_OPT": "nope"})
    assert e.value.code == 3
    with pytest.raises(SystemExit) as e:
        _autoload.install({"OPENFOLD3_OB0_OPT": "fast", "OPENFOLD3_OB0_OPT_LINE": "cueq"})
    assert e.value.code == 3
    f = _autoload.install({"OPENFOLD3_OB0_OPT": "fast"})
    try:
        assert isinstance(f, Finder) and f.mode == "fast" and f.armed and sys.meta_path[0] is f
        assert _autoload.install({"OPENFOLD3_OB0_OPT": "fast"}) is f
        assert _autoload.install({"OPENFOLD3_OB0_OPT": " Fast "}) is f
    finally:
        sys.meta_path.remove(f)


def test_nothing_of_the_core_but_the_servers_gate_unless_a_mode_is_named():
    # Process the .pth files in `opt` as an installed environment would.
    code = (
        "import site; site.addsitedir(%r)\n"
        "import sys; print(sorted(m for m in sys.modules if m == 'opt_core' or m.startswith('opt_core.')))"
    ) % os.path.join(HOME, "opt")
    base = {k: v for k, v in os.environ.items() if not k.startswith("OPENFOLD3_OB0_OPT")}
    for env in ({}, {"OPENFOLD3_OB0_OPT": "off"}, {"OPENFOLD3_OB0_OPT": " OFF "}):
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**base, **env, "PYTHONPATH": _stubs.core_dir()},
        )
        assert r.returncode == 0 and r.stdout.strip() == "['opt_core', 'opt_core.of3_servers', 'opt_core.servers']", (
            env,
            r,
        )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**base, "OPENFOLD3_OB0_OPT": "fast", "PYTHONPATH": _stubs.core_dir()},
    )
    assert (
        r.returncode == 0
        and r.stdout.strip() == "['opt_core', 'opt_core.autoload', 'opt_core.of3_servers', 'opt_core.servers']"
    ), r
    r = subprocess.run(
        [sys.executable, "-S", "-c", "import sys; print('reached', 'openfold3_ob0_opt' in sys.modules)"],
        capture_output=True,
        text=True,
        env={**base, "OPENFOLD3_OB0_OPT": "bogus"},
    )
    assert r.returncode == 0 and "reached False" in r.stdout and "NOT ACTIVE" not in r.stderr, r


def test_finder_fires_after_the_trigger_and_exits_3_when_refused(tmp_path):
    site = tmp_path / "site"
    (site / "openfold3").mkdir(parents=True)
    (site / "openfold3" / "__init__.py").write_text("BODY_RAN = True\n")
    other = "0.3.0"
    assert other != _stubs.PIN
    di = site / f"openfold3-{other}.dist-info"
    di.mkdir()
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: openfold3\nVersion: {other}\n")
    code = (
        "import sys, openfold3_ob0_opt._autoload as a; assert a.FINDER is not None and a.FINDER.armed\n"
        "import openfold3\nprint('UNREACHABLE')\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": _stubs.subprocess_pythonpath(HOME, str(site)), "OPENFOLD3_OB0_OPT": "fast"},
    )
    assert r.returncode == 3, (r.returncode, r.stderr)
    assert (
        "[openfold3_ob0-opt] NOT ACTIVE:" in r.stderr
        and f"openfold3 {other} is installed, but version {_stubs.PIN} is required" in r.stderr
        and "UNREACHABLE" not in r.stdout
    )


def test_finder_fires_and_activates_with_the_pinned_stub(tmp_path):
    site = tmp_path / "site"
    (site / "openfold3").mkdir(parents=True)
    (site / "openfold3" / "__init__.py").write_text("BODY_RAN = True\n")
    di = site / f"openfold3-{_stubs.PIN}.dist-info"
    di.mkdir()
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: openfold3\nVersion: {_stubs.PIN}\n")
    code = (
        "import openfold3_ob0_opt._autoload\n"
        "import openfold3\n"
        "import openfold3_ob0_opt, os\n"
        "rep = openfold3_ob0_opt.status()\n"
        "print(rep['active'], rep['mode'], rep['trigger'], openfold3.BODY_RAN)\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": _stubs.subprocess_pythonpath(HOME, str(site)), "OPENFOLD3_OB0_OPT": "exact"},
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "True exact openfold3 True", r.stdout
    assert "[openfold3_ob0-opt] ACTIVE mode=exact" in r.stderr
    assert "[openfold3_ob0-opt] exit mode=exact" in r.stderr


def _stub_site(tmp_path, version=_stubs.PIN):
    site = tmp_path / "site"
    (site / "openfold3").mkdir(parents=True)
    (site / "openfold3" / "__init__.py").write_text("BODY_RAN = True\n")
    di = site / f"openfold3-{version}.dist-info"
    di.mkdir()
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: openfold3\nVersion: {version}\n")
    return site


def test_finder_survives_a_find_spec_probe(tmp_path):
    site = _stub_site(tmp_path, version="0.3.0")
    code = (
        "import sys, importlib.util, openfold3_ob0_opt._autoload as a; "
        "assert a.FINDER is not None and a.FINDER.armed\n"
        "s = importlib.util.find_spec('openfold3'); assert s is not None and "
        "a.FINDER.armed, 'a probe disarmed the hook'\n"
        "import openfold3\n"
        "print('UNREACHABLE')\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": _stubs.subprocess_pythonpath(HOME, str(site)), "OPENFOLD3_OB0_OPT": "fast"},
    )
    assert r.returncode == 3, (r.returncode, r.stderr)
    assert "[openfold3_ob0-opt] NOT ACTIVE:" in r.stderr and "UNREACHABLE" not in r.stdout


def test_unknown_selection_exits_3_at_interpreter_start(tmp_path):
    site = _stub_site(tmp_path)
    for env_extra in ({"OPENFOLD3_OB0_OPT": "bogus"}, {"OPENFOLD3_OB0_OPT": "fast", "OPENFOLD3_OB0_OPT_MODE": "exact"}):
        r = subprocess.run(
            [sys.executable, "-c", "import openfold3_ob0_opt._autoload\nimport openfold3\nprint('UNREACHABLE')\n"],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": _stubs.subprocess_pythonpath(HOME, str(site)), **env_extra},
        )
        assert r.returncode == 3, (env_extra, r.returncode, r.stderr)
        assert "[openfold3_ob0-opt] NOT ACTIVE:" in r.stderr and "UNREACHABLE" not in r.stdout


def test_every_prefixed_name_the_package_spells_is_declared_to_the_gate():
    import re

    pkg = os.path.dirname(os.path.abspath(_autoload.__file__))
    spelled = {}
    for root, dirs, files in os.walk(pkg):
        dirs[:] = [d for d in dirs if d not in ("tests", "__pycache__")]
        for f in sorted(files):
            if f.endswith((".py", ".sh")) and f != "_autoload.py":
                with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                    for m in re.finditer(_autoload.ENV + r"_[A-Z0-9_]+", fh.read()):
                        spelled.setdefault(m.group(0), os.path.relpath(os.path.join(root, f), pkg))
    assert "OPENFOLD3_OB0_OPT_N_GPU" in spelled and "OPENFOLD3_OB0_OPT_RECORDS" in spelled
    undeclared = {k: v for k, v in spelled.items() if k not in _autoload.DECLARED}
    assert not undeclared, (
        "OPENFOLD3_OB0_OPT_* names the package spells but _autoload.DECLARED lacks (the .pth gate exits 3 on them in "
        f"any child that inherits one): {undeclared}"
    )


def test_autoload_mode_names_are_the_mode_table():
    from openfold3_ob0_opt import report

    assert set(_autoload.MODES) == set(modes.MODES) and len(_autoload.MODES) == len(modes.MODES)
    assert _autoload.ENV == "OPENFOLD3_OB0_OPT" and _autoload.EXIT_NOT_ACTIVE == 3 and _autoload.TAG == report.TAG


def test_workers_inherit_silently(tmp_path):
    """Check that worker processes omit the ACTIVE line but still log NOT ACTIVE."""
    from openfold3_ob0_opt import report

    assert report.process_role() == "main"
    code = (
        "import multiprocessing as mp, sys\n"
        "def child(q):\n"
        "    from openfold3_ob0_opt import report\n"
        "    q.put(report.process_role())\n"
        "    report.log_activation({'active': True, 'mode': 'exact', 'line': 'cueq', 'levers_requested': [], "
        "'levers_applied': []})\n"
        "    report.log_activation({'active': False, 'mode': 'exact', 'reason': 'x'})\n"
        "if __name__ == '__main__':\n"
        "    ctx = mp.get_context('spawn'); q = ctx.SimpleQueue(); p = ctx.Process(target=child, args=(q,)); "
        "p.start(); p.join(); print(q.get())\n"
    )
    f = tmp_path / "w.py"
    f.write_text(code)
    r = subprocess.run(
        [sys.executable, str(f)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": _stubs.subprocess_pythonpath(HOME)},
    )
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.strip() == "worker", r.stdout
    assert "] ACTIVE" not in r.stderr and "WORKER NOT ACTIVE" in r.stderr, r.stderr[-600:]
