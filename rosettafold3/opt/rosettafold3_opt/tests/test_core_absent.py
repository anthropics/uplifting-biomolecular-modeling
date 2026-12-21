"""Test that entry points exit with code 3 when opt_core is missing, too old or incomplete."""

import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from .. import _core, _core_gate, stack

LINE = "[rosettafold3-opt] NOT ACTIVE: reason="
REASON = {
    "stale": "core_mismatch: requires opt_core >= v",
    "unversioned": "core_mismatch: requires opt_core >= v",
    "absent": "core_missing:opt_core (requires opt_core >= v",
    "lying": "producer_missing:opt_core.",
}  # Version matches the pin but modules are missing.
INSTALLED = {
    "stale": "found v0.2.5 at ",
    "unversioned": "found v? at ",
    "absent": "opt_core was not found on sys.path",
    "lying": "requires opt_core >= 0.5",
}


def _shadow(tmp_path, kind):
    root = tmp_path / f"shadow_{kind}"
    root.mkdir(parents=True, exist_ok=True)
    if kind == "absent":
        return str(root)
    pkg = root / "opt_core"
    if pkg.exists():
        return str(root)
    pkg.mkdir()
    if kind == "unversioned":
        (pkg / "__init__.py").write_text("")
    elif kind == "lying":
        (pkg / "__init__.py").write_text(f'__version__ = "{_core.pin_version()}"\n')
    else:
        (pkg / "__init__.py").write_text('__version__ = "0.2.5"\n')
    for m in ("gates", "report", "home", "kernels", "process", "jit_cache", "det", "modes", "stock_proof"):
        (pkg / f"{m}.py").write_text("")
    return str(root)


def _opt_root(tmp_path, kind):
    if kind != "absent":
        return stack.opt_root()
    dst = tmp_path / "relocated_opt"
    if not dst.exists():
        shutil.copytree(
            os.path.join(stack.opt_root(), "rosettafold3_opt"),
            str(dst / "rosettafold3_opt"),
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )
        shutil.copyfile(_core.PYPROJECT, str(dst / "pyproject.toml"))
    return str(dst)


def _py(tmp_path):
    """Return a wrapper that runs Python with -S so an editable install can't supply opt_core."""
    w = tmp_path / "py_no_site"
    w.write_text(f"#!/bin/bash\nexec {sys.executable} -S \"$@\"\n")
    w.chmod(0o755)
    return str(w)


def _env(tmp_path, kind, **extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("ROSETTAFOLD3_OPT") and k not in ("PYTHONPATH", "MODEL_OPT_STACK_KEY", "TRITON_CACHE_DIR")
    }
    env.update(
        {
            "PYTHONPATH": os.pathsep.join([_shadow(tmp_path, kind), _opt_root(tmp_path, kind)]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "ROSETTAFOLD3_OPT_PYTHON": _py(tmp_path),
        }
    )
    env.update(extra)
    return env


def _one_line(r, kind):
    lines = [l for l in r.stderr.splitlines() if l.strip()]
    assert r.returncode == 3 and "Traceback" not in r.stderr, (kind, r.returncode, r.stdout[-300:], r.stderr[-600:])
    assert lines and lines[0].startswith(LINE + REASON[kind]) and INSTALLED[kind] in lines[0], (kind, lines)
    return lines


def test_the_gate_is_the_template_byte_for_byte():
    tpl = os.path.join(_core.pin_path(), "kit_template", "_core_gate.py")
    assert open(tpl, "rb").read() == open(os.path.join(os.path.dirname(_core.__file__), "_core_gate.py"), "rb").read()


def test_required_lists_every_core_module_the_package_loads():
    import glob, re

    loaded = set()
    for f in glob.glob(os.path.join(stack.opt_root(), "rosettafold3_opt", "*.py")):
        loaded |= {f"opt_core.{m}" for m in re.findall(r'_core\.load\("([a-z_.]+)"\)', open(f).read())}
    assert loaded and loaded <= set(_core.REQUIRED), sorted(loaded - set(_core.REQUIRED))
    assert _core.missing_producers() == []
    g = _core_gate.gate(_core.__file__)
    assert _core_gate.version_tuple(g["installed"]["version"]) >= _core_gate.version_tuple(g["pinned"]["version"])


@pytest.mark.parametrize("kind", ["stale", "unversioned", "absent", "lying"])
def test_python_m_refuses_by_name_before_any_command(tmp_path, kind):
    for verb in (
        ["check", "--mode", "fast"],
        ["check", "--mode", "big", "--n_gpu", "2"],
        ["pred", "--mode", "exact", "--input", "x.json", "--out_dir", str(tmp_path / "o")],
        ["install", "--help"],
    ):
        # Run from tmp_path because `-m` puts the cwd first on sys.path.
        r = subprocess.run(
            [_py(tmp_path), "-m", "rosettafold3_opt"] + verb,
            capture_output=True,
            text=True,
            env=_env(tmp_path, kind),
            cwd=str(tmp_path),
        )
        assert len(_one_line(r, kind)) == 1, (verb, r.stderr)


@pytest.mark.parametrize("kind", ["stale", "unversioned", "lying"])
def test_run_sh_refuses_by_name_before_any_command(tmp_path, kind):
    for verb in (
        ["check", "--mode", "fast"],
        ["pred", "--mode", "big", "--input", "x.json", "--out_dir", str(tmp_path / "o")],
        ["check", "--config", "h100", "--mode", "exact"],
    ):
        r = subprocess.run(
            ["bash", os.path.join(stack.tree_root(), "run.sh")] + verb,
            capture_output=True,
            text=True,
            env=_env(tmp_path, kind),
        )
        _one_line(r, kind)


@pytest.mark.parametrize("kind", ["stale", "unversioned", "absent", "lying"])
def test_the_pth_hook_refuses_by_name_at_the_upstream_import(tmp_path, kind):
    stub = tmp_path / "stub"
    (stub / "rf3").mkdir(parents=True)
    (stub / "rf3" / "__init__.py").write_text("")
    (stub / "rf3" / "graph_flags.py").write_text("RAN = True\n")
    code = textwrap.dedent("""
        import rosettafold3_opt._autoload            # what the site-processed .pth line does at interpreter start
        import rf3.graph_flags
        print("STOCK RAN")
    """)
    env = _env(tmp_path, kind, ROSETTAFOLD3_OPT="fast")
    env["PYTHONPATH"] = os.pathsep.join(
        [env["PYTHONPATH"].split(os.pathsep)[0], str(stub)] + env["PYTHONPATH"].split(os.pathsep)[1:]
    )
    # Run from tmp_path because `-c` puts the cwd first on sys.path.
    r = subprocess.run([_py(tmp_path), "-c", code], capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert "STOCK RAN" not in r.stdout
    assert len(_one_line(r, kind)) == 1, r.stderr


@pytest.mark.parametrize("kind", ["stale", "unversioned", "lying"])
def test_the_config_env_refuses_by_name_when_sourced(tmp_path, kind):
    script = (
        f"source {os.path.join(stack.tree_root(), 'configs', 'h100.env')}; rc=$?; echo rc=$rc "
        "key=${MODEL_OPT_STACK_KEY:-unset} triton=${TRITON_CACHE_DIR:-unset}; exit $rc"
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=_env(tmp_path, kind))
    lines = _one_line(r, kind)
    assert r.stdout.strip() == "rc=3 key=unset triton=unset" and "configs/h100.env" in lines[-1], (r.stdout, lines)


def test_enable_refuses_in_process_by_name(monkeypatch, capsys):
    import rosettafold3_opt

    monkeypatch.setattr(
        _core_gate, "installed_core", lambda: {"package_dir": "/x/opt_core", "root": "/x", "version": "0.2.5"}
    )
    with pytest.raises(SystemExit) as e:
        rosettafold3_opt.enable("fast")
    assert e.value.code == 3 and isinstance(e.value, _core_gate.CoreGateRefused) and e.value.reason == "core_mismatch"
    assert capsys.readouterr().err.strip().startswith(LINE + "core_mismatch: requires opt_core ")
    monkeypatch.undo()
    monkeypatch.setattr(_core, "missing_producers", lambda: ["opt_core.mem.ngpu", "opt_core.mem.rowpair"])
    with pytest.raises(SystemExit) as e:
        rosettafold3_opt.enable("fast")
    assert e.value.code == 3
    err = capsys.readouterr().err.strip()
    assert (
        err.startswith(LINE + "producer_missing:opt_core.mem.ngpu,opt_core.mem.rowpair (")
        and "requires opt_core >= 0.5" in err
        and "Traceback" not in err
    ), err
    with pytest.raises(_core.ProducersMissing, match="^producer_missing:opt_core.mem.ngpu,opt_core.mem.rowpair \\("):
        _core.require()
    assert _core.not_active_reason(_core.ProducersMissing("producer_missing:x — y")) == "reason=producer_missing:x — y"


def test_enable_under_a_lying_version_exits_by_name_in_a_subprocess(tmp_path):
    r = subprocess.run(
        [_py(tmp_path), "-c", "import rosettafold3_opt; rosettafold3_opt.enable('fast'); print('ENABLED')"],
        capture_output=True,
        text=True,
        env=_env(tmp_path, "lying"),
    )
    assert "ENABLED" not in r.stdout
    assert len(_one_line(r, "lying")) == 1, r.stderr


def test_every_entry_route_runs_the_one_producer_check():
    import inspect, rosettafold3_opt
    from .. import cli

    for src in (
        inspect.getsource(rosettafold3_opt.enable),
        open(os.path.join(os.path.dirname(_core.__file__), "__main__.py")).read(),
        open(os.path.join(os.path.dirname(_core.__file__), "_require.py")).read(),
        inspect.getsource(cli.main),
    ):
        assert "_core.require_or_exit()" in src and "_core.require()" not in src
