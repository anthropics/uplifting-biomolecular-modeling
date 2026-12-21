"""Test that subprocesses read EOF instead of blocking on an open stdin pipe."""

import ast
import os
import subprocess
import sys
import time

import pytest

from opendde_opt import cli, nostdin
from opendde_opt.tests._stubs import TREE

PKG = os.path.join(TREE, "opt", "opendde_opt")
# Child script that reads stdin to EOF and prints its length.
PROBE = "import sys; d = sys.stdin.read(); print('EOF', len(d), flush=True)"
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(
        p for p in [os.path.dirname(PKG)] + os.environ.get("PYTHONPATH", "").split(os.pathsep) if p
    ),
}


def _under_open_pipe(code, timeout):
    r, w = os.pipe()
    t0 = time.time()
    try:
        p = subprocess.run(
            [sys.executable, "-c", code], stdin=r, capture_output=True, text=True, timeout=timeout, env=ENV
        )
        return p.returncode, p.stdout, time.time() - t0
    finally:
        os.close(r)
        os.close(w)


def test_the_probe_blocks_on_an_open_pipe_without_the_helper():
    """Control: the child blocks without `detach`."""
    with pytest.raises(subprocess.TimeoutExpired):
        _under_open_pipe(
            f"import subprocess, sys; subprocess.run([sys.executable, '-c', {PROBE!r}], check=True)", timeout=1.5
        )


def test_detach_takes_the_process_tree_off_an_open_pipe():
    code = (
        "from opendde_opt import nostdin; import subprocess, sys\n"
        "assert nostdin.detach() is True\n"
        "assert sys.stdin is not None and sys.stdin.read() == ''\n"
        f"subprocess.run([sys.executable, '-c', {PROBE!r}], check=True, timeout=20)\n"
    )
    rc, out, dt = _under_open_pipe(code, timeout=30)
    assert rc == 0 and "EOF 0" in out and dt < 20, (rc, out, dt)


def test_detach_leaves_a_terminal_alone(monkeypatch):
    monkeypatch.setattr(nostdin.os, "isatty", lambda fd: True)
    dup2 = []
    monkeypatch.setattr(nostdin.os, "dup2", lambda *a: dup2.append(a))
    assert nostdin.detach() is False and dup2 == []


def test_the_stock_launcher_passes_devnull():
    code = (
        "from opendde_opt import cli; import os, sys\n"
        f"rc, transcript = cli._call_relay([sys.executable, '-c', {PROBE!r}], dict(os.environ))\n"
        "assert rc == 0 and 'EOF 0' in transcript, (rc, transcript)\n"
    )
    rc, out, dt = _under_open_pipe(code, timeout=30)
    assert rc == 0 and "EOF 0" in out, (rc, out, dt)


def test_every_launch_in_the_verbs_names_its_stdin():
    for mod in ("cli.py", "warm.py"):
        tree = ast.parse(open(os.path.join(PKG, mod)).read())
        launches = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "subprocess"
            and n.func.attr in ("Popen", "call")
        ]
        assert launches, mod
        for c in launches:
            kw = {k.arg: k.value for k in c.keywords}
            assert "stdin" in kw and isinstance(kw["stdin"], ast.Attribute) and kw["stdin"].attr == "CHILD_STDIN", (
                mod,
                c.lineno,
            )
    main_src = ast.get_source_segment(
        open(os.path.join(PKG, "cli.py")).read(),
        next(
            n
            for n in ast.parse(open(os.path.join(PKG, "cli.py")).read()).body
            if isinstance(n, ast.FunctionDef) and n.name == "main"
        ),
    )
    assert main_src.index("_nostdin.detach()") < main_src.index("COMMANDS.get(cmd)")
    assert nostdin.CHILD_STDIN is subprocess.DEVNULL


def test_the_autoload_activation_detaches():
    code = (
        "import os, stat, subprocess, sys, types\n"
        "import opendde_opt\n"
        "from opendde_opt import stack\n"
        "stack.activate = lambda mode, **kw: {'active': True, 'mode': mode}\n"
        "kalign = sys.modules['opendde.data.tools.kalign'] = types.ModuleType('kalign'); kalign.subprocess = "
        "subprocess\n"
        "opendde_opt.enable('exact', trigger='runner')\n"
        "assert stat.S_ISFIFO(os.fstat(0).st_mode)\n"
        f"kalign.subprocess.run([sys.executable, '-c', {PROBE!r}], check=True, timeout=20)\n"
    )
    rc, out, dt = _under_open_pipe(code, timeout=30)
    assert rc == 0 and "EOF 0" in out, (rc, out, dt)
    src = open(os.path.join(PKG, "__init__.py")).read()
    enable_src = ast.get_source_segment(
        src, next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "enable")
    )
    assert enable_src.index("nostdin.detach_kalign()") < enable_src.index("stack.activate(")
    from opendde_opt import _autoload

    assert _autoload.spec().package == "opendde_opt"
