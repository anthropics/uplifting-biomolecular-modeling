"""Check `_autoload` declares all prefixed environment variables the package or configs use."""

import os
import re
import shutil
import subprocess
import sys

import pytest

from protenix_v1_opt import _autoload as A
from protenix_v1_opt import big, kit as K, stack

PKG = os.path.dirname(os.path.abspath(A.__file__))
TREE = os.path.dirname(os.path.dirname(PKG))  # .../protenix_v1
CONFIGS = sorted(
    os.path.join(TREE, "configs", f) for f in os.listdir(os.path.join(TREE, "configs")) if f.endswith(".env")
)


def _package_sources():
    return {f: open(os.path.join(PKG, f), encoding="utf-8").read() for f in os.listdir(PKG) if f.endswith(".py")}


def _exports(path):
    with open(path, encoding="utf-8") as fh:
        return re.findall(r"^export ([A-Z0-9_]+)=", fh.read(), re.M)


def _install(env):
    refused = []
    f = A.install(dict(env), exit=refused.append)
    if f is not None and f in sys.meta_path:
        sys.meta_path.remove(f)
    return refused, f


def test_every_prefixed_name_the_package_reads_is_declared():
    read = sorted(
        {m for src in _package_sources().values() for m in re.findall(r"[\"\'](%s[A-Z_]*)[\"\']" % A.ENV, src)}
    )
    assert read == sorted(A.DECLARED) == sorted(stack.PACKAGE_ENV), (read, A.DECLARED)
    assert K.WEIGHTS_MEMO_ENV in A.DECLARED


def test_configs_exist_and_export_nothing_undeclared_under_the_prefix():
    assert CONFIGS and all(_exports(c) for c in CONFIGS), CONFIGS
    for cfg in CONFIGS:
        names = _exports(cfg)
        assert [n for n in names if n.startswith(A.ENV) and n not in A.DECLARED] == [], (cfg, names)
        refused, f = _install({n: "x" for n in names})
        assert refused == [] and f is None, (cfg, refused)
        refused, f = _install({**{n: "x" for n in names}, A.ENV: "fast"})
        assert refused == [] and f is not None, (cfg, refused)


def test_the_weights_memo_dir_is_a_declared_name():
    refused, f = _install({A.ENV: "big", K.WEIGHTS_MEMO_ENV: "/tmp/x"})
    assert refused == [] and f is not None


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash sources the configuration")
def test_a_clean_shell_that_sources_the_configs_exports_imports_the_autoload():
    for cfg in CONFIGS:
        for mode in ("", "fast"):
            script = (
                f'set -a; eval "$(grep -E "^export " {cfg})"; '
                + (f"export {A.ENV}={mode}; " if mode else "")
                + f"exec {sys.executable} -c 'import protenix_v1_opt._autoload; print(12345)'"
            )
            r = subprocess.run(
                ["bash", "-c", script],
                capture_output=True,
                text=True,
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "HOME": os.environ.get("HOME", "/tmp"),
                    "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
                },
            )
            assert r.returncode == 0 and "12345" in r.stdout and "NOT ACTIVE" not in r.stderr, (
                cfg,
                mode,
                r.returncode,
                r.stderr[-600:],
            )
