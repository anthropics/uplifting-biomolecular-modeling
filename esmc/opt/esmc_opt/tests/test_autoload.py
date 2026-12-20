"""Tests for the `esm` import hook that the ESMC_OPT variable enables."""

import os
import subprocess
import sys
import textwrap

from esmc_opt import _autoload

from ._paths import OPT


def test_no_finder_without_env():
    assert _autoload.install({}) is None
    assert _autoload.install({"ESMC_OPT": "off"}) is None


def test_unknown_mode_named(capsys):
    assert _autoload.install({"ESMC_OPT": "turbo"}) is None
    assert "NOT ACTIVE: unknown ESMC_OPT" in capsys.readouterr().err


def test_finder_fires_and_warns(tmp_path):
    fake = tmp_path / "esm"
    fake.mkdir()
    (fake / "__init__.py").write_text("LOADED = True\n")
    code = textwrap.dedent("""
        import sys
        import esmc_opt._autoload as a
        f = a.install()
        assert f is not None and f in sys.meta_path
        import esm
        print("reached", esm.LOADED)
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ESMC_")}
    env.update({"PYTHONPATH": f"{OPT}{os.pathsep}{tmp_path}", "ESMC_OPT": "exact", "PYTHONDONTWRITEBYTECODE": "1"})
    # -S skips site-packages.
    out = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, (out.stdout, out.stderr[-500:])
    assert "[esmc-opt] NOT ACTIVE" in out.stdout
    assert "reached" in out.stdout and "WARNING: running the original" in out.stderr


def test_pth_path_warns_and_goes_on(tmp_path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "esmc_opt.pth").write_text(f"{OPT}\n")
    (site_dir / "esmc_opt_autoload.pth").write_text(open(os.path.join(OPT, "esmc_opt_autoload.pth")).read())
    fake = tmp_path / "fake"
    (fake / "esm").mkdir(parents=True)
    (fake / "esm" / "__init__.py").write_text("LOADED = True\n")
    code = textwrap.dedent(f"""
        import site, sys
        site.addsitedir({str(site_dir)!r})
        import esmc_opt._autoload as a
        assert a.FINDER is not None and a.FINDER in sys.meta_path, "the .pth did not arm the finder"
        import esm
        print("reached", esm.LOADED)
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ESMC_")}
    env.update({"PYTHONPATH": str(fake), "ESMC_OPT": "exact", "PYTHONDONTWRITEBYTECODE": "1"})
    # -S skips site-packages.
    out = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, (out.returncode, out.stdout[-400:], out.stderr[-600:])
    assert (
        "[esmc-opt] NOT ACTIVE" in out.stdout
        and "Fatal Python error" not in out.stderr
        and "reached" in out.stdout
        and "WARNING: running the original" in out.stderr
    )
