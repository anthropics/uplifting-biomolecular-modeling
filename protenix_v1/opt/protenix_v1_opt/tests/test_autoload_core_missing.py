"""Check that the kit exits with an error when opt_core is missing."""

import os
import subprocess
import sys
import textwrap

from protenix_v1_opt import _autoload as A, kit as K, stack

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_core_missing_is_exit_3_with_the_line(tmp_path):
    fake = tmp_path / "site"
    (fake / "protenix").mkdir(parents=True)
    (fake / "runner").mkdir()
    (fake / "protenix" / "__init__.py").write_text("")
    (fake / "runner" / "__init__.py").write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROTENIX_V1_OPT") and k != "PYTHONPATH"}
    # No opt_core on PYTHONPATH.
    env.update(PYTHONPATH=os.pathsep.join([OPT, str(fake)]), PROTENIX_V1_OPT="fast", PYTHONDONTWRITEBYTECODE="1")
    code = textwrap.dedent("""
        import protenix_v1_opt._autoload      # what the .pth line does at interpreter start
        import runner
        print("STOCK RAN")                    # must never print
    """)
    p = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == A.EXIT_NOT_ACTIVE, (p.returncode, p.stderr[-600:])
    assert "STOCK RAN" not in p.stdout
    lines = [
        l for l in p.stderr.splitlines() if l.startswith("[protenix-v1-opt] NOT ACTIVE: reason=core_missing:opt_core")
    ]
    assert len(lines) == 1 and "opt_core was not found on sys.path" in lines[0], p.stderr[-600:]
    assert "Traceback" not in p.stderr


def test_the_declared_names_are_the_package_env():
    assert tuple(A.DECLARED) == tuple(stack.PACKAGE_ENV)
