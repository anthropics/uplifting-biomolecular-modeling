"""Test autoload when opt_core is missing."""

import os
import subprocess
import sys

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_core_missing_is_not_active_exit_3():
    code = (
        "import sys; sys.modules['opt_core'] = None; sys.modules['opt_core.autoload'] = None; "
        "import protenix_opt._autoload"
    )
    env = dict(os.environ, PROTENIX_OPT="exact", PYTHONPATH=OPT)
    env.pop("PROTENIX_ROOT_FROZEN", None)
    # -S stops an installed .pth file from importing `_autoload` before opt_core is blocked.
    r = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 3, (r.returncode, r.stderr[-600:])
    assert "[protenix-opt] NOT ACTIVE: reason=core_missing:opt_core" in r.stderr and "Traceback" not in r.stderr, (
        r.stderr[-600:]
    )


def test_core_present_and_mode_off_installs_nothing():
    r = subprocess.run(
        [sys.executable, "-c", "import protenix_opt._autoload as a; print(a.FINDER)"],
        env=dict(os.environ, PROTENIX_OPT="off", PYTHONPATH=OPT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "None", r.stderr[-400:]
