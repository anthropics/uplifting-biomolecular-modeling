"""Check that the kit's autoload .pth hook runs at interpreter startup.

Without the hook, upstream code runs without warning even when ESMFOLD2_OPT is set.
"""

import os
import site
import subprocess
import sys
import sysconfig

PTH_NAME = "esmfold2_opt_autoload.pth"
PTH_SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), PTH_NAME)


def pth_text() -> str:
    with open(PTH_SOURCE, encoding="utf-8") as fh:
        return fh.read().strip()


HOOK_MODULE = "esmfold2_opt._autoload"
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE.
PROBE = f"import sys; sys.exit(0 if {HOOK_MODULE!r} in sys.modules else 1)"


def site_dirs():
    out = []
    for d in list(site.getsitepackages() if hasattr(site, "getsitepackages") else []) + [
        site.getusersitepackages() if hasattr(site, "getusersitepackages") else None,
        sysconfig.get_paths().get("purelib"),
    ]:
        if d and d not in out:
            out.append(d)
    return out


def hook_live(python: str = sys.executable) -> bool:
    """Return whether a fresh interpreter has imported the autoload hook at startup.

    Don't pass -s or -I to the interpreter, since the probe should see PYTHONPATH and the user site
    as the real launch does.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("ESMFOLD2_")}
    r = subprocess.run([python, "-c", PROBE], env=env, capture_output=True, text=True)
    return r.returncode == 0


def diagnose() -> str:
    """Search for the .pth file and explain why the hook did not run."""
    sites = site_dirs()
    user_site = site.getusersitepackages() if hasattr(site, "getusersitepackages") else None
    for d in sites:
        p = os.path.join(d, PTH_NAME)
        if os.path.isfile(p):
            content = open(p, encoding="utf-8", errors="replace").read().strip()
            if content != pth_text():
                return f"{p} is out of date (starts with {content[:60]!r}, expected the contents of {PTH_SOURCE})"
            if d == user_site and not site.ENABLE_USER_SITE:
                return (
                    f"{PTH_NAME} is in the user site directory {d}, which is disabled for this interpreter (by "
                    "PYTHONNOUSERSITE, -s or a venv without system site-packages)"
                )
            return (
                f"{PTH_NAME} is in {d} but was not loaded at startup (site-packages is disabled or "
                "belongs to another interpreter)"
            )
    for d in sys.path:
        p = os.path.join(d or os.getcwd(), PTH_NAME)
        if os.path.isfile(p):
            return (
                f"{PTH_NAME} was found at {p}, but .pth files are only loaded from a site "
                "directory, not from PYTHONPATH"
            )
    return f"{PTH_NAME} not found in site directories {sites}"


def refusal_line(interpreter: str, opt_dir: str) -> str:
    return (
        f"[esmfold2-opt] NOT ACTIVE: cannot use ESMFOLD2_OPT because {interpreter} ({sys.prefix}) does not load "
        f"{HOOK_MODULE} at startup: {diagnose()}. Install the kit into this interpreter: pip install -e {opt_dir}"
    )


def main(argv=None) -> int:
    if hook_live():
        return 0
    opt_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.stderr.write(refusal_line(sys.executable, opt_dir) + "\n")
    sys.stderr.flush()
    return EXIT_NOT_ACTIVE


if __name__ == "__main__":
    raise SystemExit(main())
