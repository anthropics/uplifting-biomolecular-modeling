"""Exit with status 3 unless this kit's autoload hook is loaded in this interpreter.

The hook makes boltz exit instead of running unoptimized when BOLTZ2_OPT requests optimizations.

This script must not import boltz2_opt, so run it by path rather than with -m. Omit -I so the user
site and PYTHONPATH apply as they do for boltz.
"""

import hashlib
import os
import site
import sys

PTH = "boltz2_opt_autoload.pth"
HOOK = "boltz2_opt._autoload"
EXIT_NOT_ACTIVE = 3
TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def site_dirs():
    dirs = list(site.getsitepackages()) if hasattr(site, "getsitepackages") else []
    user = site.getusersitepackages() if hasattr(site, "getusersitepackages") else None
    return [d for d in dirs if os.path.isdir(d)], (user if user and os.path.isdir(user) else None)


def diagnostic():
    """Return where the .pth file is, if anywhere, and why it was not processed."""
    dirs, user = site_dirs()
    for d in dirs:
        if os.path.isfile(os.path.join(d, PTH)):
            return (
                f"{os.path.join(d, PTH)} exists but did not load the hook (the file has an invalid line, or Python's "
                "site module is disabled)"
            )
    if user and os.path.isfile(os.path.join(user, PTH)):
        return f"{os.path.join(user, PTH)} is in the user site-packages directory, but " + (
            "it did not load the hook (the file has an invalid line)"
            if site.ENABLE_USER_SITE
            else "that directory is disabled in this interpreter (PYTHONNOUSERSITE, -s, or a venv)"
        )
    for p in [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x] + [x for x in sys.path if x]:
        if os.path.isfile(os.path.join(p, PTH)):
            return (
                f"{os.path.join(p, PTH)} is in a sys.path or PYTHONPATH directory, where Python "
                "does not process .pth files"
            )
    return (
        "boltz2_opt_autoload.pth not found in site-packages "
        f"({os.pathsep.join(dirs + ([user] if user else [])) or 'no site directory'})"
    )


def main() -> int:
    mod = sys.modules.get(HOOK)
    if mod is not None:
        ours = os.path.join(TREE, "opt", "boltz2_opt", "_autoload.py")
        theirs = getattr(mod, "__file__", None)
        if theirs and os.path.isfile(theirs) and _sha(theirs) == _sha(ours):
            return 0
        why = (
            f"a different copy was loaded from {theirs} (sha256 "
            f"{_sha(theirs)[:12] if theirs and os.path.isfile(theirs) else '?'}), expected {ours} "
            f"(sha256 {_sha(ours)[:12]})"
        )
    else:
        why = diagnostic()
    sys.stderr.write(
        f"run.sh: NOT ACTIVE: the kit's startup hook {HOOK} is not set up correctly for {sys.executable}: {why}. "
        "Without the hook, boltz ignores BOLTZ2_OPT and runs the original code. Install the kit for that interpreter "
        f"with: {TREE}/run.sh install\n"
    )
    return EXIT_NOT_ACTIVE


if __name__ == "__main__":
    sys.exit(main())
