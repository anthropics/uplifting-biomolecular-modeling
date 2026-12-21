"""Autoload hook run at interpreter start by `boltz2_opt_autoload.pth`.

Does not import opt_core when BOLTZ2_OPT is unset or `off`.
"""

import os
import sys

# Python before 3.11 ignores PYTHONSAFEPATH, so for `-m` and `-c` remove the working directory from
# sys.path once it is added.
if (
    sys.version_info < (3, 11)
    and os.environ.get("PYTHONSAFEPATH")
    and sys.argv[0] in ("-m", "-c")
    and not sys.flags.isolated
    and os.getcwd() not in sys.path
):
    sys.setprofile(lambda *_, added=("", os.getcwd()): sys.path[0] in added and (sys.setprofile(None), sys.path.pop(0)))

# Keep the working directory off sys.path for `python -m` of this package or its `weights` module. Python adds it
# to sys.path after this hook runs, so a one-time profile callback removes it. Other modules follow their caller.
try:
    _module = sys.argv[0] == "-m" and sys.orig_argv[-len(sys.argv)].removeprefix("-m").removesuffix(".weights")
except (AttributeError, LookupError, TypeError):  # A script changed its arguments before it loaded this hook.
    _module = False
if _module == __package__:
    os.environ["PYTHONSAFEPATH"] = "1"  # For child processes.
    if not getattr(sys.flags, "safe_path", sys.flags.isolated) and os.getcwd() not in sys.path:
        sys.setprofile(lambda *_, cwd=os.getcwd(): sys.path[0] == cwd and (sys.setprofile(None), sys.path.pop(0)))
        if os.path.isfile("boltz/__init__.py"):
            sys.stderr.write("[boltz2-opt] WARNING: this run uses the installed boltz, which may not be ./boltz\n")

ENV = "BOLTZ2_OPT"
TAG = "boltz2-opt"
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE, duplicated to avoid an import at startup.
TRIGGERS = ("boltz.model", "boltz.main")
MODES = ("exact", "fast", "big", "off")


BIG_WORD = "BOLTZ2_BIG_"


def undeclared_names(environ=None):
    """Return sorted BOLTZ2_OPT* and BOLTZ2_BIG_* variable names other than BOLTZ2_OPT."""
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if (k.startswith(ENV) and k != ENV) or k.startswith(BIG_WORD))


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package=__package__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit",
        fold_mode=True,
    )


REQUIRED_CORE_MODULES = (
    "opt_core",
    "opt_core.autoload",
    "opt_core.gates",
    "opt_core.report",
    "opt_core.stock_proof",
    "opt_core.mem.ngpu",
    "opt_core.weights_folder",
)


def require_core() -> None:
    """Exit with EXIT_NOT_ACTIVE if the installed opt_core lacks a required module."""
    import importlib

    for mod in REQUIRED_CORE_MODULES:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            missing = getattr(e, "name", None) or mod
            sys.stderr.write(
                f"[{TAG}] NOT ACTIVE: reason=core_missing:{missing} (opt_core is not found or is older than the "
                f"version required in opt/pyproject.toml, {type(e).__name__}: {e}). Install it with: pip install -e "
                "common/opt_core -e boltz2/opt\n"
            )
            raise SystemExit(EXIT_NOT_ACTIVE)


def install(environ=None):
    """Install the autoload finder if a mode other than `off` is set."""
    environ = os.environ if environ is None else environ
    sel = (environ.get(ENV) or "").strip().lower()
    stray = undeclared_names(environ)
    if stray and not sel:
        sys.stderr.write(
            f"[{TAG}] NOTE {', '.join(stray)} is not a recognized variable and {ENV} is not set, so Boltz-2 will run "
            f"without optimizations. Unset it and set the mode with {ENV} or --mode.\n"
        )
    if sel in ("", "off"):
        return None
    from ._core_gate import gate

    gate(__file__, TAG)
    try:
        from opt_core.autoload import install as core_install
    except ImportError as e:
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: reason=core_missing:{getattr(e, 'name', None) or 'opt_core'} (failed to import "
            f"opt_core: {e}). Install it with: pip install -e common/opt_core -e boltz2/opt\n"
        )
        raise SystemExit(EXIT_NOT_ACTIVE)
    return core_install(spec(), environ)


try:
    FINDER = install()
except SystemExit as e:  # site.py does not handle SystemExit cleanly, so exit directly.
    sys.stderr.flush()
    os._exit(int(e.code or EXIT_NOT_ACTIVE))
