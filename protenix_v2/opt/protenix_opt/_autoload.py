"""Autoload hook run at interpreter start by `protenix_opt_autoload.pth`."""

import os
import sys

# Keep the working directory off sys.path for `python -m` of this package or its `weights` module. Python adds it
# to sys.path after this hook runs, so a one-time profile callback removes it. Other modules follow their caller.
try:
    _module = sys.orig_argv[-len(sys.argv)].removeprefix("-m").removesuffix(".weights")
    if sys.argv[:1] == ["-m"] and _module == __package__:
        os.environ["PYTHONSAFEPATH"] = "1"  # For child processes.
        if not getattr(sys.flags, "safe_path", sys.flags.isolated) and os.getcwd() not in sys.path:
            sys.setprofile(lambda *_, cwd=os.getcwd(): sys.path[0] == cwd and (sys.setprofile(None), sys.path.pop(0)))
            if os.path.isfile("protenix/__init__.py"):
                sys.stderr.write(
                    "[protenix-opt] WARNING: this run uses the installed protenix, which may not be ./protenix. "
                    "To use that copy, rerun with '.' in PYTHONPATH\n"
                )
except Exception:  # A script may have changed its arguments, and `server_gate` must still load.
    pass

ENV = "PROTENIX_OPT"
TAG = "protenix-opt"
TRIGGERS = ("runner", "protenix.model")
MODES = ("exact", "fast", "big", "off")
ENV_NGPU = ENV + "_N_GPU"
EXIT_NOT_ACTIVE = 3
# PROTENIX_OPT* variables not in DECLARED are rejected as typos.
ENV_TP_ROUTE = ENV + "_TP_ROUTE"
ENV_CACHE_DIR = ENV + "_CACHE_DIR"
DECLARED = (
    ENV, ENV + "_FORCE", ENV + "_HOME", ENV + "_OUTB", ENV + "_OUTA", ENV + "_ARM", ENV + "_ENVSH", ENV + "_KITSPEC",
    ENV_NGPU, ENV_TP_ROUTE, ENV_CACHE_DIR,
)
from ._frozen import SWITCH as ENV_FROZEN, check as _frozen_check


# Variables with this prefix are rejected because `big` mode's memory settings are fixed.
NO_SWITCH_PREFIXES = ("PROTENIX_V2_BIG_",)


def undeclared(environ) -> list:
    return sorted(k for k in environ if (k.startswith(ENV) and k not in DECLARED) or k.startswith(NO_SWITCH_PREFIXES))


def _at_interpreter_start() -> bool:
    f = sys._getframe()
    while f is not None:
        if f.f_code.co_name == "addpackage" and f.f_globals.get("__name__") == "site":
            return True
        f = f.f_back
    return False


def exit_not_active(code: int = EXIT_NOT_ACTIVE) -> None:
    """Exit with the NOT ACTIVE code.

    At interpreter start SystemExit becomes a startup error, so use os._exit.
    """
    sys.stderr.flush()
    sys.stdout.flush()
    if _at_interpreter_start():
        os._exit(code)
    sys.exit(code)


def refuse_undeclared(environ) -> None:
    bad = undeclared(environ)
    if bad:
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: unknown environment variables: {', '.join(bad)}. Supported: {', '.join(DECLARED)}\n"
        )
        exit_not_active()


def refuse_frozen_root_incomplete(environ, argv=None) -> None:
    """Exit if PROTENIX_ROOT_FROZEN=1 and a needed checkpoint or cache is missing from PROTENIX_ROOT_DIR.

    This keeps upstream from downloading it silently.
    """
    why = _frozen_check(environ, sys.argv[1:] if argv is None else argv)
    if why:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {why}\n")
        exit_not_active()


REQUIRED_CORE = "0.4.0"
REQUIRED_PRODUCERS = (
    "opt_core.mem.ngpu",
    "opt_core.mem.rowpair",
    "opt_core.mem.registry",
    "opt_core.mem.allocator",
    "opt_core.mem.chunk",
)


def missing_producers(core_root):
    out = []
    for name in REQUIRED_PRODUCERS:
        rel = os.path.join(core_root, *name.split(".")[1:])
        if not (os.path.isfile(rel + ".py") or os.path.isfile(os.path.join(rel, "__init__.py"))):
            out.append(name)
    return out


def producer_refusal(core_root, version="?"):
    missing = missing_producers(core_root)
    if not missing:
        return None
    return (
        f"reason=producer_missing:{','.join(missing)} (this package requires opt_core >= {REQUIRED_CORE}, found "
        f"version {version} at {core_root})"
    )


def _core_version(core_root):
    try:
        with open(os.path.join(core_root, "__init__.py"), encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("__version__"):
                    return line.split("=", 1)[1].strip().strip("'\"")
    except OSError:
        pass
    return "?"


def _find_top_level(name):
    for finder in sys.meta_path:
        find_spec = getattr(finder, "find_spec", None)
        if find_spec is None:
            continue
        try:
            found = find_spec(name, None, None)
        except Exception:  # noqa: BLE001
            continue
        if found is not None:
            return found
    return None


def selects(environ) -> bool:
    return bool(
        (environ.get(ENV) or "").strip().lower() not in ("", "off")
        or (environ.get(ENV_NGPU) or "").strip()
        or (environ.get(ENV_TP_ROUTE) or "").strip()
    )


def refuse_wrong_core(environ) -> None:
    if not selects(environ):
        return
    try:
        from . import _core

        _core.gate()
    except SystemExit:
        exit_not_active()


def refuse_missing_producers(environ) -> None:
    if not selects(environ):
        return
    found = _find_top_level("opt_core")
    if found is None or not found.submodule_search_locations:
        return
    root = list(found.submodule_search_locations)[0]
    why = producer_refusal(root, _core_version(root))
    if why:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {why}\n")
        exit_not_active()


def refuse_n_gpu_without_line(environ) -> None:
    raw = environ.get(ENV_NGPU)
    mode = (environ.get(ENV) or "").strip().lower()
    if raw in (None, "") or mode == "big":
        return
    from . import _core  # noqa: F401
    from opt_core.mem import ngpu

    try:
        ngpu.refuse_unless_big(ngpu.check_n_gpu(raw), mode)
    except ValueError as e:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {ENV_NGPU}={raw}: {e}\n")
        exit_not_active()
    except ngpu.NGpuRefused as e:
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: {ENV_NGPU}={raw} set with {ENV}={environ.get(ENV) or '<unset>'}: {e.reason} "
            "(for multiple GPUs, use `run.sh pred --mode big --n_gpu P`)\n"
        )
        exit_not_active()


def accept(fullname, spec) -> bool:
    """Accept `runner` only when a `protenix` package is next to it."""
    if fullname != "runner":
        return True
    origin = getattr(spec, "origin", None) or ""
    return os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(origin)), "protenix", "__init__.py"))


def _core_autoload():
    # Imported for its side effect of putting the pinned opt_core on sys.path when none is installed.
    from . import _core  # noqa: F401
    from opt_core import autoload

    return autoload


def spec():
    return _core_autoload().AutoloadSpec(
        env=ENV,
        package=__package__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        accept=accept,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit_now",
        fold_mode=True,
    )


def route_tp_unit(environ) -> None:
    raw = (environ.get(ENV_TP_ROUTE) or "").strip()
    if not raw:
        return
    from . import tp_route

    if raw != tp_route.WORD:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {ENV_TP_ROUTE}={raw!r} is invalid, expected {tp_route.WORD!r}\n")
        exit_not_active()
    try:
        tp_route.install(environ)
    except ImportError as e:
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: core_missing:{getattr(e, 'name', None) or 'opt_core'} ({ENV_TP_ROUTE} requires "
            f"opt_core.mem.rowpair: {e})\n"
        )
        exit_not_active()


def install(environ=None):
    """Validate the environment, then install the import hook unless the mode is unset or `off`."""
    environ = os.environ if environ is None else environ
    refuse_undeclared(environ)
    refuse_wrong_core(environ)
    refuse_missing_producers(environ)
    refuse_n_gpu_without_line(environ)
    refuse_frozen_root_incomplete(environ)  # This check applies even when the mode is unset or `off`.
    route_tp_unit(environ)
    if (environ.get(ENV) or "").strip().lower() in ("", "off"):
        return None
    return _core_autoload().install(spec(), environ)


def disarm() -> bool:
    core = sys.modules.get("opt_core.autoload")
    return core is not None and core.disarm(spec())


try:
    # Block public MSA servers by default, in every mode.
    from . import server_gate  # noqa: F401
except ImportError:  # opt_core is missing or too old.
    pass
else:
    # PROTENIX_REMOTE_MSA=1 allows the MSA server even with no mode set, so check MSA inputs here too.
    if (
        sys.argv
        and os.path.basename(sys.argv[0]) == "protenix"
        and os.environ.get("PROTENIX_REMOTE_MSA", "").strip() == "1"
    ):
        from . import remote_msa

        if _why := remote_msa.check(os.environ, sys.argv[1:]):
            sys.stderr.write(f"[{TAG}] NOT ACTIVE: {_why}\n")
            exit_not_active()
FINDER = install()
