"""Autoload hook run at interpreter start by `esmfold2_opt_autoload.pth`.

This runs in every interpreter, so it imports opt_core only if ESMFOLD2_OPT is set and not `off`.
"""

import os
import sys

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
        for _name in ("esm", "transformers"):
            if os.path.isfile(f"{_name}/__init__.py"):
                sys.stderr.write(
                    f"[esmfold2-opt] WARNING: this run uses the installed {_name}, which may not be ./{_name}. "
                    "To use that copy, rerun with '.' in PYTHONPATH\n"
                )


def _is_trusted(link) -> bool:
    own = os.path.expanduser("~/.cache/huggingface/token")
    try:
        with open(link if os.path.isfile(link) else os.devnull, "rb") as file:
            text = file.read(4096).strip()
        if text.startswith(b"hf_") and not set(text) & set(b" :=\n"):
            return True
        return not os.path.islink(own) and (os.readlink(link) == own or os.path.samefile(link, own))
    except OSError:
        return False


_TOKEN = os.path.join(os.path.expandvars(os.path.expanduser(os.environ.get("HF_HOME") or os.devnull)), "token")
if "HF_TOKEN_PATH" not in os.environ and os.path.islink(_TOKEN) and not _is_trusted(_TOKEN):
    os.environ["HF_TOKEN_PATH"] = "/proc/no-token"  # A path that can't exist.
    sys.stderr.write(f"[esmfold2-opt] NOTE ignoring {_TOKEN}. If you need a login, set HF_TOKEN\n")

ENV, ENV_VARIANT = "ESMFOLD2_OPT", "ESMFOLD2_VARIANT"
TAG = "esmfold2-opt"
TRIGGERS = ("transformers.models.esmfold2", "esm.models.esmfold2")
MODES = ("exact", "fast", "off", "big")
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE.
# List every ESMFOLD2_OPT_* variable the package reads. Setting any unlisted one makes the process exit at startup.
ENV_NAMES = (
    "ESMFOLD2_OPT", "ESMFOLD2_OPT_FORCE", "ESMFOLD2_OPT_HOME", "ESMFOLD2_OPT_KIT", "ESMFOLD2_OPT_WEIGHTS_MEMO_DIR",
    "ESMFOLD2_OPT_CACHE_SCOPE", "ESMFOLD2_OPT_REQUIRE_FAST_ENV", "ESMFOLD2_OPT_ABLATE",
)


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package=__package__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit_now",
        fold_mode=True,
    )


def disarm() -> bool:
    if FINDER is None or not FINDER.armed:
        return False
    FINDER.armed = False
    FINDER.remove()
    return True


def _refuse(reason: str) -> None:
    """Print a NOT ACTIVE message and exit immediately."""
    sys.stderr.write(f"[{TAG}] NOT ACTIVE: {reason}\n")
    sys.stderr.flush()
    os._exit(EXIT_NOT_ACTIVE)


FINDER = None
_undeclared = sorted(k for k in os.environ if k.startswith(ENV + "_") and k not in ENV_NAMES)
if _undeclared:
    _refuse(f"unknown environment variable {'/'.join(_undeclared)} (supported: {'|'.join(ENV_NAMES)})")
_sel = (os.environ.get(ENV) or "").strip().lower()
if (os.environ.get(ENV) or "").strip().lower() not in ("", "off"):
    from ._core_gate import gate as _core_gate
    from ._producers import kit_anchor as _kit_anchor, refusal as _producers_refusal

    _core_gate(_kit_anchor(__file__))  # Check that opt_core meets the kit's minimum version.
    _why = _producers_refusal()
    if _why:
        _refuse(_why)
    try:
        from opt_core.autoload import install
    except ImportError as _e:
        _refuse(f"core_missing:opt_core.autoload ({_e})")
    FINDER = install(spec())
