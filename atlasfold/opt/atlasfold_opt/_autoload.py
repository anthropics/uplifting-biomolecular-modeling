"""Enable the ATLASFOLD_OPT mode when a module in `TRIGGERS` is first imported.

Loaded at interpreter start by a .pth file.
"""

import os
import sys

ENV, TAG = "ATLASFOLD_OPT", "atlasfold-opt"
TRIGGERS = (
    "atlasfold.model",
    "atlasfold.runner",
    "atlasfold.runner_multimer",
    "atlasfold.pretrained",
    "atlasfold.configs",
)
from .modes import MODE_NAMES as KNOWN

# Python before 3.11 ignores PYTHONSAFEPATH, so drop the working directory from sys.path once it is added.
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
        if os.path.isfile("atlasfold/__init__.py"):
            sys.stderr.write(
                "[atlasfold-opt] WARNING: this run uses the installed atlasfold, which may not be ./atlasfold. "
                "To use that copy, rerun with '.' in PYTHONPATH (ignored by run.sh)\n"
            )
_word = (os.environ.get(ENV) or "").strip()


def disarm() -> None:
    """Remove the import hook so that enabling a mode doesn't trigger it."""
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _Finder)]


class _Finder:
    """Import hook that enables the mode before importing a module in `TRIGGERS`.

    It loads the module itself, since the default loader would rerun it and undo the optimizations.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TRIGGERS:
            return None
        from importlib.machinery import PathFinder

        if spec := PathFinder.find_spec(fullname, path):
            spec.loader = self
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        del sys.modules[fullname := module.__name__]
        if _word not in KNOWN:
            sys.stderr.write(
                f"[{TAG}] NOT ACTIVE: reason=unknown_mode:{_word} (set by {ENV}, expected one of: {','.join(KNOWN)})\n"
            )
            sys.stderr.flush()
            raise SystemExit(3)
        from . import enable

        det = os.environ.get("AFO_DET")
        enable(_word, trigger=fullname, det=int(det) if det else None)
        __import__(fullname)


if _word and _word != "off" and not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
