"""With ENFORMER_OPT=exact, enable the kit at the first eval-mode forward on a GPU."""

from __future__ import annotations

import os
import sys

from . import _runtime

ENV = "ENFORMER_OPT"
TRIGGER = "enformer_pytorch"
VALUES = ("exact", "off")


def _exit3():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(3)  # An uncaught SystemExit at interpreter startup would exit with code 1.


def _activate():
    try:
        _runtime.enable(strict=True, trigger="ENFORMER_OPT")
    except _runtime.ActivationError:
        if _runtime.carry_on():
            return
        import multiprocessing

        if multiprocessing.parent_process():
            raise  # Raise instead of exiting, since a pool hangs when a worker exits.
        _exit3()


class Finder:
    def __init__(self):
        self.armed = True

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname != TRIGGER:
            return None
        rt = sys.modules.get("enformer_opt._runtime")
        if rt is not None and getattr(rt, "_ENABLING", False):  # An explicit enable() is already activating the kit.
            disarm()
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        # Keep the hook installed until the module executes, since a caller may only be checking
        # that the package exists.
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            disarm()
            _runtime.defer(_activate)

        spec.loader.exec_module = exec_module
        return spec


def disarm():
    for f in list(sys.meta_path):
        if isinstance(f, Finder):
            f.armed = False
            sys.meta_path.remove(f)


def install(environ=None):
    environ = os.environ if environ is None else environ
    value = (environ.get(ENV) or "").strip().lower()
    if not value or value == "off":
        return None
    if value not in VALUES:
        sys.stderr.write(
            f"[enformer-opt] NOT ACTIVE mode={value} reason=unknown {ENV} value {value!r} (use exact or "
            "off, or leave it unset)\n"
        )
        _exit3()
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder()
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
