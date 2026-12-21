"""Install hooks after the first tensorflow import when ENFORMER_DEEPMIND_OPT=exact.

Optimizations are enabled at the first model load, so scripts can set CUDA_VISIBLE_DEVICES or fork
GPU workers before CUDA starts.
"""

from __future__ import annotations

import os
import sys

from . import _runtime

if getattr(sys, "argv", [])[:1] == ["-m"]:  # Import runpy before Python adds the working directory to sys.path.
    import runpy  # noqa: F401

ENV = "ENFORMER_DEEPMIND_OPT"
TRIGGER = "tensorflow"
VALUES = ("exact", "off")


def _exit3():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(3)


def _install_hooks():
    try:
        _runtime.install_hooks(lambda: _runtime.enable(trigger=ENV))
    except Exception as e:  # noqa: BLE001
        _runtime.disable()
        _runtime.fall_back(f"cannot attach to TensorFlow's model loader ({type(e).__name__}: {e})")


class Finder:
    def __init__(self):
        self.armed = True

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname != TRIGGER:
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
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            disarm()
            _install_hooks()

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
            f"[enformer-deepmind-opt] NOT ACTIVE mode={value} reason=unknown {ENV} value {value!r} (use exact or off)\n"
        )
        _exit3()
    if "tensorflow" in sys.modules:
        _install_hooks()
        return None
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder()
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
