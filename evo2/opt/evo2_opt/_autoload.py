"""Enable the kit when the `evo2` package is imported, if EVO2_OPT is `exact` or `fast`."""

import os
import sys

ENV = "EVO2_OPT"
MODES = ("exact", "fast", "off")
TRIGGER = "evo2"
FINDER = None


class _Finder:
    def __init__(self, mode):
        self.mode = mode
        self.fired = False

    def find_spec(self, fullname, path=None, target=None):
        if self.fired or fullname.split(".")[0] != TRIGGER:
            return None
        self.fired = True
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        if self.mode not in MODES:
            sys.stderr.write(
                f"[evo2-opt] NOT ACTIVE: Invalid mode {ENV}={self.mode!r}. Should be one of: {', '.join(MODES)}.\n"
            )
            sys.stderr.flush()
            raise SystemExit(2)
        from evo2_opt import activation

        try:
            activation.enable(self.mode, trigger=f"enabled by {ENV}={self.mode} when {fullname} was imported")
        except activation.Evo2OptRefused:
            raise SystemExit(3)  # The requested mode conflicts with one already set.
        return None


def install():
    mode = os.environ.get(ENV)
    if mode is None or mode == "" or mode == "off":
        return None
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return None
    global FINDER
    f = _Finder(mode)
    sys.meta_path.insert(0, f)
    FINDER = f
    return f


install()
