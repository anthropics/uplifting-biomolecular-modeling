"""Enable esmc_opt in the mode set by ESMC_OPT just before `esm` is first imported."""

import os
import sys

ENV = "ESMC_OPT"
TRIGGERS = ("esm",)
# Keep in sync with esmc_opt.modes.MODES. Duplicated here to avoid extra imports at interpreter startup.
MODES = ("exact", "off")
STOCK_MODES = ("off",)


class Finder:
    def __init__(self, mode):
        self.mode = mode
        self.armed = True
        self.fired = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers.models.esmc":
            from .stack import watch_stock_faults

            watch_stock_faults()
        if not self.armed or fullname not in TRIGGERS:
            return None
        self.armed = False  # Disable the trigger first so that imports of `esm` inside enable() use the normal finders.
        self._fire(fullname)
        return None

    def _fire(self, trigger):
        self.fired = trigger
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        import esmc_opt

        esmc_opt.enable(self.mode, trigger=f"import {trigger}")


def install(environ=None):
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode in STOCK_MODES:
        return None
    if mode not in MODES:
        sys.stderr.write(
            f"[esmc-opt] NOT ACTIVE: unknown {ENV}={mode!r} (expected {'|'.join(MODES)}). Running the original ESM C.\n"
        )
        return None
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
