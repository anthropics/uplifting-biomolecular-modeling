"""Shared helpers for the opendde_fpf_ditfast optimizations."""

import os, sys, json, atexit

PREFIX = "[opendde_fpf_ditfast]"


class LeverRefused(RuntimeError):
    """Raised when an optimization cannot be enabled for this model or environment."""


class StepAside(Exception):
    def __init__(self, word):
        super().__init__(word)
        self.word = word


def count_aside(counts: dict, word: str):
    counts["asides"] = counts.get("asides", 0) + 1
    counts["aside_" + word] = counts.get("aside_" + word, 0) + 1


def say(*a):
    print(PREFIX, *a, file=sys.stderr, flush=True)


def diffusion_module(model):
    m = getattr(model, "diffusion_module", None)
    if m is None and hasattr(model, "module"):
        m = getattr(model.module, "diffusion_module", None)
    if m is None:
        raise LeverRefused("opendde_fpf_ditfast: model has no diffusion_module")
    return m


_EXITS = {}


def register_exit(name, fn):
    """Register fn(), whose returned counters are reported at exit."""
    if not _EXITS:
        atexit.register(_print_exits)
    _EXITS[name] = fn


def exits() -> dict:
    return {n: f() for n, f in _EXITS.items()}


def _print_exits():
    for name, fn in _EXITS.items():
        try:
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                say(f"EXIT {name} " + json.dumps(fn(), default=str))
        except Exception as e:  # pragma: no cover
            say(f"EXIT {name} failed to collect statistics: {e!r}")
    p = os.environ.get("ODDE_SERVED_LEVERS_REPORT", "")
    if p:
        try:
            with open(p, "a") as fh:
                fh.write(json.dumps({"opendde_fpf_ditfast": exits(), "pid": os.getpid()}, default=str) + "\n")
        except Exception:
            pass


def odde_hoist():
    """Return the installed `dit_hoist` optimization from `odde_addon`, or None."""
    try:
        import odde_addon

        h = odde_addon._ACTIVE.get("dit_hoist")
        return h if (h is not None and getattr(h, "installed", False)) else None
    except Exception:
        return None
