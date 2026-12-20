"""Shared helpers for protenix_fpf_ditfast."""

import os, sys, json, atexit

PREFIX = "[protenix_fpf_ditfast]"


class LeverRefused(RuntimeError):
    """Raised when an optimization cannot be enabled for this model or environment."""


def say(*a):
    print(PREFIX, *a, file=sys.stderr, flush=True)


def diffusion_module(model):
    m = getattr(model, "diffusion_module", None)
    if m is None and hasattr(model, "module"):
        m = getattr(model.module, "diffusion_module", None)
    if m is None:
        raise LeverRefused("protenix_fpf_ditfast: model has no diffusion_module")
    return m


_EXITS = {}


def register_exit(name, fn):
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
            say(f"EXIT {name} failed to report statistics: {e!r}")
    p = os.environ.get("PTX_LEVER_REPORT", "")
    if p:
        try:
            with open(p, "a") as fh:
                fh.write(json.dumps({"protenix_fpf_ditfast": exits(), "pid": os.getpid()}, default=str) + "\n")
        except Exception:
            pass
