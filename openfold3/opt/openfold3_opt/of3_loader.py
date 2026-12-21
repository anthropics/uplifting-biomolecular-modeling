"""Cap the OpenFold3 predict DataLoader's worker count at the number of query items.

Outputs are unchanged because each item keeps the same worker and seed.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any, Dict, Optional

PREFIX = "[openfold3-opt/loader_workers]"
ENV: Optional[str] = None  # Environment variable that enables this optimization.
ENV_CAP: Optional[str] = None
VALUES = ("1",)
CAPS = ("items", "none")
M_DATA: Optional[str] = None
PREDICT_MODES = ("predict", "prediction", "inference")
CONFIGURABLE = ("PREFIX", "ENV", "ENV_CAP", "M_DATA", "PREDICT_MODES")

STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "cap": None,
    "loaders": 0,
    "configured": [],
    "used": [],
    "items": [],
}


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def cap_word(environ=None) -> str:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_CAP) or "").strip() if ENV_CAP else ""
    if not v:
        return "items"
    if v not in CAPS:
        raise ValueError(f"{ENV_CAP}={v!r} is not one of {'|'.join(CAPS)}")
    return v


def serving() -> bool:
    return STATE["state"] == "on"


def plan(items: int, configured: int) -> int:
    """Return the worker count for a predict loader with `items` items."""
    configured = int(configured)
    if configured <= 0:
        return configured  # Keep 0 workers as configured so featurization and its RNG draws stay in the main process.
    return max(1, min(int(items), configured))


def census_line() -> str:
    j = lambda xs: ",".join(str(int(x)) for x in xs) or "-"  # noqa: E731
    return (
        f"{PREFIX} LEVER name=loader_workers state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" cap={STATE['cap']} loaders={STATE['loaders']} configured={j(STATE['configured'])} "
        f"used={j(STATE['used'])} items={j(STATE['items'])}"
    )


def _is_predict(mode) -> bool:
    name = getattr(mode, "name", None) or str(mode)
    return str(name).split(".")[-1].lower() in PREDICT_MODES


def _make_generate(orig):
    def generate_dataloader(self, mode, *a, **k):
        if not _is_predict(mode):
            return orig(self, mode, *a, **k)
        try:
            items = len(self.datasets_by_mode[mode])
            configured = int(self.num_workers)
        except Exception as e:  # noqa: BLE001
            _log(
                f"predict loader: cannot read the number of inputs ({type(e).__name__}: {str(e)[:80]}). Using the "
                "configured worker count."
            )
            STATE["reason"] = "items_unreadable"
            return orig(self, mode, *a, **k)
        used = plan(items, configured) if STATE["cap"] == "items" else configured
        STATE["loaders"] += 1
        STATE["configured"].append(configured)
        STATE["used"].append(used)
        STATE["items"].append(items)
        if used == configured:
            return orig(self, mode, *a, **k)
        self.num_workers = used
        try:
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(f"predict loader: {items} input(s), reducing workers from {configured} to {used}")
            return orig(self, mode, *a, **k)
        finally:
            self.num_workers = configured

    generate_dataloader.__wrapped__ = orig
    generate_dataloader._of3opt_loader_workers = True
    return generate_dataloader


def install(environ=None) -> dict:
    """Wrap `DataModule.generate_dataloader` to cap predict loader workers. Idempotent."""
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not M_DATA:
        raise RuntimeError(
            f"{PREFIX} is not configured for a model: the kit adapter must call configure(M_DATA=) before install"
        )
    cap = cap_word(environ)
    STATE["cap"] = cap
    import importlib

    try:
        D = importlib.import_module(M_DATA)
        cls = D.DataModule
        orig = cls.generate_dataloader
        _ = cls.predict_dataloader
    except Exception as e:  # noqa: BLE001
        STATE.update(installed=True, state="refused", reason=f"no_datamodule:{type(e).__name__}")
        _log(
            f"{M_DATA}.DataModule.generate_dataloader not found ({type(e).__name__}: {str(e)[:120]}). Falling back to "
            "the original DataLoader settings."
        )
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    if not getattr(orig, "_of3opt_loader_workers", False):
        cls.generate_dataloader = _make_generate(orig)
    STATE.update(installed=True, state="on", reason="cap_none" if cap == "none" else "")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "installed: the predict DataLoader worker count is capped at the number of inputs"
            if cap == "items"
            else f"installed, {ENV_CAP}=none: every predict DataLoader keeps the configured worker count"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE


def uninstall() -> None:
    import importlib

    D = importlib.import_module(M_DATA)
    g = D.DataModule.generate_dataloader
    if getattr(g, "_of3opt_loader_workers", False):
        D.DataModule.generate_dataloader = g.__wrapped__
    STATE.update(installed=False, state="off", reason="", loaders=0, configured=[], used=[], items=[])
