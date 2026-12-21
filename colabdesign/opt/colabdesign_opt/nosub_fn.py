"""Run ColabDesign's no-gradient forward pass (`fn`) without chunking.

Above 384 tokens, outputs may differ slightly from upstream.
"""

from __future__ import annotations

from opt_core import report as _core_report

from . import nosub
from .names import LEVER_NOSUB_FN, TAG

NUMERICS = "precision"
REFUSALS = ()
IMPL = nosub.IMPL


def install() -> None:
    """Enable unchunked `fn`. Call before `mk_afdesign_model`."""
    nosub.install_hook()
    nosub.POLICY["fn"] = nosub.KIT


def installed() -> bool:
    return nosub.POLICY["fn"] == nosub.KIT and nosub.hook_installed()


def uninstall() -> None:
    nosub.POLICY["fn"] = nosub.STOCK
    nosub.uninstall_hook()


def off_line(reason: str) -> str:
    return _core_report.lever_line(TAG, LEVER_NOSUB_FN, "off", reason=reason, impl=IMPL, origin="core")


def evidence() -> dict:
    return {"builds": nosub.builds()}


def lines() -> list:
    return [l for b in nosub.builds() for l in b["lines"] if f" name={LEVER_NOSUB_FN} " in l]
