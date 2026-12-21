"""Locate BindCraft's settings files and load the advanced settings at run time."""

from __future__ import annotations

import json
import os
from typing import Optional

from .names import BINDCRAFT_DIR, absolute, sha256_file

NAME = "default_4stage_multimer"
SETTINGS_RELPATH = os.path.join(BINDCRAFT_DIR, "settings_advanced", NAME + ".json")  # Relative to the kit directory.
FILTERS_RELPATH = os.path.join(BINDCRAFT_DIR, "settings_filters", "default_filters.json")
PIN_KEY = "settings"


class SettingsError(ValueError):
    """Raised when a settings file or its entry in PINS.json is missing or invalid."""


def path(tree: str) -> str:
    return os.path.join(tree, SETTINGS_RELPATH)


def filters_path(tree: str) -> str:
    return os.path.join(tree, FILTERS_RELPATH)


def pinned_relpath(tree: str) -> str:
    with open(os.path.join(tree, "stock", "PINS.json"), "r", encoding="utf-8") as fh:
        pins = json.load(fh)
    rec = pins.get(PIN_KEY) or {}
    if not rec.get("file"):
        raise SettingsError(f"stock/PINS.json has no {PIN_KEY}.file")
    return rec["file"]


def load(tree: str, advanced: Optional[str] = None, filters: Optional[str] = None) -> dict:
    """Load BindCraft's advanced settings JSON and resolve the filters file path."""
    if advanced is None:
        p, name, label = path(tree), NAME, SETTINGS_RELPATH
        if not os.path.isfile(p):
            raise SettingsError(f"default settings file not found: {SETTINGS_RELPATH} in {tree}")
        declared = pinned_relpath(tree)
        if os.path.normpath(declared) != os.path.normpath(SETTINGS_RELPATH):
            raise SettingsError(f"stock/PINS.json {PIN_KEY}.file = {declared!r}, expected {SETTINGS_RELPATH!r}")
    else:
        p = absolute(advanced)
        name, label = os.path.splitext(os.path.basename(p))[0], p
        if not os.path.isfile(p):
            raise SettingsError(f"--advanced {advanced}: no such file")
    f = filters_path(tree) if filters is None else absolute(filters)
    if filters is not None and not os.path.isfile(f):
        raise SettingsError(f"--filters {filters}: no such file")
    with open(p, "r", encoding="utf-8") as fh:
        adv = json.load(fh)
    return {"name": name, "file": label, "path": p, "sha256": sha256_file(p), "advanced": adv, "filters": f}


def record(s: dict) -> dict:
    return {"name": s["name"], "file": s["file"], "sha256": s["sha256"]}


def iteration_counts(advanced: dict) -> dict:
    """Return the iteration counts for the four design phases."""
    try:
        return {
            "soft": int(advanced["soft_iterations"]),
            "temp": int(advanced["temporary_iterations"]),
            "hard": int(advanced["hard_iterations"]),
            "greedy": int(advanced["greedy_iterations"]),
        }
    except KeyError as e:
        raise SettingsError(f"required setting {e} is missing from the advanced settings file") from None
