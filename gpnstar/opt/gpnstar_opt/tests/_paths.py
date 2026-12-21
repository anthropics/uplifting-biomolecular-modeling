"""Paths into the kit directory for tests that need run.sh or PINS.json."""

import os
import sys

import pytest

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT = os.path.dirname(PKG)
TREE = os.path.dirname(OPT)
RUN_SH = os.path.join(TREE, "run.sh")
PINS_JSON = os.path.join(TREE, "stock", "PINS.json")
CHECK_PINS = os.path.join(TREE, "stock", "check_pins.py")
PY = sys.executable


def tree_or_skip():
    if not (os.path.isfile(RUN_SH) and os.path.isfile(PINS_JSON)):
        pytest.skip("requires a source checkout with run.sh and stock/PINS.json")
    return TREE


def env_clean(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPNSTAR_OPT")}
    env.update(extra)
    return env
