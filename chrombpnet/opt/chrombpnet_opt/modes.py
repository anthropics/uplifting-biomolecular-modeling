"""Define the kit's modes and the command line that runs the kit.

Mode `exact` applies TensorFlow's determinism settings (TF32 off, deterministic ops, seed 0). In
this mode, the K1 convolutions run as fp32 chains in stock's summation order (route k1 precision
fp32); stock runs on a card whose tables give no K1 route under the recipe (A100 / sm_80, B200:
stack.activate). Its output is normally bit-for-bit equal to `chrombpnet pred_bw` run with the
same settings.
"""

import os
from typing import Tuple

ENV = "CHROMBPNET_OPT"
ENV_DET = "CHROMBPNET_OPT_DET"  # In mode `off`, "1" enables TensorFlow's determinism settings.
MODES = ("off", "exact", "fast")  # type: Tuple[str, ...]
DEFAULT_MODE = "fast"
DET_MODES = ("exact",)
STOCK_CONSOLE_SCRIPT = "chrombpnet"
SUBCOMMAND = "pred_bw"
KIT_LINE_RELPATH = os.path.join("tf", "pred_bw_fast.py")


def check_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m not in MODES:
        raise ValueError("unknown mode {!r} (expected {})".format(mode, "|".join(MODES)))
    return m


def kit_line_script(kit_home: str) -> str:
    return os.path.join(kit_home, KIT_LINE_RELPATH)


def documented_line(kit_home: str, args, python: str = None) -> list:
    return [python or "python", kit_line_script(kit_home)] + list(args)
