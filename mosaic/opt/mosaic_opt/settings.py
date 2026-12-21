"""Step-count settings for the design driver, with defaults parsed from its source."""

import ast
import os
from typing import Dict, Optional

from .modes import DRIVER_RELPATH

DRIVER_FLAGS = (
    "--seed", "--binder-length", "--target-copies", "--weights", "--features-in", "--features-sha", "--features-out",
    "--steps1", "--steps2", "--target-fasta", "--first-record", "--msa", "--epitope",
)


def driver_defaults(kit_home: str) -> Dict[str, object]:
    """Parse the driver's argparse defaults from source, since importing the driver runs it."""
    path = os.path.join(kit_home, DRIVER_RELPATH)
    tree = ast.parse(open(path, "r", encoding="utf-8").read(), filename=path)
    out: Dict[str, object] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
        ):
            flag = ast.literal_eval(node.args[0])
            default = None
            for kw in node.keywords:
                if kw.arg == "default":
                    default = ast.literal_eval(kw.value)
            out[flag] = default
    missing = [f for f in DRIVER_FLAGS if f not in out]
    if missing:
        raise ValueError(f"{path} is missing these options: {missing}")
    return out


def effective(kit_home: str, steps1: Optional[int] = None, steps2: Optional[int] = None) -> dict:
    d = driver_defaults(kit_home)
    eff = {"--steps1": d["--steps1"], "--steps2": d["--steps2"]}
    if steps1 is not None:
        eff["--steps1"] = int(steps1)
    if steps2 is not None:
        eff["--steps2"] = int(steps2)
    return eff


def flags(eff: dict) -> list:
    return ["--steps1", str(eff["--steps1"]), "--steps2", str(eff["--steps2"])]
