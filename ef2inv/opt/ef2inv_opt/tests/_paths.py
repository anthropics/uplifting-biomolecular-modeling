"""Repository paths used by the tests."""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # Kit root directory.
OPT = os.path.join(ROOT, "opt")
FWD = os.path.join(OPT, "forward")
DK = os.path.join(FWD, "design_speedups")
KDIR = os.path.join(DK, "k")
SDK_STANDIN = os.path.join(OPT, "ef2inv_opt", "_absent_sdk_stub.py")
STOCK_FILE = os.path.join(ROOT, "stock", "src", "cookbook", "tutorials", "binder_design.py")
PINS = json.load(open(os.path.join(ROOT, "stock", "PINS.json")))


def stock_literals(names):
    """Parse named top-level constants from upstream's binder_design.py without importing it."""
    import ast

    tree = ast.parse(open(STOCK_FILE).read())
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in names
    }
