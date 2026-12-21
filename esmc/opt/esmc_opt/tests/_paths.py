"""Directory paths shared by the tests."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)  # esmc_opt/
OPT = os.path.dirname(PKG)  # opt/
TREE = os.path.dirname(OPT)  # esmc/
KITS = os.path.join(PKG, "kits")
STOCK = os.path.join(TREE, "stock")
