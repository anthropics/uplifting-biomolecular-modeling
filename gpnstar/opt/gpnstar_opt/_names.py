"""Constants shared across the GPN-Star kit."""

import os

ENV = "GPNSTAR_OPT"
TAG = "gpnstar-opt"
MODE = "exact"
# Optimizations in the order they are applied.
LEVERS = ("devconst", "constcache", "srcgather", "unifiedkv", "dedup", "colattn", "fusedattn", "graph")
ACCEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "accel")
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3  # Must match opt_core.report.
