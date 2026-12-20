"""Borzoi kit for faster SAD scoring.

The kit's script is upstream's `borzoi_sad.py` (calico/borzoi @5c93582 on baskerville @544073b) with
the kit's blocks inserted at anchored upstream lines, rendered into `optimized_scripts/` by `build.py` from the
pinned upstream bytes (sha256 asserted).
"""

KIT = "pipeline_tf"
FROZEN_DIRS = ("optimized_scripts",)
