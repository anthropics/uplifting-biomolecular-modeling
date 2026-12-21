"""Optimization modules for Mosaic."""

import os

import mosaic_opt

# Load submodules from mosaic_opt so that no stale installed copy can run.
__path__ = [os.path.join(mosaic_opt.__path__[0], "mosaic_fast")]
