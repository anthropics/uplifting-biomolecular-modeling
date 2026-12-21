#!/usr/bin/env python
"""Run AlphaFold 3's run_alphafold.py with the flashpairformer optimization installed."""

import os, runpy, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af3_flashpairformer  # noqa: F401  # Importing installs the optimization, configured by AF3_FLASHPAIRFORMER.

if len(sys.argv) < 2 or not sys.argv[1].endswith(".py"):
    sys.exit("usage: run_alphafold_flashpairformer.py /path/to/run_alphafold.py [run_alphafold flags...]")
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
