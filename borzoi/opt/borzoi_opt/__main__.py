"""Run the `borzoi-opt` command line via `python -m borzoi_opt`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
