"""Entry point for mode `off`, which runs the upstream ColabDesign code."""

import sys

from .launch import main

if __name__ == "__main__":
    sys.exit(main("stock"))
