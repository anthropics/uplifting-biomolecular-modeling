"""Run the ColabDesign design script with optimizations, in mode `exact` or `fast`."""

import sys

from .launch import main

if __name__ == "__main__":
    sys.exit(main("kit"))
