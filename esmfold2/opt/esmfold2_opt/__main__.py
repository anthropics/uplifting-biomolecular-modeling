"""Entry point for `python -m esmfold2_opt`."""

import os
import sys

from .cli import main

# For the installed command, keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
