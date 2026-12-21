"""Entry point for `python -m boltzgen_opt`."""

import os
import sys

from . import core_gate

core_gate()

from .cli import main  # noqa: E402  # Must follow core_gate(), since cli imports opt_core.

# For the installed command, keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
