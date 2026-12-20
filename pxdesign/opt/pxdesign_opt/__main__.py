"""Entry point for pxdesign-opt."""

from . import core_gate

core_gate()  # Before `cli` imports opt_core, exit with an error if opt_core is missing or fails its version check.

import os  # noqa: E402
import sys  # noqa: E402

from .cli import main  # noqa: E402

# For the installed command, keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
