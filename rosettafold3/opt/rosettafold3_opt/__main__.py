"""Run the rosettafold3_opt CLI after checking that a compatible opt_core is installed."""

import os
import sys

from . import _core
from ._core_gate import gate

gate(__file__)  # Exit before any opt_core import if the opt_core version check fails.

_core.require_or_exit()
try:
    from .cli import main
except ImportError as _e:
    sys.stderr.write(f"{_core.NOT_ACTIVE_PREFIX} {_core.not_active_reason(_e)}\n")
    sys.stderr.flush()
    sys.exit(_core.EXIT_NOT_ACTIVE)

# For the installed command, keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    try:
        sys.exit(main())
    except ImportError as _e:
        sys.stderr.write(f"{_core.NOT_ACTIVE_PREFIX} {_core.not_active_reason(_e)}\n")
        sys.exit(_core.EXIT_NOT_ACTIVE)
