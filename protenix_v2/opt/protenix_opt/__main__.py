"""Run the protenix-opt CLI after checking the pinned opt_core."""

import os
import sys

from . import _core

_core.gate()  # Must run before the CLI imports opt_core.
_why = _core.producer_refusal()
if _why:
    sys.stderr.write(f"[protenix-opt] NOT ACTIVE: {_why}\n")
    sys.stderr.flush()
    sys.exit(3)

from .cli import main  # noqa: E402

# For the installed command, keep the working directory off sys.path in child processes.
if sys.argv and os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
