"""Run the proteinmpnn-opt CLI after checking the opt_core version."""

import sys

from . import core_gate

core_gate()

from .cli import main  # noqa: E402  # Import only after `core_gate()` has run.

if __name__ == "__main__":
    sys.exit(main())
