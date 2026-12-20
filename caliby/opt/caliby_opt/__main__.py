"""Entry point for `python -m caliby_opt` and the `caliby-opt` script.

Checks opt_core before importing anything that uses it.
"""

import sys

from .stack import core_gate

core_gate()

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
