"""Exit with an error if opt_core is missing, too old, or incomplete.

Uses only the standard library so that it still runs when opt_core is absent.
"""

import sys

from . import _core  # Puts the pinned opt_core checkout on sys.path if none is installed.
from ._core_gate import gate

if __name__ == "__main__":
    gate(__file__)
    _core.require_or_exit()
    sys.exit(0)
