"""Exit codes for the BoltzGen kit, re-exported from `opt_core.report`.

`_autoload.py` and `_core_gate.py` keep copies of EXIT_NOT_ACTIVE that must match.
"""

from opt_core.report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

__all__ = ["EXIT_OK", "EXIT_FAIL", "EXIT_USAGE", "EXIT_NOT_ACTIVE"]
