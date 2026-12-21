"""Entry point for `python -m rfdiffusion1_opt`."""

from ._core_gate import gate
from .report import TAG

gate(__file__, tag=TAG)  # Check the pinned opt_core version before any opt_core import.

import sys  # noqa: E402

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
