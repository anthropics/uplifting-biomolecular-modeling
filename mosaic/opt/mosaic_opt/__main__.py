"""Entry point for `python -m mosaic_opt`.

Checks the installed opt_core version before importing the CLI.
"""

import sys

from . import core_gate

core_gate()

from .cli import main  # noqa: E402  # Imported after `core_gate()`, since cli imports opt_core.

if __name__ == "__main__":
    sys.exit(main())
