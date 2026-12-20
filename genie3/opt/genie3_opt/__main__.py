"""Entry point for `python -m genie3_opt`, which checks opt_core before importing the CLI."""

import sys

from ._core import core_gate

core_gate()

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
