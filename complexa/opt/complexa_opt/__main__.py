"""Entry point for `python -m complexa_opt`.

Checks the opt_core version before importing the CLI.
"""

import sys

from . import core_gate

if __name__ == "__main__" and "complexa_opt" in sys.orig_argv and not sys.flags.safe_path:
    del sys.path[0]  # Keep the working directory off sys.path.
core_gate()

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
