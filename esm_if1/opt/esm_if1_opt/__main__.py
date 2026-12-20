"""Entry point for `python -m esm_if1_opt` that first checks the installed opt_core version."""

import signal
import sys

from . import core_gate

core_gate()
signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # If SIGCHLD is ignored, a failed child's exit status reads as 0.

from .cli import main  # noqa: E402  # Import after checking the opt_core version.

if __name__ == "__main__":
    sys.exit(main())
