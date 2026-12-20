"""Run the `rfdiffusion3-opt` CLI after checking that the pinned opt_core is importable."""

from ._autoload import core_gate

core_gate()  # Runs before anything imports opt_core.

import sys  # noqa: E402

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
