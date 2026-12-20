"""Entry point for `python -m boltz2_opt` that checks the installed `opt_core` version first.

The checks must run before anything imports `opt_core`, so keep the `cli` import inside `main`.
"""

import os
import sys


def main(argv=None) -> int:
    from ._core_gate import gate
    from ._autoload import TAG, require_core

    gate(__file__, TAG)
    require_core()
    from .cli import main as cli_main

    return cli_main(argv)


# Keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
