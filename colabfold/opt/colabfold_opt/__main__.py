"""Run the `colabfold-opt` CLI via `python -m colabfold_opt`."""

import os
import sys

# Like run.sh, keep the current directory off sys.path.
if __name__ == "__main__" and not getattr(sys.flags, "safe_path", False):
    if os.path.isdir(".") and os.path.isdir(sys.path[0]) and os.path.samefile(sys.path[0], "."):
        del sys.path[0]
    os.environ["PYTHONSAFEPATH"] = "1"

from ._autoload import TAG, core_missing
from ._core_gate import gate


def main(argv=None):
    gate(__file__, tag=TAG)  # Check opt_core before anything imports from it.
    try:
        from .cli import main as cli_main
    except ImportError as e:
        return core_missing(e)
    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
