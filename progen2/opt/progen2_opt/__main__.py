"""Entry point for `python -m progen2_opt`."""

import os
import sys

if __name__ == "__main__":
    try:  # `python -m` puts the working directory first on sys.path.
        if sys.path[0] == os.getcwd() and not getattr(sys.flags, "safe_path", False):
            del sys.path[0]
    except FileNotFoundError:
        pass

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
