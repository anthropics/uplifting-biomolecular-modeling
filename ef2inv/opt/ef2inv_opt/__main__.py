"""Entry point for `python -m ef2inv_opt`."""

import os
import sys

if __name__ == "__main__" and sys.path[0] == os.getcwd():
    del sys.path[0]  # Keep the working directory off sys.path.

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
