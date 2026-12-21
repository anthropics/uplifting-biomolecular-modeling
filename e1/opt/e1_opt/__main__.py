"""Run the e1-opt command line as `python -m e1_opt <command> ...`."""

import os
import sys

if __name__ == "__main__":
    try:
        if not getattr(sys.flags, "safe_path", False) and sys.path[0] == os.getcwd():
            del sys.path[0]  # Make no further imports from the working directory.
    except OSError:  # It may have been deleted.
        pass
    from .cli import main

    sys.exit(main())
