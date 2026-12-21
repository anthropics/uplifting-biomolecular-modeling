"""Entry point for `python -m flashzoi_opt`."""

import os
import sys

# Don't import dependencies from the working directory.
if __name__ == "__main__" and not getattr(sys.flags, "safe_path", False) and sys.path[0] == os.getcwd():
    del sys.path[0]

from . import cli  # noqa: E402


def main(argv=None) -> int:
    if weights := os.environ.get("FLASHZOI_WEIGHTS"):
        if os.environ.get("HF_HUB_CACHE") != weights:
            from . import caches

            caches.warn_without_config(weights)
        os.environ.setdefault("HF_HUB_CACHE", weights)
        os.environ["HF_HUB_OFFLINE"] = "1"
    return cli.main(argv)


if __name__ == "__main__":
    sys.exit(main())
