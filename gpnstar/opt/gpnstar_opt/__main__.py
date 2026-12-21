"""Check whether the kit can be enabled on this machine, without applying it.

Usage:
    python -m gpnstar_opt check
"""

from __future__ import annotations

import sys

from ._names import EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE, TAG

USAGE = "usage: python -m gpnstar_opt check"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, file=sys.stderr)
        return EXIT_OK if argv else EXIT_USAGE
    if argv != ["check"]:
        print(f"[{TAG}] unknown arguments {argv!r}\n{USAGE}", file=sys.stderr)
        return EXIT_USAGE
    from . import ActivationError, check

    try:
        rep = check()
    except ActivationError:
        return EXIT_NOT_ACTIVE
    # Exit nonzero if enabling the kit would fail.
    return EXIT_OK if rep.get("would_refuse") is None else EXIT_NOT_ACTIVE


if __name__ == "__main__":
    sys.exit(main())
