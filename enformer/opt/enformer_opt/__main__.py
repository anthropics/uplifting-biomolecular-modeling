"""Check whether the Enformer kit can run on this machine, without applying it.

Usage: python -m enformer_opt check [--json]
"""

from __future__ import annotations

import os
import sys

from . import _runtime

USAGE = "usage: python -m enformer_opt check [--json]"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, file=sys.stderr)
        return 0 if argv else 2
    if argv[0] != "check" or any(a not in ("--json",) for a in argv[1:]):
        print(f"{_runtime.PREFIX} unknown arguments {argv!r}\n{USAGE}", file=sys.stderr)
        return 2
    rep = _runtime.check()
    if "--json" in argv:
        import json

        print(json.dumps(rep, indent=1, default=str))
    return 0 if rep.get("active") else 3


if __name__ == "__main__":
    if not getattr(sys.flags, "safe_path", False) and sys.path[0] == os.getcwd():
        del sys.path[0]  # "python -m" adds the working directory to the import path.
    sys.exit(main())
