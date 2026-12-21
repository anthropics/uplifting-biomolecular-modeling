"""Print the JIT cache key for the installed torch, CUDA and GPU, or `unknown`."""

import sys

from . import _core

# Exit with status 3 unless the importable opt_core is at least the pinned version. Must run before the imports below.
_core.gate()
_why = _core.producer_refusal()
if _why:
    sys.stderr.write(f"[protenix-opt] NOT ACTIVE: {_why}\n")
    sys.stderr.flush()
    sys.exit(3)

from . import modes  # noqa: E402
from opt_core.jit_cache import StackKeyUnknown  # noqa: E402

if __name__ == "__main__":
    try:
        print(modes.jit_cache_key())
    except StackKeyUnknown:
        print("unknown")
