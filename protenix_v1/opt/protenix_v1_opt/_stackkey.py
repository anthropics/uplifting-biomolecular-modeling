"""Print the JIT cache key, or `unknown` if it cannot be determined."""

import sys

TAG = "protenix-v1-opt"  # Must match report.TAG, which can't be imported before `gate` runs.

if __name__ == "__main__":
    from ._core_gate import gate

    gate(__file__, tag=TAG)
    from ._producers import refuse_if_missing

    refuse_if_missing()
    from opt_core.jit_cache import StackKeyUnknown, key

    try:
        print(key())
    except StackKeyUnknown:
        print("unknown")
    sys.exit(0)
