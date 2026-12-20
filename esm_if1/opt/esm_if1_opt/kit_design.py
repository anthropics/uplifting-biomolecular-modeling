"""Run the batched design driver for `design --mode fast`, applying any upstream fixes first."""

import sys


def main(argv=None):
    from . import batched, upstream_fix

    fixes, rest = upstream_fix.split_argv(sys.argv[1:] if argv is None else argv)
    if fixes:
        upstream_fix.apply_files(fixes)
    return batched.main(rest, route="kit")


if __name__ == "__main__":
    sys.exit(main())
