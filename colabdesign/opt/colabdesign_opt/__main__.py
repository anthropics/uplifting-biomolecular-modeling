"""Entry point that checks the opt_core version before running the CLI."""

import sys

from . import TAG

EXIT_INACTIVE = 3  # Must match `EXIT_NOT_ACTIVE` in `report` and `_core_gate`.


def main(argv=None):
    from ._core_gate import gate

    gate(__file__, tag=TAG)
    try:
        from .cli import main as cli_main
    except ImportError as e:
        missing = getattr(e, "name", None) or str(e)
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: core_missing:{missing} ({e}); reinstall with: pip install -e <repo>/common/opt_core "
            "-e <repo>/colabdesign/opt\n"
        )
        sys.stderr.flush()
        return EXIT_INACTIVE
    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
