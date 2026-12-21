"""Command-line entry point for the OpenFold3 kit."""

import os
import sys

TAG_ = "openfold3-opt"  # Duplicates report.TAG to avoid an import before the opt_core version check.


def main(argv=None):
    from ._core_gate import gate

    gate(__file__, tag=TAG_)  # Check the opt_core version before importing opt_core.
    from ._autoload import TAG, EXIT_NOT_ACTIVE, core_refusal

    refusal = core_refusal()  # Also reject an opt_core that lacks required modules.
    if refusal:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: reason={refusal}\n")
        return EXIT_NOT_ACTIVE
    from .cli import main as cli_main

    return cli_main(argv) if argv is not None else cli_main()


# For the installed command, keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
