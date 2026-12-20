"""Entry point that checks the pinned `opt_core` and required modules, then runs the CLI."""

import os
import sys

# Must match `report.TAG`. Not imported from `report`, because the `opt_core` check runs before `report` can load.
TAG = "protenix-v1-opt"


def main(argv=None):
    from ._core_gate import gate

    gate(__file__, tag=TAG)
    from ._producers import refuse_if_missing

    refuse_if_missing()
    from .cli import main as cli_main

    code = cli_main(argv)
    # With several GPUs, a failed process can hang on exit while the others wait for it, so limit that time.
    # Do so only in the first GPU's process, since another one's exit could interrupt it as it writes the outputs.
    if code and (rowpair := sys.modules.get(f"{__package__}.rowpair")) and rowpair.STATE["rank"] == 0:
        rowpair.D.exit_code(code)
    return code


# For the installed command, keep the working directory off sys.path in child processes.
if sys.argv and os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
