"""Entry point for `python -m opendde_opt`."""

import os
import sys


def main(argv=None):
    from ._core_gate import gate

    gate(__file__, "opendde-opt")  # Exit early if opt_core is missing or too old.
    from ._producers import refusal

    r = refusal()
    if r:
        sys.stderr.write(r + "\n")
        sys.stderr.flush()
        return 3
    try:
        from .cli import main as cli_main
    except ImportError as e:
        name = getattr(e, "name", None) or str(e)
        if name and (name == "opt_core" or str(name).startswith("opt_core")):
            sys.stderr.write(
                f"[opendde-opt] NOT ACTIVE reason=core_missing:{name} (pip install -e common/opt_core -e opendde/opt)\n"
            )
            sys.stderr.flush()
            return 3
        raise
    return cli_main(argv)


# For the installed command, keep the working directory off sys.path in child processes.
if os.path.realpath(sys.argv[0]).endswith("-opt"):
    os.environ["PYTHONSAFEPATH"] = "1"
if __name__ == "__main__":
    sys.exit(main())
