"""Command-line entry point for `af3-torch-opt`."""

import os
import sys

TAG = "af3-torch-opt"
EXIT_NOT_ACTIVE = 3


def main(argv=None) -> int:
    from ._core_gate import gate

    gate(__file__, tag=TAG)  # Check the opt_core version before importing anything that loads it.
    from ._producers import PREFIX, mode_word, refuse_if_missing

    refuse_if_missing(argv=argv)
    try:
        from .cli import main as cli_main  # Imports opt_core.
    except ImportError as e:
        sys.stderr.write(
            f"{PREFIX} NOT ACTIVE mode={mode_word(argv)} reason=core_missing:{getattr(e, 'name', None) or e}\n"
        )
        sys.stderr.flush()
        return EXIT_NOT_ACTIVE
    return cli_main(argv)


if __name__ == "__main__":
    # python -m adds the working directory, whose files would replace modules.
    if not getattr(sys.flags, "safe_path", False) and all(map(os.path.isdir, (sys.path[0], "."))):
        if os.path.samefile(sys.path[0], "."):
            del sys.path[0]
    sys.exit(main())
