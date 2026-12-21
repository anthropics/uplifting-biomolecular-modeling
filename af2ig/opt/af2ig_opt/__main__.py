"""Entry point for `python -m af2ig_opt` that checks the opt_core version, then runs the CLI."""

import signal
import sys
import threading

from . import TAG

# Must match cli.EXIT_INACTIVE and _core_gate.EXIT_NOT_ACTIVE. Restated here because importing cli
# fails when opt_core is missing.
EXIT_INACTIVE = 3


def main(argv=None):
    from ._core_gate import gate

    gate(__file__, tag=TAG)
    try:
        from .cli import main as cli_main
    except ImportError as e:
        missing = getattr(e, "name", None) or str(e)
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE: core_missing:{missing} ({e}). From the repository root, run: pip install -e "
            "common/opt_core -e af2ig/opt\n"
        )
        sys.stderr.flush()
        return EXIT_INACTIVE
    if (
        argv is None
        and threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    ):
        # Raise SystemExit so subprocess.run kills its child process instead of leaving it running.
        signal.signal(signal.SIGTERM, lambda number, _: sys.exit(128 + number))
    return cli_main(argv) if argv is not None else cli_main()


if __name__ == "__main__":
    sys.exit(main())
