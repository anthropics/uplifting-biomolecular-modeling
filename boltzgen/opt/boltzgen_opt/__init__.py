"""Public interface for enabling the BoltzGen inference optimizations.

Call `enable()`, or start Python with BOLTZGEN_OPT set to a mode. This module loads at interpreter
start, so keep torch and opt_core imports lazy.
"""

from __future__ import annotations

__version__ = "0.5.2"
__all__ = ["enable", "status", "ActivationError", "MODES", "DEFAULT_MODE", "__version__"]
TAG = "boltzgen-opt"


STATUS_LINE = (
    r"\[[\w -]+\] ((LEVER|CENSUS|HOST|PEAK) |EXIT tally: |KERNELS route(?!.*=(absent|fallback):(?!no-call))|load\w* .*load_s=|((?!not )\w+ )?(installed|stats: \{)"
    r"|mode=graph|released \d|coverage OK|captured step graph|TokenDistanceModule row-chunked|environment proven clean|step .* rc=0$)|inproc step"
)


def shown(line: str) -> str:
    """Return `line` as it should be printed, or "" to hide a status line.

    MODEL_OPT_VERBOSE=1 shows all lines. So does setting BG_TIMING_FILE, because the design command
    parses its child's status lines.
    """
    import os, re

    if os.environ.get("MODEL_OPT_VERBOSE") == "1" or "BG_TIMING_FILE" in os.environ:
        return line
    return (
        ""
        if re.match(STATUS_LINE, line)
        else re.sub(
            r"^(\S+) ACTIVE mode=(\w+)\b(?!.* (dropped|partial|fallback)=).*", r"\1 Running with --mode \2.", line
        )
    )


def print_if_shown(line: str = "", **how) -> None:
    if not line or (line := shown(line)):
        print(line, **how)


def print_fresh(line: str, stream=None) -> str:
    """Print a line starting at column 0, even after a tqdm progress bar."""
    import sys

    out = stream if stream is not None else sys.stderr
    out.write("\n" + line + "\n")
    out.flush()
    return line


_EDITED = {}


def upstream_edited(below: str) -> bool:
    """Return True if upstream's Python files under `below` were edited or cannot be checked."""
    if below not in _EDITED:
        import base64, hashlib, importlib.metadata, importlib.util, pathlib, zipfile

        try:
            root = pathlib.Path(*importlib.util.find_spec("boltzgen").submodule_search_locations).parent
            # Don't keep the wheel open between calls, since forked workers would share its file offset.
            wheel = next(
                filter(
                    zipfile.is_zipfile, pathlib.Path(__file__).resolve().parents[2].glob("stock/boltzgen-*-py3-*.whl")
                ),
                None,
            )
            released = (
                importlib.metadata.PathDistribution(
                    zipfile.Path(wheel, wheel.name.partition("-py3-")[0] + ".dist-info/")
                )
                if wheel
                else importlib.metadata.distribution("boltzgen")
            )
            same = [
                base64.urlsafe_b64encode(hashlib.sha256((root / f).read_bytes()).digest()).decode().rstrip("=")
                == f.hash.value
                for f in released.files or ()
                if f.hash and f.suffix == ".py" and str(f).startswith("boltzgen/" + below)
            ]
        except (ImportError, OSError, AttributeError, ValueError):
            same = []
        _EDITED[below] = not (same and all(same))
    return _EDITED[below]


def core_gate() -> dict:
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


def enable(mode: "str | None" = None, *, strict: bool = False, dry_run: bool = False) -> dict:
    """Activate `mode` in this process and return the activation report.

    With `strict=True`, a rejected or partial activation raises instead of returning the report.
    """
    core_gate()
    from . import stack

    return stack.activate(mode, dry_run=dry_run, strict=strict)


def status() -> dict:
    core_gate()
    from . import stack

    return stack.status()


def __getattr__(name):
    if name == "ActivationError":
        core_gate()  # Check the opt_core version first, since stack.py imports opt_core.
        from .stack import ActivationError

        return ActivationError
    if name in ("MODES", "DEFAULT_MODE"):
        from . import modes

        return getattr(modes, name)
    raise AttributeError(name)
