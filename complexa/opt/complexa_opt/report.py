"""Format the status lines that the Complexa kit prints to stderr."""

from __future__ import annotations

import functools
import os
import shlex
from typing import Optional, Sequence

from opt_core import report as core

from . import TAG

PREFIX = core.prefix(TAG)
line = functools.partial(core.line, PREFIX)
emit = core.emit
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = core.EXIT_OK, core.EXIT_FAIL, core.EXIT_USAGE, core.EXIT_NOT_ACTIVE

INVOCATION_FMT = (
    PREFIX + " INVOCATION route=%s name=%s run=%s cwd=%s t_launch=%.3f t_exit=%.3f wall_s=%.3f rc=%d cmd=%s"
)
OUTPUTS_FMT = PREFIX + " OUTPUTS route=%s item=%s designs_written=%d designs_expected=%s dir=%s root=%s"


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def emit_status(text: str) -> None:
    """Print a status line only when MODEL_OPT_VERBOSE=1."""
    if verbose():
        emit(text)


def _word(v) -> str:
    """Format a value as one token, with None as `none` and spaces as `_`."""
    return "none" if v is None or str(v) == "" else str(v).replace(" ", "_")


def refused(reason: str, mode: Optional[str] = None) -> str:
    """Return the NOT ACTIVE line for a rejected mode or failed check."""
    return core.not_active_line(TAG, reason, head=(f"mode={mode}" if mode else None))


def usage_refused(reason: str) -> str:
    return f"{PREFIX} Usage error: {reason}"


def bad_weights(w: dict, mode: str) -> str:
    return refused(
        f"missing or invalid weights: {'; '.join(w['bad'])}. Check CKPT_PATH ({w['dir']}), or download them with "
        "'bash run.sh install --weights DIR'",
        mode,
    )


def unused_warning(lever: str, why: Optional[str], partly: bool) -> str:
    why = why or "this run never reached the code that it replaces"
    return (
        f"{PREFIX} WARNING: the {lever} optimization wasn't {'always ' * partly}used, because {why}. The run may have "
        "been slower or used more memory."
    )


def shell(argv: Sequence[str]) -> str:
    """Return the argv as one shell-quoted string."""
    return " ".join(shlex.quote(str(a)) for a in argv)


def invocation_line(
    route: str, name, run, cwd: str, t_launch: float, t_exit: float, rc: int, argv: Sequence[str]
) -> str:
    return INVOCATION_FMT % (
        route, _word(name), _word(run), cwd, t_launch, t_exit, t_exit - t_launch, int(rc), shell(argv),
    )


def expected_word(expected) -> str:
    """Return the expected design count, or `unknown` if it can't be counted."""
    return "unknown" if expected is None else _word(expected)


def outputs_line(route: str, item, written: int, expected, root: str, root_source: str = "composed") -> str:
    return OUTPUTS_FMT % (route, _word(item), int(written), expected_word(expected), root, root_source)


def exit_line(
    *,
    mode: str,
    route: str,
    rc: int,
    written: int,
    expected,
    wall: float,
    incomplete: Optional[str],
    exit_code: int,
    partial: Sequence[str] = (),
    gated: Sequence[str] = (),
) -> str:
    pairs = [
        ("pid", os.getpid()),
        ("mode", mode),
        ("route", route),
        ("rc", rc),
        ("designs_written", written),
        ("designs_expected", expected_word(expected)),
        ("wall", f"{wall:.1f}"),
    ]
    if incomplete:
        pairs.append(("incomplete", _word(incomplete)))
    if partial:
        pairs.append(("partial", ",".join(partial)))
    if gated:
        pairs.append(("gated", ",".join(gated)))
    pairs.append(("exit", exit_code))
    return line("EXIT", *pairs)


def dry_run_line(**fields) -> str:
    return line("DRY-RUN", *fields.items())


def hook_line(probe: dict, mode: str) -> str:
    return line(
        "HOOK ok",
        ("python", probe.get("python")),
        ("pth", probe.get("pth") or "none"),
        ("package", probe.get("package") or "none"),
        ("finder", "armed" if probe.get("finder_armed") else "absent"),
        ("mode", mode),
    )


def env_kit_line(removed: dict, exported: dict, present) -> str:
    names = removed["variables"] + [f"PYTHONPATH:{e}" for e in removed["pythonpath"]]
    return (
        f"{PREFIX} ENV-KIT ok ({len(names)} variables removed: {','.join(names) or 'none'}; exported: "
        f"{','.join(f'{k}={v}' for k, v in exported.items())}; present: {','.join(present or []) or 'none'})"
    )


def kit_record_line(summary: dict) -> str:
    """Return the KIT-RECORD line summarizing optimization state across generation processes."""
    return line(
        "KIT-RECORD",
        ("processes", summary["processes"]),
        ("mode", _word(summary.get("mode"))),
        ("state", summary["state"]),
        ("levers_on", ",".join(summary["levers_on"]) or "none"),
        ("levers_skipped", ",".join(summary["levers_skipped"]) or "none"),
        ("predict_steps", summary.get("predict_steps", 0)),
        ("forwards", summary.get("forwards", 0)),
        ("peak_alloc_gib", _word(summary.get("peak_alloc_gib"))),
        ("levers_gated", ",".join(summary.get("levers_gated") or []) or "none"),
    )
