"""Format the status lines that the `design` and `check` commands print to stderr."""

from __future__ import annotations

import os
from typing import Mapping, Optional, Sequence

from opt_core import report as _core

from . import TAG

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NOT_ACTIVE = (
    _core.EXIT_OK,
    _core.EXIT_FAIL,
    _core.EXIT_USAGE,
    _core.EXIT_NOT_ACTIVE,
)
PREFIX = _core.prefix(TAG)
emit = _core.emit
STOCK_CHILD = "esm_if1_opt.stock_design"  # Runs upstream's script for `--mode off`.
KIT_CHILD = "esm_if1_opt.kit_design"  # Runs the batched sampler for `--mode fast`.
LEVER_IMPL = "esm_if1_opt.batched"

INVOCATION_RE = (
    r"^\[esm_if1-opt\] INVOCATION route=(?P<route>stock|kit) name=(?P<name>\S+) argv0=(?P<argv0>\S+) launch_ts=(?P<launch_ts>\d+\.\d{6}) "
    r"exit_ts=(?P<exit_ts>\d+\.\d{6}) wall_s=(?P<wall_s>\d+\.\d{3}) rc=(?P<rc>-?\d+) cache=(?P<cache>hit|miss|na)$"
)
NOT_APPLIED_RE = r"^\[esm_if1-opt\] NOT APPLIED route=(?P<route>stock|kit)(?: (?:seed|batch_size|det)=\S+)+ \(.*\)$"
ACTIVE_RE = (
    r"^\[esm_if1-opt\] ACTIVE mode=fast route=kit levers_requested=batched_sampling levers_applied=(?P<applied>batched_sampling) "
    r"batch_size=(?P<batch_size>\d+) seed=(?P<seed>-?\d+) det=(?P<det>[01]) multichain=(?P<multichain>[01]) nogpu=(?P<nogpu>[01])$"
)


def line(kind: str, *pairs, **fields) -> str:
    return _core.line(PREFIX, kind, *pairs, **fields)


def not_active_stock() -> str:
    return _core.not_active_line(TAG, "running the original script without optimizations", head="mode=off")


def active_line(rep: Mapping, *, batch_size: int, seed: int, det: bool, multichain: bool, nogpu: bool) -> str:
    """Format the ACTIVE status line for `--mode fast`."""
    pairs = [
        ("mode", rep["mode"]),
        ("route", rep["route"]),
        ("levers_requested", _core.join(rep.get("levers"))),
        ("levers_applied", _core.join(rep.get("levers_applied"))),
        ("batch_size", int(batch_size)),
        ("seed", int(seed)),
        ("det", int(bool(det))),
        ("multichain", int(bool(multichain))),
        ("nogpu", int(bool(nogpu))),
    ]
    return line("ACTIVE", *pairs)


NO_BATCH_RAN = "no_batch_ran"  # Reason logged when no batched forward pass ran.


def lever_lines(rep: Mapping, *, batch_size: int, records: Sequence[Mapping]) -> list:
    """Return one status line per applied optimization, with batch counts."""
    items = [r for r in records if r.get("kind") == "ITEM"]
    ran = {
        "rows_per_forward": int(batch_size),
        "batches": len(items),
        "rows": sum(int(r.get("n_seq") or 0) for r in items),
    }
    return [
        _core.lever_line(TAG, name, "on", impl=LEVER_IMPL, origin="kit", **ran)
        if items
        else _core.lever_line(TAG, name, "off", reason=NO_BATCH_RAN, impl=LEVER_IMPL, origin="kit", **ran)
        for name in rep.get("levers_applied") or []
    ]


def refused(reason: str, mode: Optional[str] = None) -> str:
    return _core.not_active_line(TAG, reason, head=(f"mode={mode}" if mode else None))


def not_applied(route: str, pairs, why: str) -> str:
    """Format the NOT APPLIED status line for the given flags."""
    return f"{PREFIX} NOT APPLIED route={route} " + " ".join(f"{k}={v}" for k, v in pairs) + f" ({why})"


def weights_line(w: Mapping) -> str:
    return line("WEIGHTS", file=w["file"], torch_home=w["torch_home"], hub_entry=w["hub_entry"], source=w["source"])


def gpu_word(gpu) -> str:
    return _core.gpu_label(gpu).replace(" ", "_")


def invocation_line(route: str, name: str, argv0: str, launch_ts: float, exit_ts: float, rc: int, cache: str) -> str:
    """Format the INVOCATION line for one child process."""
    if cache not in ("hit", "miss", "na"):
        raise ValueError(f"cache must be hit, miss or na (got {cache!r})")
    return (
        f"{PREFIX} INVOCATION route={route} name={str(name).replace(' ', '_')} argv0={argv0} "
        f"launch_ts={launch_ts:.6f} exit_ts={exit_ts:.6f} wall_s={exit_ts - launch_ts:.3f} rc={int(rc)} cache={cache}"
    )


def exit_line(
    *,
    mode: str,
    route: str,
    rc: int,
    inputs: int,
    n_fasta: int,
    designs_written: int,
    designs_expected: int,
    wall: float,
    incomplete: Optional[str],
    exit_code: int,
) -> str:
    pairs = [
        ("pid", os.getpid()),
        ("mode", mode),
        ("route", route),
        ("rc", int(rc)),
        ("inputs", int(inputs)),
        ("n_fasta", int(n_fasta)),
        ("designs_written", int(designs_written)),
        ("designs_expected", int(designs_expected)),
        ("wall", f"{wall:.1f}"),
    ]
    if incomplete:
        pairs.append(("incomplete", incomplete))
    pairs.append(("exit", int(exit_code)))
    return line("EXIT", *pairs)


def dry_run_line(**fields) -> str:
    return line("DRY-RUN", *fields.items())


def verdict(rc: int, rep: Optional[Mapping], incomplete: Optional[str]) -> dict:
    """Return a dict with the run's exit code, treating incomplete outputs as a failure."""
    return _core.verdict(EXIT_OK if int(rc) == 0 else EXIT_FAILED, rep, False, incomplete)
