"""Format the status lines that proteinmpnn_opt prints, prefixed `[proteinmpnn-opt]`."""

from __future__ import annotations

import os
import shlex
import sys
from typing import Sequence

from opt_core import report as core_report
from opt_core.report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE, gpu_label

from .modes import OPT_OUTS
from . import TAG

PREFIX = core_report.prefix(TAG)
_join = core_report.join
CMD_LINE_FMT = PREFIX + " CMD route=%s variant=%s argv=%s"
NOTE_LINE_FMT = PREFIX + " NOTE %s"
# Used when --num_seq_per_target is not a multiple of --batch_size.
DESIGNS_NOTE_FMT = (
    "designs per target requested=%d produced=%d (--num_seq_per_target is rounded down to a multiple of "
    "--batch_size, which is %d)"
)
CHAIN_ID_UNREAD_NOTE_FMT = (
    "--chain_id_jsonl %s is ignored for a single PDB file. Use --pdb_path_chains to choose the chains to design; "
    "without it, all chains are designed"
)
PDB_CHAINS_UNREAD_NOTE = (
    "--pdb_path_chains is ignored in this run. Only --chain_id_jsonl chooses the chains to design; without "
    "it, all chains are designed"
)
NOT_A_FILE_NOTE_FMT = "%s is ignored, because %s isn't a file. Correct the path, or leave the option out"
NO_RESULT_NOTE_FMT = (
    "%d backbone(s) will have no output, so this run will exit with code 1. The first is %s. Give each entry a "
    "unique name, and use only 'ACDEFGHIKLMNPQRSTVWYX-' in its sequence"
)
CHANGED_FMT = (
    "exact mode can't speed up this run because %s differs from the tested ProteinMPNN code or may patch it. For "
    "full speed, use an unmodified clone of the commit in stock/PINS.json, without patches"
)


def verbose() -> bool:
    """Return whether verbose output is enabled."""
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def log_status(line: str, stream=None) -> str:
    if verbose():
        print(line, file=stream or sys.stderr, flush=True)
    return line


def log_error(text: str) -> None:
    print(f"{PREFIX} ERROR: {text}", file=sys.stderr, flush=True)


def _versions(rep: dict) -> str:
    return f"proteinmpnn={rep.get('proteinmpnn_version')}"


def _levers(rep: dict) -> str:
    items = list(rep.get("levers_applied") or [])
    if rep.get("bb_batch") is not None:
        items.append(f"bb_batch={rep['bb_batch']}")
    return _join(items)


def _target(rep: dict) -> str:
    """Return the target GPU suffix, or an empty string if none is configured."""
    tg = rep.get("target_gpu")
    if not tg:
        return ""
    mem = rep.get("target_gpu_mem_mib")
    m = rep.get("gpu_matches_target")
    return f" target={tg}" + (f"/{mem}MiB" if mem else "") + f" match={'yes' if m else ('none' if m is None else 'no')}"


def _extra(rep: dict) -> str:
    ex = rep.get("stock_args") or []
    return f" stock_args={' '.join(str(t) for t in ex)}" if ex else ""


def _partial(rep: dict) -> str:
    """Return the suffix listing opted-out and skipped optimizations."""
    out = f" opted_out={_join(rep['opted_out'])}" if rep.get("opted_out") else ""
    out += f" partial={_join(rep['partial'])}" if rep.get("partial") else ""
    return out + (" allow_partial=yes" if rep.get("allow_partial") else "")


def activation_line(rep: dict | None) -> str:
    rep = rep or {}
    mode, variant = rep.get("mode"), rep.get("variant")
    head = f"mode={mode} variant={variant}"
    if rep.get("active"):
        line = (
            f"{PREFIX} ACTIVE {head} {_versions(rep)} gpu={gpu_label(rep.get('gpu'))}{_target(rep)} "
            f"levers={_levers(rep)} fallbacks={_join(rep.get('levers_fallback'))}" + _partial(rep)
        )
        return line + _extra(rep)
    if rep.get("dry_run"):
        return (
            f"{PREFIX} DRY-RUN {head} route={rep.get('route')} {_versions(rep)} "
            f"gpu={gpu_label(rep.get('gpu'))}{_target(rep)} levers={_levers(rep)} "
            f"probe={rep.get('probe', {}).get('verdict')}"
            + _partial(rep)
            + (f" reason={rep.get('reason')}" if rep.get("reason") else "")
        )
    reason = rep.get("reason") or "not activated"
    return f"{PREFIX} NOT ACTIVE: {reason}" + (f" ({head})" if mode else "") + _extra(rep)


def weights_line(weights: dict | None) -> str | None:
    """Return the prefixed weights line, or None if no weights file was checked."""
    return f"{PREFIX} {weights['line']}" if weights and weights.get("line") else None


def log_weights(weights: dict | None, stream=None) -> str | None:
    line = weights_line(weights)
    if line:
        print(line, file=stream or sys.stderr, flush=True)
    return line


def log_activation(rep: dict | None, stream=None) -> str:
    """Print the activation line, then the weights line if the report has one."""
    line = activation_line(rep)
    print(line, file=stream or sys.stderr, flush=True)
    log_weights((rep or {}).get("weights"), stream)
    return line


PARTIAL_HEAD, PARTIAL_TAIL = core_report.PARTIAL_REFUSED.replace("{prefix} ", "", 1).split("{detail}")
PARTIAL_ALLOWED_HEAD, PARTIAL_ALLOWED_TAIL = core_report.PARTIAL_ALLOWED.replace("{prefix} ", "", 1).split("{detail}")


def partial_detail(rep: dict) -> str:
    """Describe which requested optimizations were not applied, and why."""
    partial = list(rep.get("partial") or [])
    cpu = [l for l in partial if l in (rep.get("levers_unavailable") or [])]
    gated = {l: v for l, v in (rep.get("gated") or {}).items() if l in partial and l not in cpu}
    ran_without = [l for l in partial if l not in cpu and l not in gated]
    parts = []
    if cpu:
        parts.append(f"{_join(cpu)}: turned off because no GPU was found")
    if gated:
        parts.append(
            "; ".join(
                f"{l}: turned off because it failed a test on this GPU ({v})"
                + (f". Use {OPT_OUTS[l]} 0 to run without it" if l in OPT_OUTS else "")
                for l, v in gated.items()
            )
        )
    if ran_without:
        parts.append(f"{_join(ran_without)}: requested but did not run")
    return "; ".join(parts) + f" (mode={rep.get('mode')} variant={rep.get('variant')})"


def partial_escape(rep: dict) -> str:
    outs = [f"{OPT_OUTS[l]} 0" for l in (rep.get("partial") or []) if l in OPT_OUTS]
    return (
        f"use {' '.join(outs)} to turn {'it' if len(outs) == 1 else 'them'} off, or " if outs else ""
    ) + "use --allow-partial to continue anyway"


def partial_line(rep: dict) -> str:
    """Return the line printed when some requested optimizations were not applied."""
    if rep.get("allow_partial"):
        return core_report.PARTIAL_ALLOWED.format(prefix=PREFIX, detail=partial_detail(rep))
    return core_report.PARTIAL_REFUSED.format(prefix=PREFIX, detail=partial_detail(rep))


def log_partial(rep: dict, stream=None) -> str:
    line = partial_line(rep)
    print(line, file=stream or sys.stderr, flush=True)
    return line


def cmd_line(route: str, variant: str, argv: Sequence[str]) -> str:
    """Return the CMD line giving a subprocess's full command line."""
    return CMD_LINE_FMT % (route, variant, shlex.join(str(a) for a in argv))


def note_line(text: str) -> str:
    return NOTE_LINE_FMT % text


def log_note(text: str, stream=None) -> str:
    line = note_line(text)
    print(line, file=stream or sys.stderr, flush=True)
    return line


def designs_note(designs: dict) -> str | None:
    """Return a note if some but not all requested designs are produced, else None."""
    if designs["batch_size"] > 0 and designs["produced"] and designs["produced"] != designs["requested"]:
        return DESIGNS_NOTE_FMT % (designs["requested"], designs["produced"], designs["batch_size"])
    return None


def log_cmd(route: str, variant: str, argv: Sequence[str], stream=None) -> str:
    return log_status(cmd_line(route, variant, argv), stream)


def env_clean_line(proof: dict) -> str:
    """Format the result of checking that upstream's subprocess environment has no kit settings."""
    present = proof.get("present") or []
    kit_on_path = proof.get("kit_dirs_on_path") or []
    if not present and not kit_on_path:
        return f"{PREFIX} ENV-CLEAN ok (the original script will run in a clean environment)"
    return f"{PREFIX} ENV-CLEAN present={_join(present)} kit_dirs_on_path={_join(kit_on_path)}"


def exit_tally_line(stats: dict | None, pid: int | None = None) -> str:
    pid = os.getpid() if pid is None else pid
    if not stats:
        return f"{PREFIX} EXIT pid={pid} the run did not start or was interrupted"
    fields = [f"{k}={v}" for k, v in stats.items() if v is not None]
    return f"{PREFIX} EXIT pid={pid} " + " ".join(fields)


def log_exit_tally(stats: dict | None, stream=None) -> str:
    return log_status(exit_tally_line(stats), stream)
