"""Format the `[gpnstar-opt]` log lines that this package prints to stderr."""

from __future__ import annotations

import os
import re
from functools import cache, partial
from typing import Mapping, Optional, Sequence

from opt_core import report as core
from opt_core.modes import levers_label

from ._names import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE, LEVERS, MODE, TAG  # noqa: F401

PREFIX = core.prefix(TAG)
line = partial(core.line, PREFIX)
IMPL = "gpnstar_opt.accel.patches"
KV_ROUTES = ("dedup", "unifiedkv", "stock")  # K/V projection code paths.
KV_REASONS = ("kvcheck", "small_batch", "memory", "none")  # Reasons for choosing a K/V code path.
# Fields after the mode and optimization list on ACTIVE and DRY-RUN lines.
HEAD_KEYS = ("gpu", "gpu_class", "memory_mib", "model", "gpn", "torch", "transformers")

RE_ACTIVE = re.compile(
    r"^\[gpnstar-opt\] ACTIVE mode=(?P<mode>exact) optimizations=(?P<levers>\S+) gpu=(?P<gpu>\S+) gpu_class=(?P<card>\S+) memory_mib=(?P<mib>\S+) model=(?P<model>\S+) gpn=(?P<gpn>\S+) "
    r"torch=(?P<torch>\S+) transformers=(?P<transformers>\S+) tf32=(?P<tf32>on|off|unknown)(?P<words>( \S+=\S+)*)$"
)
RE_LEVER = re.compile(
    r"^\[gpnstar-opt\] LEVER name=(?P<name>\S+) state=(?P<state>on|off|skipped)(?: reason=(?P<reason>\S+))? impl=(?P<impl>\S+) origin=kit$"
)
RE_KV = re.compile(
    r"^\[gpnstar-opt\] KV route=(?P<route>dedup|unifiedkv|stock|none) pairs=(?P<pairs>\d+) rejects=(?P<rejects>\d+) shape=(?P<shape>\S+)"
    r" first_ms=(?P<first_ms>\d+|none) reason=(?P<reason>kvcheck|small_batch|memory|none) compile=(?P<compile>on|off)$"
)
RE_NOT_ACTIVE = re.compile(r"^\[gpnstar-opt\] NOT ACTIVE: (?P<reason>.+)$")
RE_DRY_RUN = re.compile(
    r"^\[gpnstar-opt\] DRY-RUN mode=(?P<mode>exact) optimizations=(?P<levers>\S+) .*would_refuse=(?P<would_refuse>.+)$"
)
RE_COMPILE = re.compile(
    r"^\[gpnstar-opt\] torch\.compile is not applied to the optimized model \(surrounding code: (?P<rest>compiled|eager)\)$"
)
RE_REMOVED = re.compile(
    r"^\[gpnstar-opt\] REMOVED patches=(?P<arm>\d+) hooks=(?P<hooks>\d+) models=(?P<models>\d+) optimizations=kept$"
)
COMPILE_REST = ("compiled", "eager")


def emit(text: str, stream=None) -> str:
    return core.emit(text, stream)


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def emit_verbose(text: str) -> None:
    if verbose():
        emit(text)


def token(x) -> str:
    """Return `x` as a single log field, with whitespace replaced by `_`."""
    s = "none" if x is None else str(x).strip()
    return re.sub(r"\s+", "_", s) or "none"


def gpu_field(gpu: Optional[Mapping]) -> str:
    if not gpu:
        return "none"
    return core.gpu_label({"name": token(gpu.get("name")), "sm": gpu.get("sm"), "cc": gpu.get("cc")})


def _head(rep: Mapping) -> list:
    gpu = rep.get("gpu") or {}
    return [
        ("mode", MODE),
        ("optimizations", levers_label(rep.get("levers") or LEVERS)),
        ("gpu", gpu_field(gpu)),
        ("gpu_class", token(rep.get("card") or ("untested" if gpu else None))),
        ("memory_mib", token(gpu.get("mib"))),
        ("model", token(rep.get("model_label"))),
        ("gpn", token(rep.get("gpn_commit8"))),
        ("torch", token(rep.get("torch"))),
        ("transformers", token(rep.get("transformers"))),
    ]


def tf32_field(v) -> str:
    return "unknown" if v is None else ("on" if v else "off")


def active_line(rep: Mapping) -> str:
    return core.with_words(line("ACTIVE", *_head(rep), ("tf32", tf32_field(rep.get("tf32")))), rep.get("words"))


def dry_run_line(rep: Mapping) -> str:
    wr = rep.get("would_refuse") or "none"
    return core.with_words(line("DRY-RUN", *_head(rep)), rep.get("words")) + f" would_refuse={wr}"


def compile_line(rest: str) -> str:
    """Return the log line noting that torch.compile is not applied to the optimized model.

    `rest` says whether the caller's code around the model was compiled.
    """
    return (
        f"{PREFIX} torch.compile is not applied to the optimized model (surrounding code: "
        f"{rest if rest in COMPILE_REST else 'eager'})"
    )


def not_active_line(reason: str, head: Optional[str] = None) -> str:
    return core.not_active_line(TAG, reason, head)


def lever_lines(levers_on: Sequence[str] = LEVERS) -> list:
    """Return a log line for each enabled optimization."""
    return [core.lever_line(TAG, name, "on", impl=IMPL, origin="kit") for name in LEVERS if name in levers_on]


def kv_line(
    route: Optional[str],
    pairs: int,
    rejects: int,
    shape: str = "all",
    first_ms=None,
    reason: Optional[str] = None,
    compile: Optional[bool] = None,
) -> str:
    """Return the log line that reports which K/V code path ran."""
    ms = "none" if first_ms is None else str(int(round(float(first_ms))))
    return line(
        "KV",
        route=route if route in KV_ROUTES else "none",
        pairs=int(pairs),
        rejects=int(rejects),
        shape=token(shape),
        first_ms=ms,
        reason=reason if reason in KV_REASONS else "none",
        compile="on" if compile else "off",
    )


def removed_line(arm: int, hooks: int, models: int) -> str:
    return line("REMOVED", patches=int(arm), hooks=int(hooks), models=int(models), optimizations="kept")


def error_line(msg: str) -> str:
    return f"{PREFIX} ERROR: {msg}"


@cache
def warning(text: str) -> None:
    emit(f"{PREFIX} WARNING: {text}")


@cache
def fallback(lever: str, why: str) -> None:
    """Report a fallback once per process for each optimization and reason."""
    warning(f"FALLBACK name={lever} (slower, same output): {why}")


@cache
def note(text: str) -> None:
    emit(f"{PREFIX} NOTE: {text}")
