"""Enable expandable segments in PyTorch's CUDA caching allocator to reduce reserved memory.

A user's own PYTORCH_CUDA_ALLOC_CONF is never overwritten.
"""

import os
import sys

from . import Installed

LEVER = "alloc_expandable"
NAME = "F7.expandable_segments"
SWITCH_ENV = "AFO_ALLOC_EXPANDABLE"
CONF_ENV = "PYTORCH_CUDA_ALLOC_CONF"
WANT = "expandable_segments:True"


def requested() -> bool:
    return (os.environ.get(SWITCH_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def user_conf():
    """Return `(state, value)` for PYTORCH_CUDA_ALLOC_CONF.

    State "present" means the value enables expandable segments.
    """
    from opt_core.mem.torch_alloc import variable

    have = (os.environ.get(variable()) or "").strip()
    if not have:
        return "absent", have
    parts = [p.strip() for p in have.split(",") if p.strip()]
    return ("present" if WANT in parts else "other"), have


# Skip expandable segments when these optimizations may capture CUDA graphs, unless AFO_ALLOC_EXPANDABLE=graphs.
GRAPH_LEVERS = ("denoiser_graph",)


def graph_lever_in_row(mode: str):
    try:
        from ..modes import MODES

        row = list(MODES.get(mode, []))
    except Exception:  # noqa: BLE001
        return None
    off = {w.strip() for w in (os.environ.get("MODEL_OPT_LEVERS_OFF") or "").split(",") if w.strip()}
    for g in GRAPH_LEVERS:
        if g in row and g not in off:
            return g
    return None


def _skipped(tag: str, reason: str) -> Installed:
    def line():
        from opt_core import report as R

        return R.lever_line(
            tag, NAME, "skipped", reason=reason, impl=f"torch.cuda.memory[{WANT}]", origin="core", lever=LEVER
        )

    return Installed(LEVER, True, lines=[line], facts={"via": "none", "reason": reason})


def graph_gate_exceeded(inputs: dict):
    """Return a reason if every input is too large for CUDA-graph capture."""
    try:
        from . import denoiser_graph as DG

        gate = int(DG.max_tokens())
        mb = int((inputs or {}).get("min_bucket") or 0)
    except Exception:  # noqa: BLE001
        return None
    if mb and mb > gate:
        return f"exceeded:{mb}>{gate}"
    return None


def install(mode: str, tag: str, ctx: dict) -> Installed:
    switch = (os.environ.get(SWITCH_ENV) or "1").strip().lower()
    if not requested():
        return _skipped(tag, f"{SWITCH_ENV}=0")
    state, have = user_conf()
    if state == "other":
        wanted = (
            graph_lever_in_row(mode) is None
            or switch == "graphs"
            or graph_gate_exceeded((ctx or {}).get("inputs") or {})
        )
        if wanted and "expandable_segments" not in have and "cudaMallocAsync" not in have:
            from opt_core.mem.torch_alloc import variable

            print(
                f"[{tag}] NOTE your {variable()} turns off the kit's memory setting, so this run may need more GPU "
                "memory. Unset the variable to restore it.",
                file=sys.stderr,
                flush=True,
            )
        return _skipped(tag, f"user_conf:{have.replace(' ', '')[:60]}")
    g = graph_lever_in_row(mode)
    graph_gate = None
    if g is not None and switch != "graphs":
        graph_gate = graph_gate_exceeded((ctx or {}).get("inputs") or {})
        if graph_gate is None:
            return _skipped(tag, f"graph_lever_in_row:{g}")
    try:
        import torch
        from opt_core.mem import torch_alloc as TA
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}")
    facts = {"conf": have or WANT, "via": "present"}
    if graph_gate is not None:
        facts["graph_gate"] = graph_gate
    if state == "absent":
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                TA.write_conf(WANT, via="runtime_api")  # CUDA is already initialized, so update the live allocator.
                facts["via"] = "runtime_api"
            else:
                TA.write_conf(WANT)  # torch reads PYTORCH_CUDA_ALLOC_CONF when it initializes CUDA.
                facts["via"] = "env"
        except Exception as e:  # noqa: BLE001
            return _skipped(tag, f"write:{type(e).__name__}")
        facts["conf"] = os.environ.get(CONF_ENV, WANT)

    def effective():
        try:
            f = TA.effective()
            v = f.get("expandable")
            return ("pending" if v is None else ("true" if v else "false")), str(f.get("source", "?")).replace(" ", "")
        except Exception as e:  # noqa: BLE001
            return "unreadable", type(e).__name__

    def line() -> str:
        from opt_core import report as R

        eff, src = effective()
        extra = {"graph_gate": facts["graph_gate"]} if facts.get("graph_gate") else {}
        return R.lever_line(
            tag,
            NAME,
            "on",
            impl=f"torch.cuda.memory[{WANT}]",
            origin="core",
            lever=LEVER,
            via=facts["via"],
            conf=str(facts["conf"]).replace(" ", ""),
            effective=eff,
            source=src,
            **extra,
        )

    def gate():
        from opt_core.gates import Gate

        eff, src = effective()
        # Fail only if the allocator reports the setting did not take effect.
        ok = not (eff == "false" and src == "snapshot")
        return Gate(
            name=NAME,
            ok=ok,
            reason=(None if ok else f"allocator reports expandable_segments not in effect (via={facts['via']})"),
            details=dict(facts, effective=eff, source=src),
            words=(),
        )

    return Installed(LEVER, True, lines=[line], gates=[gate], facts=facts)
