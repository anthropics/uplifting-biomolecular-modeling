"""Choose and export the CUDA allocator policy for a kit process."""

from __future__ import annotations

import os
import sys

from opt_core.mem import MemLeverRefused, torch_alloc

from . import ActivationError, modes

POLICY_OF = {modes.EXPANDABLE: "expandable"}
STATE = {"decision": None}

_RESIDUE_KEYS = ("proteinChain", "dnaSequence", "rnaSequence")


def token_floor(jobs) -> dict:
    """Return a lower bound on each job's token count, keyed by job name."""
    out = {}
    for j in jobs or []:
        n = 0
        for ent in j.get("sequences") or []:
            for key in _RESIDUE_KEYS:
                if key in ent and isinstance(ent[key], dict):
                    seq = ent[key].get("sequence") or ""
                    n += len(seq) * int(ent[key].get("count") or 1)
        out[str(j.get("name"))] = n
    return out


def decide_auto(jobs) -> dict:
    n_items = len(jobs or [])
    facts = {"policy": "expandable", "n_items": n_items}
    if not n_items:
        return {**facts, "decision": "default", "reason": "no query inputs read, using the default allocator"}
    return {
        **facts,
        "decision": "export",
        "reason": f"query read ({n_items} input{'s' if n_items != 1 else ''}), using expandable segments",
    }


def apply(res: modes.Resolution, jobs=None) -> dict | None:
    """Export the mode's allocator policy and record the decision.

    Raises ActivationError if the mode requires a policy that can't be exported.
    """
    if res.line is None:
        return None
    if res.line.allocator and modes.expandable_is_off(os.environ):
        from opt_core import lost

        lost.go_on("[opendde-opt]", "big", {"allocator": f"your {modes.ALLOCATOR} turns expandable segments off"})
        return None
    if res.line.allocator:
        if (own := os.environ.get(modes.ALLOCATOR)) and own != res.line.allocator:
            del os.environ[modes.ALLOCATOR]
            if own != torch_alloc.with_users_cap(res.line.allocator):  # A parent process in big mode exports this.
                print(
                    f"[opendde-opt] WARNING: big mode needs {modes.ALLOCATOR}={res.line.allocator}, so it ignores "
                    f"your value, {own}",
                    file=sys.stderr,
                    flush=True,
                )
        policy = POLICY_OF.get(res.line.allocator)
        if policy is None:
            raise ActivationError(
                f"configuration {res.line.name} uses allocator {res.line.allocator!r}, which opt_core does not support"
            )
        try:
            facts = torch_alloc.export(policy, lever=f"{res.line.name}.allocator", cuda_initialized=False)
        except MemLeverRefused as e:
            raise ActivationError(f"configuration {res.line.name}: {e}") from None
        # Keep any memory cap that export() added from PYTORCH_ALLOC_CONF, since res.exports is applied later.
        conf = res.exports[modes.ALLOCATOR] = os.environ[modes.ALLOCATOR]
        # After CUDA init, torch has already read the environment variable, so configure the allocator directly.
        if torch_alloc.torch_state()["cuda_initialized"]:
            sys.modules["torch"].cuda.memory._set_allocator_settings(conf)
        STATE["decision"] = {"lever": "allocator", "decision": "export", **facts}
        return STATE["decision"]
    if "alloc_auto" not in res.line.levers:
        return None
    if jobs is None:
        STATE["decision"] = {
            "lever": "alloc_auto",
            "policy": "expandable",
            "decision": "default",
            "reason": "no query given, using the default allocator",
        }
        return STATE["decision"]
    d = decide_auto(jobs)
    if d["decision"] == "export":
        try:
            d.update(torch_alloc.export(d["policy"], lever="alloc_auto"))
        except MemLeverRefused as e:
            d["decision"], d["reason"] = "refused", str(e)
    STATE["decision"] = {"lever": "alloc_auto", **d}
    return STATE["decision"]


def kit_stats() -> dict | None:
    """Return the allocator decision and the allocator's reported setting."""
    d = STATE["decision"]
    if d is None:
        return None
    out = dict(d)
    try:
        eff = torch_alloc.effective()
        out["effective"], out["effective_source"] = eff.get("expandable"), eff.get("source")
    except Exception as e:  # noqa: BLE001
        out["effective"], out["effective_source"] = None, f"unreadable:{type(e).__name__}"
    return out


def fallbacks(planned) -> list:
    """Return messages if the `alloc_auto` export failed or did not take effect."""
    d = STATE["decision"]
    if d is None or "alloc_auto" not in (planned or ()):
        return []
    if d.get("decision") == "refused":
        return [f"alloc_auto: {d.get('reason')}"]
    if d.get("decision") == "export":
        try:
            eff = torch_alloc.effective().get("expandable")
        except Exception:  # noqa: BLE001
            eff = None
        if eff is False:
            src = torch_alloc.effective().get("source")
            return [
                (
                    "alloc_auto: expandable_segments was exported, but the allocator reports it is not enabled after "
                    f"CUDA work (source {src})"
                )
            ]
    return []
