"""Disable the optimizations named in MODEL_OPT_LEVERS_OFF, for ablation."""

import os
from dataclasses import replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ENV = "MODEL_OPT_LEVERS_OFF"
TOKEN = "withheld"  # Output key that lists the disabled optimizations.
REASON = "withheld"
BIG_ROW = "big"
BIG_PREFIX = "big_"  # Prefix of registry names for `big` memory optimizations.
NOT_WITHHOLDABLE = {
    "mem": "the memory policy applies in every mode except off and cannot be disabled",
    "rowpair": "the row-sharded pair representation is controlled by --n_gpu (use --n_gpu 1 instead)",
}
ABSENT = {  # Optimizations this kit lacks, accepted as no-ops in every mode.
    "compile": "RoseTTAFold3 does not use torch.compile, so this has no effect (reported as compile=none)",
}
TOKEN_ABSENT = "none"
# Optimizations that share one environment variable must be disabled together.
TOGETHER = (("graph", "graph_safe_ops"),)
REQUIRES: Dict[str, Tuple[str, ...]] = {  # Maps an optimization to all the optimizations it requires.
    "mkdit": ("hoist",),
    "big_atom_pair_local": ("hoist",),
    "confln": ("confhoist",),
}
REQUIRES_ANY: Dict[str, Tuple[str, ...]] = {  # Like REQUIRES, but any one of the listed optimizations is enough.
    "fpf_tg": ("fpf_sapb", "fpf_apb"),
    "fpf_res": ("fpf_trimul", "fpf_ttr"),
}


class WithholdError(ValueError):
    """Raised when a MODEL_OPT_LEVERS_OFF request cannot be applied."""


def _requested_raw(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    raw = (os.environ if environ is None else environ).get(ENV) or ""
    out: List[str] = []
    for w in raw.replace(" ", "").replace("\t", "").split(","):
        if w and w not in out:
            out.append(w)
    return out


def requested(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    return [n for n in _requested_raw(environ) if n not in ABSENT]


def requested_absent(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    return [n for n in _requested_raw(environ) if n in ABSENT]


def absent_token(names: Sequence[str]) -> str:
    return "".join(f" {n}={TOKEN_ABSENT}" for n in names)


def token(names: Sequence[str]) -> str:
    return f" {TOKEN}={','.join(names)}" if names else ""


def big_names() -> Tuple[str, ...]:
    from . import big as _big

    return tuple(BIG_PREFIX + lv for lv in _big.LEVERS)


def mode_set(res) -> List[str]:
    names = list(res.levers)
    if res.row == BIG_ROW:
        names += [n for n in big_names() if n not in names]
    return names


def validate(res, names: Sequence[str]) -> List[str]:
    """Check `names` against the resolved mode and return them."""
    from .registry import LEVERS

    names = list(names)
    if not names:
        return []
    if res.row == "off":
        raise WithholdError(
            f"{ENV}={','.join(names)}: --mode off has no optimizations to disable (unset "
            f"{ENV} to run the original code)"
        )
    members = mode_set(res)
    problems: List[str] = []
    unknown = [n for n in names if n not in LEVERS]
    fixed = [n for n in names if n in NOT_WITHHOLDABLE]
    outside = [n for n in names if n in LEVERS and n not in NOT_WITHHOLDABLE and n not in members]
    if unknown:
        problems.append(f"{','.join(unknown)}: not an optimization in this kit (available: {','.join(LEVERS)})")
    for n in fixed:
        problems.append(f"{n}: {NOT_WITHHOLDABLE[n]}")
    if outside:
        problems.append(f"{','.join(outside)}: not an optimization of mode {res.row} (available: {','.join(members)})")
    for group in TOGETHER:
        named = [n for n in group if n in names]
        if named and len(named) != len([n for n in group if n in members]):
            rest = [n for n in group if n in members and n not in names]
            problems.append(
                f"{','.join(named)}: controlled by RF3_CUDAGRAPH together with {','.join(rest)}, so disable "
                f"{','.join(group)} together"
            )
    kept = [m for m in members if m not in names]
    for m in kept:
        need = [r for r in REQUIRES.get(m, ()) if r in names]
        if need:
            problems.append(f"{','.join(need)}: required by {m} (disable {m} as well)")
        anyof = REQUIRES_ANY.get(m)
        if anyof and any(a in members for a in anyof) and not any(a in kept for a in anyof):
            problems.append(
                f"{','.join(a for a in anyof if a in names)}: {m} requires one of "
                f"{','.join(anyof)} (disable {m} as well)"
            )
    from . import modes as M

    switch_names = [lv for lvs in M.LEVERS_OF_SWITCH.values() for lv in lvs]
    if any(n in switch_names for n in names):
        riding = [lv for lvs in M.LEVERS_OF_SUB.values() for lv in lvs if lv in members and lv not in names]
        if riding:
            problems.append(
                f"{','.join(riding)}: part of the FPF optimization step disabled with "
                f"{','.join(n for n in names if n in switch_names)} (disable {','.join(riding)} as well)"
            )
    if not problems and not [m for m in res.levers if m not in names]:
        problems.append(f"this disables every optimization of mode {res.row}, which is the same as --mode off")
    if problems:
        raise WithholdError(f"invalid {ENV}: " + "; ".join(problems))
    return names


def _arm_without(
    arm: Optional[str],
    components_off: Sequence[str],
    drop_lever_step: bool,
    keep_seam: bool,
    subs_off: Sequence[str] = (),
) -> Optional[str]:
    """Return the `fpf_arm` spec string with the given parts removed."""
    if not arm:
        return arm
    body, _, lstep = arm.partition("@")
    parts = [p for p in body.split("+") if p and p.partition(".")[0] not in components_off]
    from . import modes as M

    names_lever = [p for p in parts if M.LEVERS_OF_FPF.get(p.partition(".")[0])]
    if not names_lever:
        if not keep_seam:
            return None
        parts = ["stock"]
    out = "+".join(parts)
    if lstep and not drop_lever_step:
        step, *subs = lstep.split(".")
        out += "@" + ".".join([step] + [s for s in subs if s not in subs_off])
    return out


def withhold(res, names: Optional[Sequence[str]] = None, environ: Optional[Mapping[str, str]] = None):
    """Return `res` without the requested optimizations."""
    absent = requested_absent(environ) if names is None else [n for n in names if n and n in ABSENT]
    names = requested(environ) if names is None else [n for n in names if n and n not in ABSENT]
    if absent:
        res = replace(res, absent=list(dict.fromkeys(absent)))
    if not names:
        return res
    names = validate(res, names)
    from . import modes as M

    switches = dict(res.switches)
    switch_off = [sw for sw, lvs in M.LEVERS_OF_SWITCH.items() if any(lv in names for lv in lvs)]
    for sw in switch_off:
        switches[sw] = "0"  # The `@` suffix of `fpf_arm` is dropped below because it would turn this flag back on.
    comp_of = {lv: comp for comp, lvs in M.LEVERS_OF_FPF.items() for lv in lvs}
    components_off = [comp_of[n] for n in names if n in comp_of]
    kit_levers = [lv for lv in res.kit_levers if lv not in names]
    subs_off = [sub for sub, lvs in M.LEVERS_OF_SUB.items() if any(lv in names for lv in lvs)]
    arm = _arm_without(
        res.fpf_arm,
        components_off,
        drop_lever_step=bool(switch_off),
        keep_seam=any(lv in M.KIT_LEVERS_ON_FPF_SEAM for lv in kit_levers),
        subs_off=subs_off,
    )
    components, lever_state = M.fpf_components(arm) if arm else ([], None)
    levers = [lv for lv in res.levers if lv not in names]
    levers_off = list(res.levers_off) + [lv for lv in res.levers if lv in names and lv not in res.levers_off]
    notes = list(res.notes) + [
        f"{ENV}: disabled {','.join(names)}"
        + (f" (FPF configuration changed from {res.fpf_arm} to {arm})" if arm != res.fpf_arm else "")
    ]
    return replace(
        res,
        switches=switches,
        levers=levers,
        levers_off=levers_off,
        notes=notes,
        fpf_arm=arm,
        fpf_components=components,
        fpf_lever_state=lever_state,
        kit_levers=kit_levers,
        withheld=list(names),
    )


def without_request(fn: Callable, *args, **kwargs):
    """Call `fn` with MODEL_OPT_LEVERS_OFF temporarily unset."""
    saved = os.environ.pop(ENV, None)
    try:
        return fn(*args, **kwargs)
    finally:
        if saved is not None:
            os.environ[ENV] = saved


def big_switches(names: Optional[Sequence[str]] = None, environ: Optional[Mapping[str, str]] = None) -> Dict[str, bool]:
    """Return `{name: False}` for each withheld `big` memory optimization.

    Names are not validated here, so callers must run modes.resolve first.
    """
    names = requested(environ) if names is None else list(names)
    return {n[len(BIG_PREFIX) :]: False for n in names if n.startswith(BIG_PREFIX)}
