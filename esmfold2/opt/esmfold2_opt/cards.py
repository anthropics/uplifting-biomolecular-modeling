"""Declare which GPU architectures each ESMFold2 optimization supports."""

from __future__ import annotations

from typing import Dict

from .registry import LEVERS, STRATEGY

SM_TESTED = ("sm90",)
SM80_TESTED = (
    "fused", "tg", "sg", "eg", "ec", "fc", "pb", "msa", "t3", "t5", "t6", "tx", "t10", "mk", "t11", "t12", "t13", "t14",
    "ls", "rg", "ax", "af", "fz", "m15", "m16", "m17", "mh", "t15", "t15msa", "trimul", "glue", "disto",
    "ro", "kd", "dit", "x2b", "x3", "x6", "x7", "x8", "x10", "x4", "xln",
)
SM_TESTED_BY_FLAG: Dict[str, tuple] = {flag: SM_TESTED + ("sm80",) for flag in SM80_TESTED}
SM90A_ONLY = ("t16",)  # Needs sm_90a instructions such as wgmma and TMA.
SM_EXCLUDE: Dict[str, Dict[str, str]] = {
    "t10": {"sm100": "tmem_528_gt_512"},  # The fused pair-transition kernel needs more tensor memory than sm100 has.
    **{flag: {sm: "sm_90a_code" for sm in ("sm80", "sm100", "sm103")} for flag in SM90A_ONLY},
}
SM_FLOOR: Dict[str, str] = {}


def arch_id(flag: str) -> str:
    return f"LOCAL.esmfold2.{flag}"


def declare() -> Dict[str, object]:
    from opt_core import arch

    return {
        flag: arch.declare(
            arch_id(flag),
            certified=SM_TESTED_BY_FLAG.get(flag, SM_TESTED),
            min_sm=SM_FLOOR.get(flag),
            exclude=SM_EXCLUDE.get(flag),
            note=f"esmfold2 {flag}: registered under {STRATEGY.get(flag, 'LOCAL.unfiled')}",
        )
        for flag in LEVERS
    }


def table(sms=None) -> Dict[str, Dict[str, str]]:
    from opt_core import arch

    declare()
    t = arch.card_table([arch_id(f) for f in LEVERS], sms)
    return {flag: t[arch_id(flag)] for flag in LEVERS}


def words_for(flag: str, sm) -> dict:
    """Return the status fields for optimization `flag` on architecture `sm`."""
    from opt_core import arch

    declare()
    st = arch.lever_state(arch_id(flag), sm)
    fields = dict(st["evidence"])
    if st["state"] == "off":
        fields["card"] = st["reason"]
    return fields
