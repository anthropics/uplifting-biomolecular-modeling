"""Parse ESMFOLD2_OPT_ABLATE, which disables individual optimizations of a mode.

MODEL_OPT_LEVERS_OFF does the same, but may also contain entries meant for opt_core.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .registry import ABLATION_KNOBS, LEVERS

ENV_ABLATE = "ESMFOLD2_OPT_ABLATE"
ENV_LEVERS_OFF = "MODEL_OPT_LEVERS_OFF"
ENV_WORDS = (ENV_ABLATE, ENV_LEVERS_OFF)
# Maps each optimization to the ones it depends on. Disabling an optimization requires disabling its dependents.
DEPENDS: Dict[str, Tuple[str, ...]] = {
    "ls": ("tg",),
    "rg": ("ls", "tg"),
    "kd": ("ro",),
    "dit": ("ro",),
    "glue": ("trimul",),
    "af": ("ax",),
    # confbf16 needs confmem, which upcasts the bf16 pair tensor before row-attention pooling.
    "confbf16": ("confrows", "confmem"),
    "pdeskip": ("confrows",),
    "confmem": ("confrows",),
    "zbf16": ("confrows",),
}


class AblationError(ValueError):
    """Raised for an ablation token that cannot be honored."""


def _split(text) -> List[str]:
    return [t for t in re.split(r"[,\s]+", str(text or "").strip()) if t]


def kit_word(token: str, levers=None) -> bool:
    levers = LEVERS if levers is None else levers
    return token.split("=", 1)[0].split(".", 1)[0] in levers


def env_text(environ=None, levers=None) -> Optional[str]:
    """Return ESMFOLD2_OPT_ABLATE merged with this kit's entries from MODEL_OPT_LEVERS_OFF."""
    environ = os.environ if environ is None else environ
    own = environ.get(ENV_ABLATE)
    alias = [t for t in _split(environ.get(ENV_LEVERS_OFF)) if kit_word(t, levers)]
    if own is None and not alias:
        return None
    return ",".join(dict.fromkeys(_split(own) + alias))


def foreign_words(environ=None, levers=None) -> List[str]:
    """Return the MODEL_OPT_LEVERS_OFF entries that don't belong to this kit."""
    environ = os.environ if environ is None else environ
    return [t for t in _split(environ.get(ENV_LEVERS_OFF)) if not kit_word(t, levers)]


COMPILE_WORD = "compile"  # Accepted in MODEL_OPT_LEVERS_OFF and ignored, since this kit does not use torch.compile.


def foreign_note(environ=None, levers=None) -> Optional[str]:
    words = foreign_words(environ, levers)
    if not words:
        return None
    parts = []
    if COMPILE_WORD in words:
        parts.append(
            f"{ENV_LEVERS_OFF}={COMPILE_WORD} has no effect: neither ESMFold2 nor this kit uses "
            "torch.compile (compile=n/a)"
        )
    rest = [w for w in words if w != COMPILE_WORD]
    if rest:
        parts.append(
            f"{ENV_LEVERS_OFF} entries not recognized by this kit are left to the opt_core kernel "
            f"packages: {','.join(rest)}"
        )
    return "; ".join(parts)


@dataclass(frozen=True)
class Ablation:
    tokens: Tuple[str, ...] = ()
    levers: Tuple[str, ...] = ()
    knobs: Dict[str, str] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return bool(self.tokens)

    def word(self) -> str:
        return ("ablate=" + ",".join(self.tokens)) if self.tokens else ""


def tokens_of(text) -> Tuple[str, ...]:
    if text is None:
        return ()
    s = str(text).strip()
    if not s or s.lower() in ("none", "off", "0"):
        return ()
    return tuple(t for t in s.replace(" ", ",").split(",") if t)


def parse(text, mode_set: Iterable[str], mode: str = "?") -> Ablation:
    """Check ablation tokens against the mode's optimizations and return an Ablation."""
    toks = tokens_of(text)
    if not toks:
        return Ablation()
    in_set = list(mode_set)
    levers, knobs = [], {}
    for tok in toks:
        if "=" in tok:
            key, _, value = tok.partition("=")
            if key not in ABLATION_KNOBS:
                raise AblationError(
                    f"{ENV_ABLATE}: unknown option {key!r} in {tok!r}, expected one of "
                    f"{', '.join(sorted(ABLATION_KNOBS))}"
                )
            if value not in ABLATION_KNOBS[key]:
                raise AblationError(
                    f"{ENV_ABLATE}: invalid {key} value {value!r}, expected one of {', '.join(ABLATION_KNOBS[key])}"
                )
            lever = key.split(".", 1)[0]
            if lever not in in_set:
                raise AblationError(
                    f"{ENV_ABLATE}: option {key} requires optimization {lever!r}, which is not used in {mode} mode "
                    f"(available: {','.join(in_set)})"
                )
            if key in knobs and knobs[key] != value:
                raise AblationError(f"{ENV_ABLATE}: conflicting values for option {key} ({knobs[key]} and {value})")
            knobs[key] = value
            continue
        if "." in tok:
            raise AblationError(f"{ENV_ABLATE}: missing value in {tok!r}, expected <optimization>.<option>=<value>")
        if tok not in LEVERS:
            raise AblationError(f"{ENV_ABLATE}: unknown optimization {tok!r} (known: {', '.join(sorted(LEVERS))})")
        if tok not in in_set:
            raise AblationError(
                f"{ENV_ABLATE}: optimization {tok!r} is not part of mode {mode} "
                f"({','.join(in_set)}), nothing to disable"
            )
        if tok == "fused":
            raise AblationError(
                f"{ENV_ABLATE}: 'fused' is the base of every kit mode and cannot be disabled (use --mode off "
                "--backend to run the original backends)"
            )
        if tok not in levers:
            levers.append(tok)
    for k in knobs:
        lever = k.split(".", 1)[0]
        if lever in levers:
            raise AblationError(f"{ENV_ABLATE}: cannot both set option {k} and disable optimization {lever!r}")
    remaining = [n for n in in_set if n not in levers]
    for dep, bases in DEPENDS.items():
        if dep in remaining:
            missing = [b for b in bases if b in levers]
            if missing:
                raise AblationError(
                    f"{ENV_ABLATE}: optimization {dep!r} depends on {', '.join(missing)}. Disable {dep!r} as well (it "
                    f"is only installed together with {', '.join(bases)})"
                )
    return Ablation(tokens=toks, levers=tuple(levers), knobs=dict(knobs))
