"""Track which GPU architectures each optimization supports, and detect the GPU.

An sm class is a CUDA compute capability written as `sm<major><minor>`. GPUs are identified by
compute capability, not by name.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from . import modes, report

__all__ = [
    "SM_CLASSES", "CARD_SM", "Support", "Verdict", "ArchRefused", "sm_of", "sm_key", "declare", "declared", "supports",
    "lever_state", "require", "card_table", "card_line", "current_sm", "device_memory",
    "REASON_UNSUPPORTED",
]

SM_CLASSES = {  # Architecture and GPU names for each sm class.
    "sm80": {"arch": "ampere", "cards": ("A100",)},
    "sm90": {"arch": "hopper", "cards": ("H100", "H200")},
    "sm100": {"arch": "blackwell", "cards": ("B200",)},
    "sm103": {"arch": "blackwell_ultra", "cards": ("B300",)},
}
CARD_SM = {card: sm for sm, row in SM_CLASSES.items() for card in row["cards"]}
REASON_UNSUPPORTED = "unsupported_card"


def sm_of(x) -> Optional[str]:
    """Return `sm<major><minor>` from a capability string, tuple, dict or device properties."""
    if x is None:
        return None
    if isinstance(x, Mapping):
        return sm_of(x.get("sm") or x.get("cc"))
    if isinstance(x, (tuple, list)) and len(x) == 2:
        return "sm%d%d" % (int(x[0]), int(x[1]))
    if hasattr(x, "major") and hasattr(x, "minor"):
        return "sm%d%d" % (int(x.major), int(x.minor))
    if hasattr(x, "compute_capability"):
        return sm_of(getattr(x, "compute_capability"))
    s = str(x).strip().lower().replace("_", "")
    if s.startswith("sm"):
        digits = "".join(c for c in s[2:] if c.isdigit())
        return ("sm" + digits) if len(digits) >= 2 else None
    if "." in s:
        major, _, minor = s.partition(".")
        if major.isdigit() and minor[:1].isdigit():
            return "sm%d%d" % (int(major), int(minor[0]))
    return None


def sm_key(sm: str) -> Tuple[int, int]:
    """Return (major, minor) of an sm class for sorting."""
    s = sm_of(sm)
    if s is None:
        raise ValueError("sm_key: %r is not an sm class" % (sm,))
    digits = s[2:]
    return int(digits[:-1]), int(digits[-1])


@dataclass(frozen=True)
class Support:
    lever: str
    certified: Tuple[str, ...] = ()
    min_sm: Optional[str] = None
    exclude: Tuple[Tuple[str, str], ...] = ()
    note: Optional[str] = None

    def excluded(self) -> Dict[str, str]:
        return dict(self.exclude)


@dataclass(frozen=True)
class Verdict:
    ok: bool
    word: str
    sm: Optional[str]
    certified: bool = False


class ArchRefused(modes.ModeError):
    """Raised when a mode's required optimization cannot run on this GPU."""

    cannot_run = True


_REGISTRY: Dict[str, Support] = {}


def _word_ok(word: str) -> str:
    w = str(word)
    if not w or any(c.isspace() for c in w) or "=" in w:
        raise ValueError("arch: reason %r must be a single token without spaces or '='" % (word,))
    return w


def declare(
    lever: str,
    *,
    certified: Iterable = (),
    min_sm: Optional[str] = None,
    exclude: Optional[Mapping] = None,
    note: Optional[str] = None,
    replace: bool = False,
) -> Support:
    """Declare the sm classes `lever` is tested on, its minimum sm class, and exclusions.

    Redeclaring with different content raises ValueError unless `replace` is set.
    """
    lever = str(lever)
    if not lever or any(c.isspace() for c in lever):
        raise ValueError("arch.declare: optimization id %r must be a single token without spaces" % (lever,))
    cert = []
    for c in certified:
        s = sm_of(c)
        if s is None:
            raise ValueError("arch.declare(%s): certified entry %r is not an sm class" % (lever, c))
        cert.append(s)
    floor = None
    if min_sm is not None:
        floor = sm_of(min_sm)
        if floor is None:
            raise ValueError("arch.declare(%s): min_sm %r is not an sm class" % (lever, min_sm))
    excl = []
    for k, v in dict(exclude or {}).items():
        s = sm_of(k)
        if s is None:
            raise ValueError("arch.declare(%s): excluded entry %r is not an sm class" % (lever, k))
        excl.append((s, _word_ok(v)))
    for s in cert:
        if floor is not None and sm_key(s) < sm_key(floor):
            raise ValueError("arch.declare(%s): certified class %s is below min_sm %s" % (lever, s, floor))
        if s in dict(excl):
            raise ValueError("arch.declare(%s): class %s is both certified and excluded" % (lever, s))
    sup = Support(
        lever=lever,
        certified=tuple(sorted(set(cert), key=sm_key)),
        min_sm=floor,
        exclude=tuple(sorted(excl, key=lambda kv: sm_key(kv[0]))),
        note=note,
    )
    have = _REGISTRY.get(lever)
    if have is not None and have != sup and not replace:
        raise ValueError(
            "arch.declare(%s): already declared with different content (%r). Pass replace=True to redeclare it."
            % (lever, have)
        )
    _REGISTRY[lever] = sup
    return sup


def declared(lever: Optional[str] = None):
    if lever is None:
        return dict(_REGISTRY)
    return _REGISTRY.get(str(lever))


def _forget(lever: str) -> None:
    _REGISTRY.pop(str(lever), None)


def supports(lever: str, sm) -> Verdict:
    """Return whether `lever` can run on `sm`, with a status string."""
    s = sm_of(sm)
    sup = _REGISTRY.get(str(lever))
    if s is None:
        return Verdict(ok=False, word="no_gpu", sm=None)
    if sup is None:
        return Verdict(ok=True, word="undeclared", sm=s)
    excl = sup.excluded()
    if s in excl:
        return Verdict(ok=False, word="unsupported:" + excl[s], sm=s)
    if sup.min_sm is not None and sm_key(s) < sm_key(sup.min_sm):
        return Verdict(ok=False, word="unsupported:below_" + sup.min_sm, sm=s)
    if s in sup.certified:
        return Verdict(ok=True, word="supported", sm=s, certified=True)
    return Verdict(ok=True, word="uncertified", sm=s)


def lever_state(lever: str, sm, *, strict: bool = False) -> dict:
    """Return report fields for `lever` on `sm`.

    An untested architecture is flagged but does not by itself disable the optimization.
    """
    del strict
    v = supports(lever, sm)
    tag = v.sm or "none"
    if v.word == "supported":
        return {"state": "on", "reason": None, "evidence": {"sm": tag}, "verdict": v, "words": []}
    if v.ok:
        cs = v.word + (":" + tag if v.word == "uncertified" else "")
        return {
            "state": "on",
            "reason": None,
            "evidence": {"sm": tag, "card_support": cs},
            "verdict": v,
            "words": ["card_support=" + cs],
        }
    word = v.word.split(":", 1)[1] if v.word.startswith("unsupported:") else v.word
    return {
        "state": "off",
        "reason": REASON_UNSUPPORTED + ":" + tag,
        "evidence": {"card_reason": word},
        "verdict": v,
        "words": [],
    }


def require(lever: str, sm, *, mode: str, strict: bool = False) -> Verdict:
    """Raise ArchRefused if `lever` cannot run on `sm`."""
    st = lever_state(lever, sm, strict=strict)
    if st["state"] == "on":
        return st["verdict"]
    v = st["verdict"]
    raise ArchRefused(
        "mode %r requires optimization %r, which cannot run on this GPU (%s: %s)"
        % (mode, str(lever), v.sm or "compute capability not detected", v.word)
    )


def card_table(levers: Optional[Iterable[str]] = None, sms: Optional[Sequence] = None) -> Dict[str, Dict[str, str]]:
    classes = [sm_of(s) for s in (sms if sms is not None else sorted(SM_CLASSES, key=sm_key))]
    names = list(levers) if levers is not None else sorted(_REGISTRY)
    return {name: {s: supports(name, s).word for s in classes} for name in names}


def current_sm(index: int = 0, *, probe: Optional[Mapping] = None) -> Tuple[Optional[str], dict]:
    """Return `(sm, probe)` for GPU `index`, without importing torch."""
    from . import gates

    if probe is None:
        torch = sys.modules.get("torch")
        if torch is not None and getattr(getattr(torch, "cuda", None), "is_available", lambda: False)():
            probe = gates.torch_gpu_probe(index)
        else:
            probe = gates.nvidia_smi_probe(index=index)
    return sm_of(probe), dict(probe)


def device_memory(index: int = 0) -> dict:
    """Return total and free bytes of GPU `index`, where known."""
    torch = sys.modules.get("torch")
    if torch is not None and getattr(getattr(torch, "cuda", None), "is_available", lambda: False)():
        free, total = torch.cuda.mem_get_info(index)
        return {"total_bytes": int(total), "free_bytes": int(free), "source": "torch"}
    from . import gates

    p = gates.nvidia_smi_probe(index=index)
    mib = p.get("memory_mib")
    return {
        "total_bytes": (int(mib) * 1024 * 1024) if mib is not None else None,
        "free_bytes": None,
        "source": p.get("probe"),
    }


def card_line(
    tag: str, name: str, sm, *, impl: str, origin: str, strategy: Optional[str] = None, strict: bool = False, **fields
) -> str:
    """Return the report line for optimization `name` on `sm`."""
    key = name if (declared(name) is not None or strategy is None) else strategy
    st = lever_state(key, sm, strict=strict)
    ev = dict(st["evidence"])
    ev.update(fields)
    return report.lever_line(
        tag, name, st["state"], reason=st["reason"], impl=impl, origin=origin, strategy=strategy, **ev
    )
