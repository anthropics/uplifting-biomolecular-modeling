"""Registry of memory optimizations for the `big` mode, and how a kit selects them."""

from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

BIG = "big"
FAMILIES = ("offload", "chunk", "ckpt", "allocator", "jax", "kernel", "setting")
SCOPES = ("unit", "process")
EXACT_LABELS = ("bitwise", "band", "measured")
FRAMEWORKS = ("torch", "jax")
# Optimization modules, in import order.
LEVER_MODULES = ("allocator", "offload", "chunk", "ckpt", "sample_loop", "jax_mem")
OPT_OUT = "--allow-partial"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")  # Valid optimization and setting names.
_NAME = NAME_RE


class RegistryError(ValueError):
    """Raised when an optimization or setting is declared or used incorrectly."""


@dataclass(frozen=True)
class Pending:
    """Result of a deferred check that cannot be evaluated yet, e.g. before CUDA initializes."""

    reason: str


@dataclass(frozen=True)
class Refusal:
    lever: str
    precondition: str
    reason: str
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "lever": self.lever,
            "precondition": self.precondition,
            "reason": self.reason,
            "details": dict(self.details),
        }

    def __str__(self) -> str:
        return f"{self.lever}: {self.precondition}: {self.reason}"


class RefusalError(Exception):
    """Raise inside `applies` or `apply` to reject the optimization."""

    def __init__(self, refusal: Refusal):
        super().__init__(str(refusal))
        self.refusal = refusal


def refuse(lever: str, precondition: str, reason: str, **details) -> Refusal:
    return Refusal(lever=lever, precondition=precondition, reason=reason, details=dict(details))


def refusal_from(exc: BaseException, lever: str) -> Refusal:
    """Convert an exception into a rejection for `lever`."""
    name = getattr(exc, "name", None) or getattr(exc, "kind", None) or type(exc).__name__
    details = getattr(exc, "details", None)
    return Refusal(
        lever=lever,
        precondition=str(name),
        reason=str(exc),
        details=dict(details) if isinstance(details, Mapping) else {},
    )


@dataclass
class Applied:
    """Record of what an applied optimization did, including its settings and undo callback."""

    lever: str
    settings: dict = field(default_factory=dict)
    sites: tuple = ()
    exact: Optional[str] = None
    exact_reason: Optional[str] = None
    notes: list = field(default_factory=list)
    undo: Optional[Callable[[], None]] = None
    declared_exact: Optional[str] = None
    scope: str = "unit"
    detail: dict = field(default_factory=dict)
    # Deferred check returning None if the optimization is in effect, a reason string if not, or Pending.
    verify: Optional[Callable[[], object]] = None
    verified: Optional[dict] = None
    narrowed_by: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "lever": self.lever,
            "settings": dict(self.settings),
            "sites": list(self.sites),
            "exact": self.exact,
            "exact_reason": self.exact_reason,
            "declared_exact": self.declared_exact,
            "scope": self.scope,
            "notes": list(self.notes),
            "undoable": self.undo is not None,
            "detail": dict(self.detail),
            "verified": dict(self.verified) if self.verified is not None else None,
            "narrowed_by": self.narrowed_by,
        }


@dataclass(frozen=True)
class Lever:
    """Declaration of one memory optimization."""

    name: str
    family: str
    exact: str
    exact_reason: str
    applies: Callable[["Ctx"], Optional[Refusal]]
    apply: Callable[["Ctx"], Applied]
    description: str = ""
    preconditions: tuple = ()
    settings: tuple = ()
    frameworks: tuple = ("torch",)
    module: str = ""
    scope: str = "unit"
    strategy: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not _NAME.match(self.name):
            raise RegistryError(f"optimization name {self.name!r} must match [a-z][a-z0-9_]*")
        if self.family not in FAMILIES:
            raise RegistryError(f"optimization {self.name}: family {self.family!r} is not one of {FAMILIES}")
        if self.exact not in EXACT_LABELS:
            raise RegistryError(
                f"optimization {self.name}: invalid exactness label {self.exact!r}, expected one of {EXACT_LABELS}"
            )
        if not self.exact_reason or not str(self.exact_reason).strip():
            raise RegistryError(f"optimization {self.name}: exact_reason must not be empty")
        if not callable(self.applies) or not callable(self.apply):
            raise RegistryError(f"optimization {self.name}: applies and apply must be callables")
        for s in self.settings:
            if not _NAME.match(str(s)):
                raise RegistryError(f"optimization {self.name}: setting name {s!r} is not [a-z][a-z0-9_]*")
        for fw in self.frameworks:
            if fw not in FRAMEWORKS:
                raise RegistryError(f"optimization {self.name}: framework {fw!r} is not one of {FRAMEWORKS}")
        if self.scope not in SCOPES:
            raise RegistryError(f"optimization {self.name}: scope {self.scope!r} is not one of {SCOPES}")
        if self.strategy is not None and (
            not str(self.strategy).strip() or any(c.isspace() for c in str(self.strategy))
        ):
            raise RegistryError(
                f"optimization {self.name}: strategy {self.strategy!r} must be a single id without spaces"
            )
        object.__setattr__(self, "preconditions", tuple(str(p) for p in self.preconditions))
        object.__setattr__(self, "settings", tuple(str(s) for s in self.settings))
        object.__setattr__(self, "frameworks", tuple(self.frameworks))

    def describe(self) -> str:
        return f"{self.name} [{self.family}; {self.exact}] {self.description or self.exact_reason}"

    def as_dict(self) -> dict:
        return {"name": self.name, "family": self.family, "exact": self.exact, "exact_reason": self.exact_reason,
                "description": self.description, "preconditions": list(self.preconditions), "settings": list(self.settings),
                "frameworks": list(self.frameworks), "module": self.module, "scope": self.scope}


LEVERS: dict = {}


def register(
    name: str,
    *,
    family: str,
    exact: str,
    exact_reason: str,
    applies: Callable,
    description: str = "",
    preconditions: Iterable[str] = (),
    settings: Iterable[str] = (),
    frameworks: Iterable[str] = ("torch",),
    scope: str = "unit",
    strategy: Optional[str] = None,
    replace: bool = False,
) -> Callable:
    """Register an `apply(ctx) -> Applied` function as a memory optimization."""

    def deco(fn: Callable) -> Callable:
        lever = Lever(
            name=name,
            family=family,
            exact=exact,
            exact_reason=exact_reason,
            applies=applies,
            apply=fn,
            description=description,
            preconditions=tuple(preconditions),
            settings=tuple(settings),
            frameworks=tuple(frameworks),
            module=getattr(fn, "__module__", ""),
            scope=scope,
            strategy=strategy,
        )
        if name in LEVERS and not replace:
            raise RegistryError(f"optimization {name!r} is registered twice ({LEVERS[name].module} and {lever.module})")
        LEVERS[name] = lever
        fn.lever = lever  # type: ignore[attr-defined]
        return fn

    return deco


def unregister(name: str) -> Optional[Lever]:
    return LEVERS.pop(name, None)


def get(name: str) -> Lever:
    if name not in LEVERS:
        raise KeyError(f"unknown optimization {name!r} (registered: {', '.join(LEVERS) or 'none'})")
    return LEVERS[name]


def names(family: Optional[str] = None) -> tuple:
    return tuple(n for n, lv in LEVERS.items() if family is None or lv.family == family)


def table() -> list:
    return [lv.as_dict() for lv in LEVERS.values()]


_DISCOVERED: dict = {}


def discover(modules: Iterable[str] = LEVER_MODULES, package: str = __package__) -> dict:
    """Import the optimization modules so that their optimizations are registered.

    Missing modules are reported as absent, and modules missing a dependency as broken.
    """
    loaded, absent, broken = [], [], {}
    for m in modules:
        full = f"{package}.{m}"
        if full in _DISCOVERED:
            v = _DISCOVERED[full]
            if v is True:
                loaded.append(m)
            elif v is False:
                absent.append(m)
            else:
                broken[m] = v
            continue
        try:
            importlib.import_module(full)
        except ModuleNotFoundError as e:
            if e.name == full:
                _DISCOVERED[full] = False
                absent.append(m)
            else:
                _DISCOVERED[full] = f"{type(e).__name__}: {e}"
                broken[m] = _DISCOVERED[full]
        else:
            _DISCOVERED[full] = True
            loaded.append(m)
    return {"loaded": loaded, "absent": absent, "broken": broken}


class HookMissing(RefusalError):
    """Raised when an optimization needs a hook that the kit did not provide."""


def framework(name: str, lever: str):
    """Import torch or jax lazily, raising `RefusalError` if the import fails."""
    if name not in FRAMEWORKS:
        raise RegistryError(f"framework {name!r} is not one of {FRAMEWORKS}")
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise RefusalError(
            refuse(lever, name, f"failed to import {name} ({e}), which this optimization requires", error=str(e))
        ) from None


@dataclass
class Ctx:
    """Context that a kit passes to its optimizations, including hooks and settings."""

    prefix: str
    tag: str
    framework: str = "torch"
    hooks: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    environ: Mapping = field(default_factory=lambda: os.environ)
    graphs: bool = False
    opt_out: str = OPT_OUT
    extra: dict = field(default_factory=dict)
    record: object = None

    def __post_init__(self):
        if not isinstance(self.prefix, str) or not re.match(r"^[A-Z][A-Z0-9_]*$", self.prefix):
            raise ValueError(f"ctx.prefix {self.prefix!r} must match [A-Z][A-Z0-9_]* (the kit's variable prefix)")
        if self.framework not in FRAMEWORKS:
            raise ValueError(f"ctx.framework {self.framework!r} is not one of {FRAMEWORKS}")

    def hook(self, lever: str, key: str, default=None):
        return (self.hooks.get(lever) or {}).get(key, default)

    def require(self, lever: str, *keys: str) -> dict:
        got = self.hooks.get(lever) or {}
        for k in keys:
            if k not in got or got[k] is None:
                raise HookMissing(
                    refuse(
                        lever,
                        f"hooks.{k}",
                        f"no {k!r} hook was given for optimization {lever!r} in ctx.hooks",
                        hooks_given=sorted(got),
                    )
                )
        return {k: got[k] for k in keys}

    def setting(self, lever: str, key: str, default=None, *, cast: Optional[Callable] = None):
        """Return a setting's value, or `default` if unset.

        `cast` converts string values from `ctx.settings`, not `default`.
        """
        lv = LEVERS.get(lever)
        if lv is not None and key not in lv.settings:
            raise RegistryError(
                f"optimization {lever} has no setting {key!r} (declared: {', '.join(lv.settings) or 'none'})"
            )
        given = self.settings.get(lever) or {}
        if key in given:
            value, source = given[key], "ctx.settings"
            if cast is not None and isinstance(value, str):
                raw = value
                try:
                    value = cast(raw.strip())
                except Exception as e:  # noqa: BLE001
                    raise RefusalError(
                        refuse(
                            lever,
                            setting_word(lever, key),
                            f"{setting_ref(lever, key)}={raw!r} is not a valid {key} ({e})",
                        )
                    ) from None
        else:
            value, source = default, "default"
        rec = self.record
        if rec is not None and hasattr(rec, "note_setting"):
            rec.note_setting(lever, key, value, source)
        return value


def setting_ref(lever: str, key: str) -> str:
    return f"ctx.settings[{lever!r}][{key!r}]"


def setting_word(lever: str, key: str) -> str:
    return f"settings.{lever}.{key}"


def off_ref(lever: str) -> str:
    return f"switches={{{lever!r}: False}}"


@dataclass
class Selection:
    line: tuple
    levers: tuple
    off_by_flag: tuple = ()
    on_by_flag: tuple = ()
    flags: dict = field(default_factory=dict)
    refusals: list = field(default_factory=list)
    allow_partial: bool = False

    def as_dict(self) -> dict:
        return {
            "line": list(self.line),
            "levers": list(self.levers),
            "off_by_flag": list(self.off_by_flag),
            "on_by_flag": list(self.on_by_flag),
            "flags": dict(self.flags),
            "refusals": [r.as_dict() for r in self.refusals],
            "allow_partial": self.allow_partial,
        }


_ON, _OFF = (True, 1, "1", "on"), (False, 0, "0", "off")


def switch_value(raw) -> Optional[bool]:
    v = raw.strip().lower() if isinstance(raw, str) else raw
    if any(v is x or (v == x and type(v) is type(x)) for x in _ON):
        return True
    if any(v is x or (v == x and type(v) is type(x)) for x in _OFF):
        return False
    return None


def selection(
    line: Sequence[str], *, switches: Optional[Mapping[str, Any]] = None, allow_partial: bool = False
) -> Selection:
    """Resolve a kit's `big` optimization list against its on/off switches."""
    line = tuple(str(x) for x in line)
    if len(line) != len(set(line)):
        raise RegistryError(f"big mode lists an optimization more than once: {line}")
    flags: dict = {}
    refusals: list = []
    off, on = [], []
    for name, raw in (switches or {}).items():
        lever = str(name)
        value = switch_value(raw)
        flags[lever] = raw if value is None else value
        known = lever in LEVERS or lever in line
        if value is None:
            refusals.append(
                refuse(
                    lever if known else "big",
                    f"switch.{lever}",
                    f"switch {lever}={raw!r}: expected on (True/1) or off (False/0)",
                )
            )
            continue
        if known:
            if not value:
                if lever in line:
                    off.append(lever)
            elif lever not in LEVERS:
                refusals.append(
                    refuse(
                        lever,
                        "registry",
                        f"switch {lever}=on: optimization {lever!r} is not registered (registered: "
                        f"{', '.join(LEVERS) or 'none'})",
                    )
                )
            elif lever not in line:
                on.append(lever)
            continue
        refusals.append(
            refuse(
                "big",
                f"switch.{lever}",
                f"switch {lever!r} does not match any known optimization (registered: {', '.join(LEVERS) or 'none'})",
            )
        )
    for lever in line:
        if lever not in LEVERS and lever not in off:
            refusals.append(
                refuse(
                    lever,
                    "registry",
                    f"optimization {lever!r} is not registered (module not installed or name misspelled; registered: "
                    f"{', '.join(LEVERS) or 'none'})",
                )
            )
    levers = tuple(x for x in line if x not in off) + tuple(on)
    return Selection(
        line=line,
        levers=levers,
        off_by_flag=tuple(off),
        on_by_flag=tuple(on),
        flags=flags,
        refusals=refusals,
        allow_partial=bool(allow_partial),
    )
