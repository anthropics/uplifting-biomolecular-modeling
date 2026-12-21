"""Helpers for mode selection and environment setup."""

from __future__ import annotations

import ast
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, MutableMapping, Optional, Sequence

OFF, EXACT, FAST = "off", "exact", "fast"
STANDARD_MODES = (OFF, EXACT, FAST)
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class ModeError(ValueError):
    """Raised for a mode name not in the kit's table."""


class UnsupportedMode(ModeError):
    """Raised for a mode this model lacks, or an unknown one."""


def levers_label(levers) -> str:
    return "+".join(str(x) for x in levers) if levers else "none"


def literal_assignment(path: str, name: str):
    """Return the literal value of top-level `name` in a Python file without importing it."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else ([node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else [])
        )
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            try:
                return ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError) as e:
                raise ValueError(
                    f"{path}: top-level {name} is not a literal ({e}). The file structure has changed."
                ) from None
    raise ValueError(f"{path}: top-level {name} assignment not found. The file structure has changed.")


@dataclass(frozen=True)
class ModeTable:
    modes: tuple
    default: str
    unknown_message: Optional[Callable[[str], str]] = None

    def __post_init__(self):
        modes = tuple(self.modes)
        if len(modes) != len(set(modes)):
            raise ValueError(f"duplicate mode names in {modes}")
        for m in modes:
            if not isinstance(m, str) or not _NAME.match(m):
                raise ValueError(f"mode name {m!r} must match [a-z][a-z0-9_]*")
        if OFF not in modes:
            raise ValueError(f"the mode table {modes} is missing 'off'")
        if self.default not in modes:
            raise ValueError(f"default mode {self.default!r} is not in {modes}")
        object.__setattr__(self, "modes", modes)

    def check(self, name: Optional[str]) -> str:
        if name is None or not str(name).strip():
            return self.default
        m = str(name).strip().lower()
        if m not in self.modes:
            raise ModeError(
                self.unknown_message(name)
                if self.unknown_message
                else f"unknown mode {name!r} (expected {'|'.join(self.modes)})"
            )
        return m

    @property
    def kit_modes(self) -> tuple:
        return tuple(m for m in self.modes if m != OFF)


def mode_argument(cli: Optional[str], environ_value: Optional[str], table: ModeTable) -> str:
    """Return the run's mode: command line, then environment, then default."""
    if cli is not None and str(cli).strip():
        return table.check(cli)
    if environ_value is not None and str(environ_value).strip():
        return table.check(environ_value)
    return table.default


@dataclass
class Resolution:
    """Environment changes that a mode makes, computed without applying them."""

    mode: str
    env: dict = field(default_factory=dict)
    unset: tuple = ()
    pythonpath: tuple = ()
    notes: list = field(default_factory=list)
    refuse: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "env": dict(self.env),
            "unset": list(self.unset),
            "pythonpath": list(self.pythonpath),
            "notes": list(self.notes),
            "refuse": self.refuse,
            "extra": dict(self.extra),
        }


class EnvScript:
    """Python mirror of an activation script, with one method call per shell command."""

    def __init__(self, mode: str):
        self.mode = mode
        self._ops: list = []

    def export(self, name: str, value, *, line=None) -> "EnvScript":
        self._ops.append(("export", name, str(value), line))
        return self

    def default(self, name: str, value, *, keep_empty: bool = False, line=None) -> "EnvScript":
        """Mirror `VAR=${VAR:-value}`, or `${VAR-value}` if `keep_empty`."""
        self._ops.append(("default", name, (str(value), bool(keep_empty)), line))
        return self

    def unset(self, name: str, *, line=None) -> "EnvScript":
        self._ops.append(("unset", name, None, line))
        return self

    def prepend_path(self, name: str, entries: Iterable[str], *, if_set: bool = False, line=None) -> "EnvScript":
        """Mirror `NAME="<entries>:$NAME"`, or `NAME="<entries>${NAME:+:$NAME}"` if `if_set`."""
        self._ops.append(("prepend", name, (tuple(entries), bool(if_set)), line))
        return self

    @property
    def statements(self) -> list:
        return list(self._ops)

    def apply(self, environ: Mapping[str, str]) -> Resolution:
        env: dict = {}
        unset: list = []
        notes: list = []
        pythonpath: tuple = ()

        def current(name):
            if name in env:
                return env[name]
            if name in unset:
                return None
            return environ.get(name)

        for op, name, value, line in self._ops:
            where = f" ({line})" if line else ""
            if op == "export":
                env[name] = value
                if name in unset:
                    unset.remove(name)
            elif op == "default":
                value, keep_empty = value
                pre = current(name)
                if pre or (keep_empty and pre is not None):
                    env[name] = pre
                    notes.append(f"{name} is already set to {pre!r}, keeping it{where}")
                else:
                    env[name] = value
            elif op == "unset":
                env.pop(name, None)
                if name not in unset:
                    unset.append(name)
            elif op == "prepend":
                entries, if_set = value
                pre = current(name) or ""
                head = os.pathsep.join(entries)
                env[name] = head + (os.pathsep + pre if (pre or not if_set) else "")
                if name in unset:
                    unset.remove(name)
        if "PYTHONPATH" in env:
            pythonpath = tuple(e for e in env["PYTHONPATH"].split(os.pathsep) if e)
        return Resolution(mode=self.mode, env=env, unset=tuple(unset), pythonpath=pythonpath, notes=notes)


def install_env(res: Resolution, environ: Optional[MutableMapping[str, str]] = None) -> dict:
    """Apply a resolution to `environ` and return the values it replaced."""
    environ = os.environ if environ is None else environ
    before: dict = {}
    for name in res.unset:
        before[name] = environ.get(name)
        environ.pop(name, None)
    for name, value in res.env.items():
        before.setdefault(name, environ.get(name))
        environ[name] = value
    return before


def source_env_sh(
    path: str,
    preset: Optional[Mapping[str, str]] = None,
    *,
    bash: str = "bash",
    timeout: float = 60,
    args: Sequence[str] = (),
) -> dict:
    """Source a script in a clean subshell and return its environment."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    env.update(preset or {})
    script = 'source "$1"; shift; env -0'
    proc = subprocess.run(
        [bash, "-c", script, "source_env_sh", os.path.abspath(path), *args],
        env=env,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to source {path} (exit code {proc.returncode}): {proc.stderr.decode(errors='replace')[-2000:]}"
        )
    out: dict = {}
    for item in proc.stdout.split(b"\0"):
        if not item:
            continue
        k, _, v = item.decode(errors="replace").partition("=")
        out[k] = v
    for k in ("_", "SHLVL", "PWD", "OLDPWD"):
        out.pop(k, None)
    return out
