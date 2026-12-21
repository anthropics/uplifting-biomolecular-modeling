"""Kernels bundled with opt_core, and an import hook that loads these copies.

Each kernel is a package `<name>/` or module `<name>.py`, described by `META/<name>.json`.

A kit with its own modified copy of a kernel must not call `route()` for that name, or the bundled
copy replaces it.
"""

import filecmp
import glob
import importlib.machinery
import importlib.util
import json
import os
import sys
from typing import Dict, List, Mapping, Optional

from ..gates import Gate

KERNELS_DIR = os.path.dirname(os.path.abspath(__file__))
META_DIR = os.path.join(KERNELS_DIR, "META")


def names() -> List[str]:
    return sorted(f[:-5] for f in os.listdir(META_DIR) if f.endswith(".json"))


def _live_files(name: str, kind: str) -> List[str]:
    if kind == "package":
        root = os.path.join(KERNELS_DIR, name)
        out = []
        for r, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            out.extend(os.path.relpath(os.path.join(r, f), root) for f in files if not f.endswith(".pyc"))
        return sorted(out)
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(KERNELS_DIR, name + ".*")))


def sums(name: str) -> dict:
    path = os.path.join(META_DIR, name + ".json")
    if not os.path.isfile(path):
        raise KeyError(f"kernel {name!r} not found (available: {', '.join(names())})")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    doc["files"] = _live_files(name, doc["kind"])
    return doc


def carried_path(name: str) -> str:
    return os.path.join(KERNELS_DIR, name if sums(name)["kind"] == "package" else name + ".py")


def carried_files() -> List[str]:
    out = []
    for name in names():
        doc = sums(name)
        out.extend(f"{name}/{f}" if doc["kind"] == "package" else f for f in doc["files"])
    return sorted(out)


def _hold(target_root: str, name: str, kind: str) -> Dict[str, List[str]]:
    """Compare files under `target_root` byte for byte with the bundled copy of `name`."""
    core_root = os.path.join(KERNELS_DIR, name) if kind == "package" else KERNELS_DIR
    differing, missing = [], []
    for rel in _live_files(name, kind):
        p = os.path.join(target_root, rel)
        if not os.path.isfile(p):
            missing.append(rel)
        elif not filecmp.cmp(p, os.path.join(core_root, rel), shallow=False):
            differing.append(rel)
    return {"differing": differing, "missing": missing}


def verify_carry(name: str, path: Optional[List[str]] = None) -> List[str]:
    """Return mismatches between the module `import <name>` would load and the bundled copy."""
    kind = sums(name)["kind"]
    where = resolve(name, path)
    if where is None:
        where = carried_path(name)
    root = where if kind == "package" else os.path.dirname(where)
    h = _hold(root, name, kind)
    return [f"{name}/{f}: differs from the bundled copy" for f in h["differing"]] + [
        f"{name}/{f}: missing" for f in h["missing"]
    ]


class RouteFinder:
    """Import finder that loads redirected modules from opt_core's bundled copies."""

    def __init__(self):
        self.routed: Dict[str, str] = {}

    def find_spec(self, fullname, path=None, target=None):
        where = self.routed.get(fullname)
        if where is None:
            return None
        if os.path.isdir(where):
            return importlib.util.spec_from_file_location(
                fullname, os.path.join(where, "__init__.py"), submodule_search_locations=[where]
            )
        return importlib.util.spec_from_file_location(fullname, where)

    def invalidate_caches(self):
        pass


def _finder() -> Optional[RouteFinder]:
    for f in sys.meta_path:
        if isinstance(f, RouteFinder):
            return f
    return None


def routed() -> List[str]:
    f = _finder()
    return sorted(f.routed) if f else []


def route(name: str) -> str:
    """Redirect `import <name>` to the bundled copy and return its path."""
    where = carried_path(name)
    f = _finder()
    if f is None:
        f = RouteFinder()
        sys.meta_path.insert(0, f)
    f.routed[name] = where
    importlib.invalidate_caches()
    return where


def unroute(name: str) -> bool:
    f = _finder()
    if f is None or name not in f.routed:
        return False
    del f.routed[name]
    return True


def resolve(name: str, path: Optional[List[str]] = None) -> Optional[str]:
    """Return where `import <name>` would load from, without importing it."""
    mod = sys.modules.get(name)
    if mod is not None:
        origin = getattr(mod, "__file__", None)
        if not origin:
            return None
        origin = os.path.abspath(origin)
        return os.path.dirname(origin) if os.path.basename(origin) == "__init__.py" else origin
    f = _finder()
    if f is not None and name in f.routed:
        return f.routed[name]
    spec = importlib.machinery.PathFinder.find_spec(name, sys.path if path is None else list(path))
    if spec is None or not spec.origin or spec.origin in ("built-in", "frozen"):
        return None
    origin = os.path.abspath(spec.origin)
    return os.path.dirname(origin) if spec.submodule_search_locations is not None else origin


def exports(name: str, **values) -> Dict[str, str]:
    doc = sums(name)
    env = {}
    for var, spec in sorted(doc.get("exports", {}).items()):
        val = values.get(spec["param"])
        if val is None:
            if spec.get("required"):
                raise ValueError(f"{name}: {var} needs {spec['param']}= ({spec['what']})")
            continue
        env[var] = os.path.abspath(str(val)) if spec.get("path") else str(val)
    return env


def exports_check(name: str, environ: Optional[Mapping[str, str]] = None) -> List[str]:
    environ = os.environ if environ is None else environ
    problems = []
    for var, spec in sorted(sums(name).get("exports", {}).items()):
        val = environ.get(var)
        if not val:
            if spec.get("required"):
                problems.append(f"{var} not exported ({spec['what']})")
            continue
        if spec.get("path") and not os.path.exists(val):
            problems.append(f"{var}={val}: no such file")
    return problems


def route_check(name: str, path: Optional[List[str]] = None, environ: Optional[Mapping[str, str]] = None) -> Gate:
    """Check that a kernel matches the bundled copy and has the environment variables it needs.

    Call this before importing the kernel, which reads them at import time.
    """
    doc = sums(name)
    core = carried_path(name)
    where = resolve(name, path)
    details = {
        "kernel": name,
        "core_copy": core,
        "resolved": where,
        "routed": name in routed(),
        "already_imported": name in sys.modules,
        "runtime_imports": {n: resolve(n, path) for n in doc.get("runtime_imports", [])},
    }
    gate = f"kernel_route:{name}"
    if where is None:
        return Gate(
            name=gate,
            ok=False,
            details=details,
            reason=f"{name} is not importable (call kernels.route({name!r}) to use the bundled copy)",
        )
    root = where if doc["kind"] == "package" else os.path.dirname(where)
    h = _hold(root, name, doc["kind"])
    details.update(h)
    if h["differing"] or h["missing"]:
        return Gate(
            name=gate,
            ok=False,
            details=details,
            reason=(
                f"{name} resolves to {where}, which does not match the bundled version {doc['version']}: differing "
                f"[{', '.join(h['differing'][:6]) or '-'}] missing [{', '.join(h['missing'][:6]) or '-'}]"
            ),
        )
    problems = exports_check(name, environ)
    details["exports"] = problems
    if problems:
        when = "already imported without them" if details["already_imported"] else "export them before the first import"
        return Gate(name=gate, ok=False, details=details, reason=f"{name} exports: {'; '.join(problems)} ({when})")
    return Gate(name=gate, ok=True, details=details)
