"""Import hook that loads the kit's replacement files under upstream module names.

`__file__` stays the installed path so package resources resolve, while code is read from the kit file.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from typing import Dict, List, Optional

from . import modes, stack


class OverlayError(RuntimeError):
    """Raised when the module overlay cannot be installed."""


def module_name(package: str, relpath: str) -> str:
    return package + "." + relpath[:-3].replace("/", ".")


def overlay_dir() -> str:
    return os.path.join(stack.kit_dir(stack.KIT_ADDON), "fast")


def plan(files: Optional[Dict[str, dict]] = None, mode: Optional[str] = "exact") -> Dict[str, dict]:
    """Map module names to the kit files that replace them in `mode`."""
    files = files if files is not None else stack.installed_files()
    out: Dict[str, dict] = {}
    if modes.is_kit_mode(mode):
        for key, (pkg, rel) in stack.TOUCHED.items():
            if key in stack.NEVER_REPLACED:
                continue
            if files[key]["state"] == "package-absent":
                continue
            installed = files[key].get("path") or os.path.join(stack.package_root(pkg) or pkg, rel)
            path = os.path.join(overlay_dir(), key)
            out[module_name(pkg, rel)] = {
                "file": key,
                "path": path,
                "installed": installed,
                "sha256": stack.sha256_file(path),
            }
    return out


def missing(modules: Dict[str, dict]) -> List[str]:
    bad = []
    for name, ent in modules.items():
        if stack.sha256_file(ent["path"]) is None:
            bad.append(f"{ent['file']}: missing at {ent['path']}")
    return bad


class _Loader(importlib.machinery.SourceFileLoader):
    """Source loader that writes no bytecode."""

    def exec_module(self, module):
        from . import script_patches

        super().exec_module(module)
        script_patches.remember(module)

    def set_data(self, path, data, *args, **kwargs):
        return None


class OverlayFinder:
    def __init__(self, modules: Dict[str, dict]):
        self.modules = dict(modules)
        self.served: Dict[str, str] = {}

    def find_spec(self, fullname, path=None, target=None):
        ent = self.modules.get(fullname)
        if ent is None:
            return None
        loader = _Loader(fullname, ent["path"])
        spec = importlib.util.spec_from_file_location(fullname, ent.get("installed") or ent["path"], loader=loader)
        self.served[fullname] = ent["path"]
        return spec

    def invalidate_caches(self):
        return None


_FINDER: Optional[OverlayFinder] = None


def installed() -> Optional[OverlayFinder]:
    return _FINDER


def install(modules: Dict[str, dict]) -> OverlayFinder:
    """Put the overlay finder at the front of `sys.meta_path`.

    Call before any of `modules` is imported.
    """
    global _FINDER
    if _FINDER is not None:
        if set(_FINDER.modules) != set(modules):
            raise OverlayError(
                f"caliby_opt already replaces {sorted(_FINDER.modules)}. Restart Python to replace {sorted(modules)}."
            )
        return _FINDER
    loaded = [m for m in modules if m in sys.modules]
    if loaded:
        raise OverlayError(
            f'{loaded[0]} is already imported, so it is too late to set the mode. Call caliby_opt.enable() before '
            f'importing caliby, chroma or protpardelle. If you use {stack.ENV_MODE} instead, import caliby first.'
        )
    bad = missing(modules)
    if bad:
        raise OverlayError(
            f"This copy of caliby_opt is incomplete ({'; '.join(bad)}). Restore the missing "
            "files, or download it again."
        )
    _FINDER = OverlayFinder(modules)
    sys.meta_path.insert(0, _FINDER)
    importlib.invalidate_caches()
    return _FINDER


def uninstall() -> bool:
    global _FINDER
    if _FINDER is None:
        return False
    try:
        sys.meta_path.remove(_FINDER)
    except ValueError:
        pass
    _FINDER = None
    return True


def source_of(mod) -> Optional[str]:
    spec = getattr(mod, "__spec__", None)
    loader = getattr(spec, "loader", None) if spec is not None else None
    if isinstance(loader, _Loader):
        return loader.path
    return getattr(mod, "__file__", None)


def loaded(modules: Optional[Dict[str, dict]] = None) -> Dict[str, dict]:
    modules = modules if modules is not None else (_FINDER.modules if _FINDER is not None else {})
    out = {}
    for name, ent in modules.items():
        mod = sys.modules.get(name)
        if mod is None:
            continue
        src = source_of(mod)
        ok = bool(src) and os.path.realpath(src) == os.path.realpath(ent["path"])
        out[name] = {"expected": ent["path"], "source": src, "file": getattr(mod, "__file__", None), "ok": ok}
    return out


def foreign_lever_modules(exclude=()) -> List[str]:
    roots = {p: stack.package_root(p) for p in ("caliby", "chroma", "protpardelle")}
    out = []
    for key, (pkg, rel) in stack.TOUCHED.items():
        name = module_name(pkg, rel)
        if name in exclude:
            continue
        mod = sys.modules.get(name)
        if mod is None:
            continue
        f, root = source_of(mod), roots.get(pkg)
        if not f or not root or not os.path.realpath(f).startswith(os.path.realpath(root) + os.sep):
            out.append(name)
    return out


def exit_state(mode: Optional[str]) -> str:
    """Return "exact" or "stock" when the loaded modules match `mode`, else "mixed"."""
    if modes.is_kit_mode(mode):
        if _FINDER is None:
            return "mixed"
        got = loaded()
        return "exact" if all(v["ok"] for v in got.values()) else "mixed"
    if _FINDER is not None:
        return "mixed"
    return "mixed" if foreign_lever_modules() else "stock"
