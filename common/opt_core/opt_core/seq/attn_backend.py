"""Check that the installed attention backend matches the one a kit was tested with.

Reads only package metadata and import specs, so it can run before torch is imported.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional

from ..gates import Gate, dist_version
from ..report import kv

GATE_NAME = "attn_backend"


def module_present(name: str) -> bool:
    """Return whether a module resolves on the import path, without importing it.

    Submodules are resolved with PathFinder because find_spec on a dotted name imports the parent.
    """
    parts = name.split(".")
    try:
        spec = importlib.util.find_spec(parts[0])
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    for part in parts[1:]:
        locations = spec.submodule_search_locations
        if not locations:
            return False
        spec = importlib.machinery.PathFinder.find_spec(part, list(locations))
        if spec is None:
            return False
    return True


@dataclass(frozen=True)
class BackendPin:
    """Attention backend that a kit requires."""

    engine_tag: str
    backend: str
    versions: Mapping[str, Optional[str]] = field(default_factory=dict)
    modules: tuple = ()
    forbidden: tuple = ()
    arch: frozenset = frozenset()

    def found_versions(self) -> dict:
        return {d: dist_version(d) for d in list(self.versions) + list(self.forbidden)}

    def probe(self, gpu: Optional[Mapping] = None, found: Optional[Mapping[str, Optional[str]]] = None) -> Gate:
        """Check packages, modules and GPU architecture, listing every problem found."""
        found = dict(found) if found is not None else self.found_versions()
        sm = _sm_of(gpu)
        details = {
            "backend": self.backend,
            "versions": dict(self.versions),
            "found": dict(found),
            "version_ok": {},
            "modules": {},
            "forbidden": {},
            "arch": sorted(self.arch),
            "sm": sm,
        }
        problems = []
        for dist, want in self.versions.items():
            have = found.get(dist)
            details["version_ok"][dist] = have is not None and (want is None or have == want)
            if have is None:
                problems.append(
                    f"{dist} not installed (the {self.backend} backend requires {dist}{'==' + want if want else ''})"
                )
            elif want is not None and have != want:
                problems.append(f"{dist}=={have} is installed, expected {dist}=={want}")
        for dist in self.forbidden:
            have = found.get(dist)
            details["forbidden"][dist] = have
            if have is not None:
                problems.append(
                    f"{dist}=={have} is installed and changes the attention implementation (expected "
                    "an environment without it)"
                )
        for mod in self.modules:
            ok = module_present(mod)
            details["modules"][mod] = ok
            if not ok:
                problems.append(f"module {mod} not importable")
        if self.arch:
            if sm is None:
                problems.append(
                    f"unable to detect the GPU architecture (the {self.backend} backend is supported on "
                    f"{','.join(sorted(self.arch))})"
                )
            elif sm not in self.arch:
                problems.append(
                    f"GPU architecture {sm} is not supported with the {self.backend} backend (supported: "
                    f"{','.join(sorted(self.arch))})"
                )
        details["problems"] = list(problems)
        if problems:
            return Gate(
                name=GATE_NAME,
                ok=False,
                reason="attention backend check failed: " + "; ".join(problems),
                details=details,
            )
        return Gate(name=GATE_NAME, ok=True, details=details)

    def line_fields(
        self, gpu: Optional[Mapping] = None, found: Optional[Mapping[str, Optional[str]]] = None
    ) -> Dict[str, str]:
        found = dict(found) if found is not None else self.found_versions()
        out = {"attn_backend": self.backend}
        for d in self.versions:
            out[d] = _s(found.get(d))
        out["sm"] = _s(_sm_of(gpu))
        return out

    def line(self, gpu: Optional[Mapping] = None, found: Optional[Mapping[str, Optional[str]]] = None) -> str:
        return kv(*self.line_fields(gpu, found).items())


def declare(
    engine_tag: str,
    backend: str,
    versions: Optional[Mapping[str, Optional[str]]] = None,
    arch: Optional[Iterable[str]] = None,
    modules: Iterable[str] = (),
    forbidden: Iterable[str] = (),
) -> BackendPin:
    """Build a `BackendPin` from a kit's settings."""
    return BackendPin(
        engine_tag=str(engine_tag),
        backend=str(backend),
        versions=dict(versions or {}),
        modules=tuple(modules),
        forbidden=tuple(forbidden),
        arch=frozenset(str(a) for a in (arch or ())),
    )


def _s(v: Optional[str]) -> str:
    return "none" if v is None else str(v)


def _sm_of(gpu: Optional[Mapping]) -> Optional[str]:
    if not isinstance(gpu, Mapping):
        return None
    sm = gpu.get("sm")
    if sm in (None, "") and gpu.get("cc") not in (None, ""):
        sm = "sm" + str(gpu["cc"]).replace(".", "")
    if sm in (None, ""):
        return None
    sm = str(sm)
    return sm if sm.startswith("sm") else "sm" + sm
