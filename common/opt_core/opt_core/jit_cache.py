"""Cache keys and directories for compiled kernels, based on installed library versions.

Keys look like `torch<version>-cu<cuda>-sm<cc>` and are computed without importing torch.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from . import gates

CACHE_DIRS = {
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
}

FORMATS = {
    "torch-cu-sm": "torch{version}-cu{cuda}-sm{cc}",
    "torch-sm": "torch{version}-sm{cc}",
    "torch-sm-triton": "torch{version}-sm{cc}-triton{triton}",
}


class StackKeyUnknown(ValueError):
    """Raised when a part of the cache key cannot be determined."""

    cannot_run = True


_TOKEN: Optional[str] = None


def isolation_token() -> str:
    """Return a random token, fixed per process, for keys with unknown parts."""
    global _TOKEN
    if _TOKEN is None:
        import hashlib  # noqa: PLC0415
        import time  # noqa: PLC0415

        _TOKEN = hashlib.sha256(b"%d|%r|%s" % (os.getpid(), time.time(), os.urandom(8).hex().encode())).hexdigest()[:8]
    return _TOKEN


_VERSION_PY = {
    "version": re.compile(r"^__version__\s*(?::[^=\n]*)?=\s*['\"]([^'\"]+)['\"]", re.M),
    "cuda": re.compile(r"^cuda\b[^=\n]*=\s*['\"]([0-9][^'\"]*)['\"]", re.M),
}


def parse_version_py(text: str) -> dict:
    out = {}
    for k, rx in _VERSION_PY.items():
        m = rx.search(text or "")
        if m:
            out[k] = m.group(1)
    return out


def version_py_facts(dist: str = "torch") -> dict:
    try:
        import importlib.util  # noqa: PLC0415

        spec = importlib.util.find_spec(dist)
    except (ImportError, ValueError):
        return {}
    if spec is None or not spec.origin:
        return {}
    path = os.path.join(os.path.dirname(spec.origin), "version.py")
    try:
        with open(path, encoding="utf-8") as f:
            return parse_version_py(f.read())
    except OSError:
        return {}


def cuda_runtime_dist_version() -> Optional[str]:
    for name in (
        "nvidia-cuda-runtime-cu13",
        "nvidia-cuda-runtime-cu12",
        "nvidia-cuda-runtime-cu11",
        "nvidia-cuda-runtime",
    ):
        v = gates.dist_version(name)
        if v:
            parts = str(v).split(".")
            return ".".join(parts[:2]) if len(parts) >= 2 else str(v)
    return None


def resolve_parts(
    version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None, *, dist: str = "torch"
) -> dict:
    """Find `dist`'s version, CUDA version and GPU compute capability without importing it.

    Unknown parts are None.
    """
    facts = None
    if version is None:
        version = gates.dist_version(dist)
        if version is None:
            facts = version_py_facts(dist)
            version = facts.get("version")
    base, _, local = str(version or "").partition("+")
    if cuda is None:
        if local.startswith("cu") and local[2:].isdigit():
            cuda = local[2:]
        else:
            facts = facts if facts is not None else version_py_facts(dist)
            cuda = facts.get("cuda") or (cuda_runtime_dist_version() if dist == "torch" else None)
    if cc is None:
        cc = gates.nvidia_smi_probe().get("cc")
    return {"version": base or None, "cuda": cuda or None, "cc": cc or None}


def _render(dist: str, parts: dict, unknown: str) -> str:
    return (
        f"{dist}{parts['version'] or unknown}-cu{digits(parts['cuda']) if parts['cuda'] else unknown}-sm"
        f"{digits(parts['cc']) if parts['cc'] else unknown}"
    )


def key(
    version: Optional[str] = None,
    cuda: Optional[str] = None,
    cc: Optional[str] = None,
    *,
    dist: str = "torch",
    strict: bool = True,
) -> str:
    """Return the cache key, or raise StackKeyUnknown if `strict` and any part is unknown."""
    parts = resolve_parts(version, cuda, cc, dist=dist)
    missing = [n for n in ("version", "cuda", "cc") if not parts[n]]
    if missing and strict:
        raise StackKeyUnknown(
            f"cache key: cannot determine {', '.join(missing)} for {dist!r} without importing it (pass "
            f"{'/'.join(missing)}= explicitly, or strict=False for a display-only key)"
        )
    return _render(dist, parts, "unknown")


def key_facts(
    version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None, *, dist: str = "torch"
) -> dict:
    """Return the cache key and parts, marking unknown parts with a per-process token.

    The token keeps different library versions from sharing a cache directory.
    """
    from .report import word as _word  # noqa: PLC0415

    parts = resolve_parts(version, cuda, cc, dist=dist)
    missing = [n for n in ("version", "cuda", "cc") if not parts[n]]
    return {
        "key": _render(dist, parts, "unknown" + isolation_token()),
        "parts": parts,
        "unknown": missing,
        "word": _word("cache_key", "unknown", *missing) if missing else None,
    }


def strip_local(version: Optional[str]) -> str:
    return str(version).partition("+")[0] if version else "unknown"


def digits(value: Optional[str]) -> str:
    return str(value).replace(".", "") if value else "unknown"


def compose(fmt: str, **parts) -> str:
    template = FORMATS.get(fmt, fmt)
    norm = {}
    for k, v in parts.items():
        if k in ("cuda", "cc"):
            norm[k] = digits(v)
        elif k == "gpu":
            norm[k] = str(v) if v else "unknown"
        else:
            norm[k] = strip_local(v)

    class _Unknown(dict):
        def __missing__(self, k):
            return "unknown"

    return template.format_map(_Unknown(norm))


def cache_dirs(root: str, cache_key: str, names=None) -> dict:
    sel = (
        CACHE_DIRS if names is None else (dict(names) if hasattr(names, "items") else {n: CACHE_DIRS[n] for n in names})
    )
    return {var: os.path.join(root, cache_key, sub) for var, sub in sel.items()}


def cache_env(root: str, cache_key: str, environ=None, names=None) -> dict:
    env = os.environ if environ is None else environ
    return {var: keep_or_key(env.get(var), keyed) for var, keyed in cache_dirs(root, cache_key, names).items()}


def keep_or_key(preset: Optional[str], keyed: str) -> tuple:
    """Keep a preset cache directory if it or its parent exists."""
    if preset and (os.path.isdir(preset) or os.path.isdir(os.path.dirname(preset.rstrip(os.sep)) or os.sep)):
        return preset, "kept"
    return keyed, "keyed"
