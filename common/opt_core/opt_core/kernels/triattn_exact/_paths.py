"""Path helpers for the package's kernel sources, CELLS.json, prebuilt kernels and cache."""

from __future__ import annotations

import os
import sys
import tempfile

PKG_NAME = "triattn_exact"
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(PKG_DIR)

ENV_CSRC = "TRIATTN_EXACT_CSRC"
ENV_CELLS = "TRIATTN_EXACT_CELLS"
ENV_CACHE = "TRIATTN_EXACT_CACHE"


def _refused(reason, cell=None):
    from . import Refused

    return Refused(reason, cell or {})


def pkg_dir(*sub) -> str:
    return os.path.join(PKG_DIR, *sub)


def csrc_root() -> str:
    return os.environ.get("TRIATTN_EXACT_CSRC") or os.path.join(PARENT_DIR, "csrc")


def csrc_dir(*sub) -> str:
    return os.path.join(csrc_root(), *sub)


def kernel_source(route: str, filename: str) -> str:
    p = csrc_dir(route, filename)
    if not os.path.isfile(p):
        raise _refused(
            f"kernel source {route}/{filename} not found under {csrc_root()} (expected csrc/ next to the package "
            f"directory, or set {ENV_CSRC})",
            {"route": route},
        )
    return p


def cells_path() -> str:
    return os.environ.get("TRIATTN_EXACT_CELLS") or os.path.join(PARENT_DIR, "CELLS.json")


def prebuilt_dir(*sub) -> str:
    return os.path.join(PKG_DIR, "_prebuilt", *sub)


_CACHE_DIRS: dict = {}


def _private_cache_dir(path: str, tag: str, own_only: bool = False) -> str:
    """Return `path` if it passes owner and permission checks, else a private temp directory."""
    import stat

    if path in _CACHE_DIRS:
        return _CACHE_DIRS[path]
    os.makedirs(path, mode=0o700, exist_ok=True)
    uid, why = os.geteuid(), None
    names = [""] + (sorted(os.listdir(path)) if os.stat(path).st_mode & 0o011 else [])
    for name in names:
        p = os.path.join(path, name) if name else path
        st = os.lstat(p) if own_only else os.stat(p)
        if own_only and not name and (os.path.islink(p) or st.st_uid != uid):
            why = (
                f"{p} is a symbolic link or is owned by uid {st.st_uid}, not by this process (uid {uid}); remove it "
                "or use a directory you own"
            )
        elif st.st_mode & 0o022 and not stat.S_ISLNK(st.st_mode):  # A symlink's own mode bits are meaningless.
            why = f"{p} is writable by group or others (mode {st.st_mode & 0o7777:04o}). To fix, run chmod go-w {p}"
        elif uid != 0 and st.st_uid not in (uid, 0):
            why = (
                f"{p} is owned by uid {st.st_uid}, not by the current user (uid {uid}) or root. To fix, use a cache "
                f"directory you own, or chown {p}"
            )
        if why is not None:
            break
    out = path
    if why is not None:
        out = tempfile.mkdtemp(prefix=tag + "-")
        print(
            f"[opt_core] {tag}: cannot use cache directory {path}: {why}. Falling back to private directory "
            f"{out} and recompiling kernels",
            file=sys.stderr,
            flush=True,
        )
    _CACHE_DIRS[path] = out
    return out


def cache_root() -> str:
    root = os.environ.get("TRIATTN_EXACT_CACHE")
    if root:
        return root
    # Per user, since the temporary directory is shared.
    return os.path.join(tempfile.gettempdir(), f"triattn_exact_cache-uid{os.getuid()}")


def cache_dir(*sub) -> str:
    path = os.path.join(cache_root(), *sub)
    real_pkg = os.path.realpath(PKG_DIR)
    if os.path.commonpath([os.path.realpath(path), real_pkg]) == real_pkg:
        raise _refused(
            f"{ENV_CACHE}={cache_root()} points inside the package directory; the package is read-only at run time", {}
        )
    try:  # Shared libraries are loaded from here, so reject directories others can write.
        own = not os.environ.get(ENV_CACHE)
        root = _private_cache_dir(cache_root(), "triattn_exact_cache", own_only=own)
        path = _private_cache_dir(os.path.join(root, *sub), "triattn_exact_cache", own_only=own) if sub else root
    except OSError as e:
        raise _refused(
            f"cache directory {path} is not writable ({type(e).__name__}: {e}); set {ENV_CACHE} to a writable root", {}
        )
    return path


def resolve_logical(logical_dir: str) -> str:
    """Map a logical 'csrc/...' or 'triattn_exact/...' path to a real directory."""
    head, _, rest = logical_dir.partition("/")
    if head == "csrc":
        return csrc_dir(*rest.split("/")) if rest else csrc_root()
    if head == PKG_NAME:
        return pkg_dir(*rest.split("/")) if rest else PKG_DIR
    raise _refused(f"unknown logical directory {logical_dir!r} (expected csrc/... or {PKG_NAME}/...)", {})


def route_source_files(logical_dirs, exclude_subdirs=(), extensions=()):
    """Return sorted (logical path, absolute path) pairs for files under logical directories."""
    out = []
    excl = set(exclude_subdirs)
    for ld in logical_dirs:
        root = resolve_logical(ld)
        if not os.path.isdir(root):
            continue
        for r, ds, fns in os.walk(root):
            ds[:] = sorted(x for x in ds if x not in excl)
            for fn in sorted(fns):
                if extensions and not fn.endswith(tuple(extensions)):
                    continue
                rel_inside = os.path.relpath(os.path.join(r, fn), root)
                logical = ld.rstrip("/") + "/" + rel_inside.replace(os.sep, "/")
                out.append((logical, os.path.join(r, fn)))
    out.sort(key=lambda t: t[0])
    return out


__all__ = [
    "PKG_DIR", "PARENT_DIR", "pkg_dir", "csrc_root", "csrc_dir", "kernel_source", "cells_path", "prebuilt_dir",
    "cache_root", "cache_dir", "resolve_logical", "route_source_files",
]
