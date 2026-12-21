"""Find and read prebuilt, checksummed triattn_exact cubins.

A build is used only if its SM matches the GPU's compute capability and the driver supports its
toolkit. The caller can also restrict builds by cubin hash or source fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import tempfile
import threading

try:
    from .. import Refused
except ImportError:  # pragma: no cover

    class Refused(RuntimeError):
        def __init__(self, reason, cell=None):
            self.reason = reason
            self.cell = cell or {}
            RuntimeError.__init__(self, f"triattn_exact refused: {reason} cell={self.cell}")


try:
    from .. import _paths
except ImportError:  # pragma: no cover
    _paths = None

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.dirname(os.path.dirname(_HERE))  # Directory containing triattn_exact/.
MANIFEST_PATH = os.environ.get("TRIATTN_EXACT_PREBUILT_MANIFEST", os.path.join(_HERE, "manifest.json"))
_lock = threading.Lock()
_manifest_cache = {"mtime": None, "doc": None}
_blob_cache = {}
_fp_cache = {}

# Fingerprinting here must match `route_fingerprint` in face.py.
FP_ROUTE_DIRS = {
    "cuda_mma": ["csrc/cuda_mma", "triattn_exact/cuda_mma"],
}
FP_EXCLUDE = {"variants", "tests", "microtests", "__pycache__"}
FP_EXT = (".cu", ".cuh", ".h", ".hpp", ".py", ".json", ".ptx")


def cache_dir(sub=None):
    """Return a private scratch directory from $TRIATTN_EXACT_CACHE or a per-user temp dir."""
    if _paths is not None:
        return _paths.cache_dir(sub) if sub else _paths.cache_dir()
    root = os.environ.get("TRIATTN_EXACT_CACHE")
    named = bool(root)
    if not root:
        try:
            uid = str(os.getuid())
        except AttributeError:  # pragma: no cover
            uid = "user"
        root = os.path.join(tempfile.gettempdir(), "triattn_exact-" + uid)
    root = _private_dir(root, named)
    return _private_dir(os.path.join(root, sub), named) if sub else root


def _private_dir(path, named=False):
    """Create `path` and return it if trusted, else a new private temp directory.

    A trusted directory belongs to this user and is not group- or world-writable. A user-specified
    (`named`) one may also be root-owned or a symlink.
    """
    os.makedirs(path, mode=0o700, exist_ok=True)
    try:
        uid = os.getuid()
    except AttributeError:  # pragma: no cover
        return path
    st = os.lstat(path)
    why = None
    if not named and (os.path.islink(path) or st.st_uid != uid):
        why = "is a symbolic link or belongs to uid %d, not to this process (uid %d)" % (st.st_uid, uid)
    elif os.stat(path).st_mode & 0o022:
        why = "is writable by group or other (mode %04o)" % (os.stat(path).st_mode & 0o7777)
    elif os.stat(path).st_uid not in (uid, 0):
        why = "belongs to uid %d, not to this process (uid %d) or root" % (os.stat(path).st_uid, uid)
    if why is None:
        return path
    out = tempfile.mkdtemp(prefix="triattn_exact-")
    import sys  # noqa: PLC0415

    print(
        "[opt_core] triattn_exact: REFUSED cache directory %s: %s; nothing in it is loaded, "
        "this process uses %s instead" % (path, why, out),
        file=sys.stderr,
        flush=True,
    )
    return out


def source_fingerprint(route):
    """Return a sha256 fingerprint of a kernel implementation's source files."""
    if route in _fp_cache:
        return _fp_cache[route]
    fp = None
    try:
        from ..face import route_fingerprint as _face_fp

        fp = _face_fp(route)
    except Exception:  # noqa: BLE001
        fp = None
    if fp is None and route in FP_ROUTE_DIRS:
        if _paths is not None:
            files = _paths.route_source_files(FP_ROUTE_DIRS[route], FP_EXCLUDE, FP_EXT)
        else:
            files = []
            for d in FP_ROUTE_DIRS[route]:
                root = os.path.join(_TREE, d)
                if not os.path.isdir(root):
                    continue
                for r, ds, fns in os.walk(root):
                    ds[:] = sorted(x for x in ds if x not in FP_EXCLUDE)
                    for fn in sorted(fns):
                        if fn.endswith(FP_EXT):
                            files.append(
                                (os.path.relpath(os.path.join(r, fn), _TREE).replace(os.sep, "/"), os.path.join(r, fn))
                            )
            files.sort(key=lambda t: t[0])
        if files:
            h = hashlib.sha256()
            for logical, path in files:
                with open(path, "rb") as f:
                    b = f.read()
                h.update(logical.encode() + b"\0" + hashlib.sha256(b).hexdigest().encode() + b"\n")
            fp = h.hexdigest()
    _fp_cache[route] = fp
    return fp


def manifest():
    """Return the parsed manifest, reloading it when the file changes."""
    try:
        mt = os.stat(MANIFEST_PATH).st_mtime_ns
    except OSError:
        return {"schema": 1, "builds": []}
    if _manifest_cache["doc"] is None or _manifest_cache["mtime"] != mt:
        try:
            with open(MANIFEST_PATH) as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            raise Refused(
                f"prebuilt manifest unreadable: {type(e).__name__}: {e}", {"manifest": os.path.basename(MANIFEST_PATH)}
            )
        if not isinstance(doc, dict) or not isinstance(doc.get("builds", []), list):
            raise Refused(
                "prebuilt manifest malformed (no 'builds' list)", {"manifest": os.path.basename(MANIFEST_PATH)}
            )
        _manifest_cache["doc"] = doc
        _manifest_cache["mtime"] = mt
    return _manifest_cache["doc"]


def builds(route=None):
    return [b for b in manifest().get("builds", []) if route is None or b.get("route") == route]


def cubin_bytes(build):
    """Return the build's decompressed cubin after checking its sha256 and length."""
    key = build["cubin_sha256"]
    data = _blob_cache.get(key)
    if data is None:
        with _lock:
            data = _blob_cache.get(key)
            if data is None:
                path = os.path.join(os.path.dirname(MANIFEST_PATH), build["blob"])
                try:
                    with open(path, "rb") as f:
                        raw = f.read()
                    data = lzma.decompress(raw) if path.endswith(".xz") else raw
                except OSError as e:
                    raise Refused(
                        f"prebuilt blob {build['blob']} not readable: {type(e).__name__}", {"route": build.get("route")}
                    )
                except lzma.LZMAError as e:
                    raise Refused(f"prebuilt blob {build['blob']} is corrupt: {e}", {"route": build.get("route")})
                have = hashlib.sha256(data).hexdigest()
                if have != key or len(data) != build.get("cubin_bytes", len(data)):
                    raise Refused(
                        f"prebuilt blob {build['blob']} fails its fingerprint ({have[:16]} != {key[:16]})",
                        {"route": build.get("route")},
                    )
                _blob_cache[key] = data
    return data


def arch_of_cc(cc):
    return cc[0] * 10 + cc[1]


def select_build(
    route,
    cc,
    driver_version,
    tree_fingerprint=None,
    allowed_shas=None,
    prefer_major=None,
    abi=None,
    toolkit=None,
    variant=None,
):
    """Return (build or None, reason) for the best prebuilt cubin for this GPU."""
    cands = builds(route)
    if abi is not None:
        cands = [b for b in cands if b.get("abi") == abi]
    if variant is not None:
        cands = [b for b in cands if b.get("variant", "") == variant]
    if not cands:
        return None, f"no prebuilt builds for route '{route}'" + (f" abi {abi}" if abi else "") + (
            f" variant {variant}" if variant else ""
        )
    sm = arch_of_cc(cc)
    c_arch = [b for b in cands if int(b["sm"]) == sm]
    if not c_arch:
        return None, f"no prebuilt cubin for sm_{sm}; built archs: {sorted({b['arch'] for b in cands})}"
    c_drv = [b for b in c_arch if b["toolkit"]["version_int"] <= driver_version]
    if not c_drv:
        need = min(b["toolkit"]["version_int"] for b in c_arch)
        return None, (
            f"CUDA driver {driver_version // 1000}.{(driver_version % 1000) // 10} is older than every prebuilt "
            f"toolkit for sm_{sm} (oldest needs >= {need // 1000}.{(need % 1000) // 10})"
        )
    pin_tk = str(toolkit) if toolkit is not None else os.environ.get("TRIATTN_EXACT_PREBUILT_TOOLKIT")
    if pin_tk:
        c_drv = [b for b in c_drv if b["toolkit"]["cuda"] == pin_tk]
        if not c_drv:
            return None, f"TRIATTN_EXACT_PREBUILT_TOOLKIT={pin_tk}: no such toolkit build for sm_{sm}"
    src_env = os.environ.get("TRIATTN_EXACT_PREBUILT_SOURCE")
    if allowed_shas is not None:
        c_src = [b for b in c_drv if b["cubin_sha256"] in allowed_shas]
        why = "none of the loadable cubins is in the cell's binary_fingerprint set"
    elif src_env == "any":
        c_src = list(c_drv)
        why = ""
    elif src_env:
        c_src = [
            b
            for b in c_drv
            if any(f.startswith(src_env) for f in [b["source_fingerprint"]] + list(b.get("source_fingerprints", ())))
        ]
        why = f"TRIATTN_EXACT_PREBUILT_SOURCE={src_env} matches no build"
    else:
        c_src = [
            b
            for b in c_drv
            if tree_fingerprint is None
            or b["source_fingerprint"] == tree_fingerprint
            or tree_fingerprint in b.get("source_fingerprints", ())
        ]
        why = (
            f"route source in this tree ({(tree_fingerprint or '?')[:12]}) differs from every prebuilt build's source "
            f"({sorted({b['source_fingerprint'][:12] for b in c_drv})}); rebuild the cubins or use the matching release"
        )
    if not c_src:
        return None, why

    def rank(b):
        major = b["toolkit"]["version_int"] // 1000
        # Prefer portable builds over arch-specific ones such as sm_90a.
        plain_arch = 0 if b.get("arch_specific") else 1
        return (
            plain_arch,
            1 if (prefer_major is not None and major == int(prefer_major)) else 0,
            b["toolkit"]["version_int"],
            b.get("blob", ""),
        )

    c_src.sort(key=rank, reverse=True)
    return c_src[0], f"prebuilt {c_src[0]['blob']}"


def describe_builds():
    rows = []
    for b in builds():
        rows.append(
            f"{b['route']} {b['abi']} {b.get('variant', '')} src={b['source_fingerprint'][:12]} {b['arch']} "
            f"cuda{b['toolkit']['cuda']} cubin={b['cubin_sha256'][:12]}"
        )
    return "\n".join(rows)


__all__ = [
    "manifest", "builds", "cubin_bytes", "select_build", "describe_builds", "source_fingerprint",
    "cache_dir", "Refused",
]
