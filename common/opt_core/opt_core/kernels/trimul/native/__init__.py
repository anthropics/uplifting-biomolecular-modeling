"""Load and run the bundled, checksummed triangle-multiplication CUDA kernels.

The kernels and their Python package (the payload) live in pkg/. The package is imported under a
private name, so other copies of `trimul_native` are never used.
"""

import collections
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import threading

__all__ = [
    "ACTIVE_PKG", "VERSION", "DIGESTS", "ARCHS", "WIDTHS", "Unavailable", "pkg_dir", "verify_digests", "manifest",
    "vectors_manifest", "device_classes", "face", "module", "admits", "install", "report", "pack", "forward", "notices",
    "payload_cache", "shared_geometries", "workspace_bytes", "SHARED_GEOMETRIES", "served", "STAMP_ENV", "stamp_dir",
    "stamp_dirs", "stamp_facts", "stamp_read", "stamp_write", "payload_version",
]

ACTIVE_PKG = "v5"  # Payload directory under pkg/ that is loaded.
VERSION = "v5 1.2.3"
_MODNAME = "opt_core_trimul_native_" + ACTIVE_PKG.replace(".", "_")
ARCHS = ("sm_90a", "sm_80")
WIDTHS = (64, 128, 256, 384)
CC_OF_ARCH = {"sm_90a": ("9.0",), "sm_80": ("8.0", "8.6", "8.7", "8.9")}
DIGESTS = {  # Expected SHA-256 of SHA256SUMS, VERSION and both manifests.
    "SHA256SUMS": "ea849e791b42bd0fe58087b00197ad48881460093a417af0a2cc58bb39c44188",
    "VERSION": "86c2aac2b5d9e27ce0c370e109631641b855e6e8d43a0205ea2c8af2b053ea69",
    "build/manifest.json": "288075092be51eaedba5c71baca79e965b5cb4fcfeac2bb66b11cd2dc2367a25",
    "testvectors/manifest.json": "dc8bc27ec7e4b7f5cc45ba1b8824c9fcf51a0a5f472d3a5a2b569f13fd23ac12",
}
# Every file in these directories must be listed in SHA256SUMS.
LISTED_DIRS = ("python", "csrc", "build", "testvectors", "tests")
_LOCK = threading.RLock()
_STATE = {"face": None, "digests": None, "report": {}, "classes": None}
STAMP_ENV = "OPT_CORE_VERDICT_DIR"  # Directory for cached self-test results, or "off" to disable caching.
STAMP_SCHEMA = "opt_core.trimul_native.gate_stamp/v1"


class Unavailable(RuntimeError):
    """Raised when the payload can't be used here. `kind` names the reason."""

    def __init__(self, kind, detail=""):
        RuntimeError.__init__(
            self,
            "kernels.trimul.native[%s]: %s%s" % (ACTIVE_PKG, kind, (" (" + str(detail)[:300] + ")") if detail else ""),
        )
        self.kind = kind
        self.detail = detail


def pkg_dir(ver=None):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "pkg", ver or ACTIVE_PKG)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sums(root):
    out = []
    p = os.path.join(root, "SHA256SUMS")
    if not os.path.isfile(p):
        raise Unavailable("payload:no_SHA256SUMS", p)
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            hexd, _, rel = line.partition("  ")
            if len(hexd) != 64 or not rel:
                raise Unavailable("payload:SHA256SUMS_line", line[:80])
            out.append((rel.strip(), hexd))
    return out


def verify_digests(ver=None):
    """Check payload binaries against SHA256SUMS and reject unlisted files in `LISTED_DIRS`."""
    root = pkg_dir(ver)
    with _LOCK:
        if ver in (None, ACTIVE_PKG) and _STATE["digests"] is not None:
            return _STATE["digests"]
    if not os.path.isdir(root):
        raise Unavailable("payload:absent", root)
    listed = _sums(root)
    seen = {}
    for rel, want in listed:
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            raise Unavailable("payload:missing:%s" % rel)
        if rel.endswith((".cubin", ".pt")) and _sha256(p) != want:
            raise Unavailable("digest:%s" % rel)
        seen[rel] = want
    for d in LISTED_DIRS:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dp, _dn, fns in os.walk(base):
            if "__pycache__" in dp.split(os.sep):
                continue
            for fn in fns:
                if fn.endswith((".pyc", ".pyo", ".md")):
                    continue
                rel = os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/")
                if rel not in seen:
                    raise Unavailable("payload:unlisted:%s" % rel)
    seen["SHA256SUMS"] = _sha256(os.path.join(root, "SHA256SUMS"))
    with _LOCK:
        if ver in (None, ACTIVE_PKG):
            _STATE["digests"] = seen
    return seen


def manifest(ver=None):
    with open(os.path.join(pkg_dir(ver), "build", "manifest.json"), encoding="utf-8") as fh:
        return json.load(fh)


def vectors_manifest(ver=None):
    try:
        with open(os.path.join(pkg_dir(ver), "testvectors", "manifest.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def device_classes(ver=None):
    with _LOCK:
        if ver in (None, ACTIVE_PKG) and _STATE["classes"] is not None:
            return _STATE["classes"]
    t = vectors_manifest(ver)
    cl = set((t.get("classes") or {}).keys())
    for case in t.get("cases") or []:
        cl.update((case.get("expected") or {}).keys())
    out = tuple(sorted(cl))
    with _LOCK:
        if ver in (None, ACTIVE_PKG):
            _STATE["classes"] = out
    return out


def payload_version(ver=None):
    try:
        with open(os.path.join(pkg_dir(ver), "VERSION"), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def served(ver=None):
    F = face()
    cls = device_classes(ver)
    out = []
    for (arch, cz, ch, form), v in sorted(F.served_table(os.path.join(pkg_dir(ver), "build")).items()):
        if F.DEVICE_CLASS.get(arch) in cls:
            out.append("%s z%d h%d %s %s" % (arch, cz, ch, "f32z" if form == "f" else "bf16", "+".join(v["variants"])))
    return out


def face():
    """Import the payload's `face` module, ignoring environment variables that set its paths."""
    with _LOCK:
        if _STATE["face"] is not None:
            return _STATE["face"]
        root = pkg_dir()
        pkg_py = os.path.join(root, "python", "trimul_native")
        init = os.path.join(pkg_py, "__init__.py")
        if not os.path.isfile(init):
            raise Unavailable("payload:absent", init)
        masked = {k: os.environ.pop(k) for k in ("TRIMUL_NATIVE_BUILD_DIR", "TRIMUL_NATIVE_CELLS") if k in os.environ}
        try:
            top = sys.modules.get(_MODNAME)
            if top is None or os.path.dirname(os.path.abspath(getattr(top, "__file__", "") or "")) != os.path.abspath(
                pkg_py
            ):
                spec = importlib.util.spec_from_file_location(_MODNAME, init, submodule_search_locations=[pkg_py])
                top = importlib.util.module_from_spec(spec)
                sys.modules[_MODNAME] = top
                try:
                    spec.loader.exec_module(top)
                except Exception as e:  # noqa: BLE001
                    sys.modules.pop(_MODNAME, None)
                    raise Unavailable("import:%s" % type(e).__name__, str(e))
            try:
                F = importlib.import_module(_MODNAME + ".face")
            except Exception as e:  # noqa: BLE001
                raise Unavailable("import:face:%s" % type(e).__name__, str(e))
            want_build = os.path.join(root, "build")
            if os.path.abspath(F.BUILD_DIR) != os.path.abspath(want_build) or os.path.abspath(
                F.CELLS_PATH
            ) != os.path.abspath(os.path.join(root, "CELLS.json")):
                raise Unavailable("import:face_bound_elsewhere", "%s | %s" % (F.BUILD_DIR, F.CELLS_PATH))
            _memoise_check(F)
            _memoise_manifest(F)
            # Don't copy weights, since the sm_80 path caches their packs by address and a freed
            # copy's address can be reused.
            F._plain_weights = lambda weights, cache: weights
            # Replace the payload's `set_tensor_map`, which keeps every old descriptor alive.
            importlib.import_module(_MODNAME + ".launch").ArgPack.set_tensor_map = (
                lambda pack, slot, tm, field=None: pack.set_bytes(slot, tm.raw, field)
            )
            _STATE["face"] = F
            return F
        finally:
            os.environ.update(masked)


SHARED_GEOMETRIES = 2  # Number of (n_tokens, c_z, c_hidden) shapes cached per device.
_SHARED = collections.OrderedDict()
_CAPTURED_WEIGHTS = {}  # Storages and packs read by captured graphs.


class _Cache(dict):
    def __init__(self):
        self.finals = {}
        self.last = None
        self.streams = set()  # Every stream that has used this cache, once there are several.
        self.switched = False  # Whether a cached pack may have been made on another stream.
        self.kind = None

    def join_streams(self):
        """Make the other streams wait for the last call, so they can't reuse memory that it still reads."""
        for stream in self.streams:
            if stream != self.last[0] and not (_is_capturing(stream) or _is_capturing(self.last[0])):
                stream.wait_stream(self.last[0])


def _is_capturing(stream):
    import torch

    with torch.cuda.stream(stream):
        return torch.cuda.is_current_stream_capturing()


def workspace_bytes(n_tokens, c_hidden):
    """Return the size of the bf16 workspace, with n_tokens padded to a multiple of 16."""
    np_ = -(-int(n_tokens) // 16) * 16
    return 3 * int(c_hidden) * np_ * np_ * 2


def payload_cache(device_index, n_tokens, c_z, c_hidden):
    """Return the cache shared by all layers with this device and shape.

    Sharing avoids a workspace per layer, but calls that use the cache must not overlap.
    """
    key = (device_index, int(n_tokens), int(c_z), int(c_hidden))
    with _LOCK:
        d = _SHARED.get(key)
        if d is not None:
            _SHARED.move_to_end(key)
            return d
        d = _SHARED[key] = _Cache()
        mine = [k for k in _SHARED if k[0] == device_index]
        for k in mine[:-SHARED_GEOMETRIES]:
            _drop_shared(k)
        return d


def _drop_shared(key):
    _SHARED[key].join_streams()
    # Detach the finalizers so they don't keep the evicted cache alive.
    for f in list(_SHARED.pop(key).finals.values()):
        f.detach()


def forget(weights):
    """Drop the shared caches that hold these weights, so that the next call packs their current values.

    Dropping only the pack isn't safe, as other entries hold its addresses.
    """
    identity = _identity(weights)
    with _LOCK:
        if identity in _CAPTURED_WEIGHTS:
            _CAPTURED_WEIGHTS[identity][1]["_versions"] = None
        for key, shared in list(_SHARED.items()):
            packs = list(shared.values())
            for inference in (False, True):
                packs += shared.get(("trimul_native.ws", "sm_80", key[0], inference), {}).values()
            if any(isinstance(pack, dict) and pack.get("_identity") == identity for pack in packs):
                _drop_shared(key)


PACK_POLICY_ENV = "OPT_CORE_TRIMUL_PACK_CACHE"
PACK_KEY_TAG = "trimul_native.pack"
# Key of the per-call plan cache. Plans refer to their layer's packed weights, so evict them together.
CALLS_MEMO_KEY = "trimul_native.calls"
_PACK_STATS = {"evicted": 0}


def pack_policy_for(word=None, policy=None):
    """Return the weight-pack cache policy: 'lru1' in mode `big`, else 'per_layer'.

    The environment variable overrides `policy`, which overrides the mode.
    """
    env = (os.environ.get(PACK_POLICY_ENV) or "").strip().lower()
    if env in ("per_layer", "lru1"):
        return env
    if policy in ("per_layer", "lru1"):
        return policy
    return "lru1" if str(word or "") == "big" else "per_layer"


def _nbytes(x, _depth=0):
    if x is None or _depth > 4:
        return 0
    if hasattr(x, "numel") and hasattr(x, "element_size"):
        try:
            return int(x.numel()) * int(x.element_size())
        except (TypeError, ValueError, AttributeError, RuntimeError):
            return 0
    if hasattr(x, "nbytes") and not isinstance(x, (bytes, bytearray, str)):
        try:
            return int(x.nbytes)
        except (TypeError, ValueError, AttributeError):
            return 0
    if isinstance(x, dict):
        return sum(_nbytes(v, _depth + 1) for v in x.values())
    if isinstance(x, (list, tuple, set)):
        return sum(_nbytes(v, _depth + 1) for v in x)
    return 0


def _is_pack_key(k):
    return isinstance(k, tuple) and len(k) >= 1 and k[0] == PACK_KEY_TAG


def _weights_sig(weights):
    ts = [
        _wget(weights, k)
        for k in ("ln_in_w", "ln_in_b", "w_ag", "w_ap", "w_bg", "w_bp", "ln_out_w", "ln_out_b", "w_o", "w_og")
    ]
    return tuple((int(t.data_ptr()), tuple(t.shape), str(t.dtype)) for t in ts if t is not None)


PACK_CACHE_CAP_ENV = "OPT_CORE_TRIMUL_PACK_CACHE_CAP"
PACK_CACHE_CAP = 512
PLAIN_KEY_TAG = "trimul_native.plain_weights"
_PACK_STATS.setdefault("gc_evicted", 0)
_PACK_STATS.setdefault("cap_evicted", 0)


def _is_packclass_key(k):
    return isinstance(k, tuple) and len(k) >= 1 and k[0] in (PACK_KEY_TAG, PLAIN_KEY_TAG)


def pack_cache_cap():
    try:
        v = int(os.environ.get(PACK_CACHE_CAP_ENV) or PACK_CACHE_CAP)
    except (TypeError, ValueError):
        v = PACK_CACHE_CAP
    return max(1, v)


def _packclass_keys(cache):
    return [k for k in list((cache or {}).keys()) if _is_packclass_key(k)]


def _evict_key(cache, key, w_ptr=None, why="gc"):
    if why == "gc":
        getattr(cache, "finals", {}).pop(key, None)
    if cache.pop(key, None) is not None:
        _PACK_STATS["%s_evicted" % why] = _PACK_STATS.get("%s_evicted" % why, 0) + 1
    calls = cache.get(CALLS_MEMO_KEY)
    if isinstance(calls, dict) and w_ptr is not None:
        for fk in [fk for fk, ent in list(calls.items()) if isinstance(ent, dict) and ent.get("w_ptr") == w_ptr]:
            calls.pop(fk, None)


def after_call(cache, weights, keys_before=()):
    """Evict new sm_90a packs once their source weights are freed, and enforce the cache cap."""
    if not cache:
        return 0
    import weakref

    before = set(keys_before or ())
    new_keys = [k for k in _packclass_keys(cache) if k not in before]
    if new_keys:
        wp = _wget(weights, "w_ap")
        w_ptr = None
        try:
            w_ptr = int(wp.data_ptr()) if wp is not None else None
        except (TypeError, ValueError, AttributeError, RuntimeError):
            w_ptr = None
        for k in new_keys:
            for owner in (wp, _wget(weights, "ln_in_w")):
                if owner is None:
                    continue
                try:
                    finals = getattr(cache, "finals", {})
                    was, finals[k] = finals.get(k), weakref.finalize(owner, _evict_key, cache, k, w_ptr, "gc")
                    if was is not None:
                        was.detach()
                except TypeError:
                    pass
                break
    n = 0
    keys = _packclass_keys(cache)
    cap = pack_cache_cap()
    while len(keys) > cap:
        _evict_key(cache, keys.pop(0), None, "cap")
        n += 1
    return n


def pack_cache_stats(cache):
    packs = [(k, v) for k, v in (cache or {}).items() if _is_packclass_key(k)]
    return {
        "packs": len(packs),
        "bytes": sum(_nbytes(v) for _k, v in packs),
        "evicted_total": _PACK_STATS["evicted"],
        "gc_evicted": _PACK_STATS.get("gc_evicted", 0),
        "cap_evicted": _PACK_STATS.get("cap_evicted", 0),
        "cap": pack_cache_cap(),
    }


def apply_pack_policy(cache, weights, policy):
    """Under 'lru1', evict other layers' sm_90a packs before a call. Return the count."""
    if policy != "lru1" or not cache:
        return 0
    sig = _weights_sig(weights)
    n = 0
    for k in [k for k in list(cache.keys()) if _is_packclass_key(k)]:
        trip = tuple(x for x in k if isinstance(x, tuple) and len(x) == 3)
        quad = tuple((x[1], x[3], x[2]) for x in k if isinstance(x, tuple) and len(x) == 4)
        if (trip or quad) and not (set(trip or quad) <= set(sig)):
            cache.pop(k, None)
            n += 1
    calls = cache.get(CALLS_MEMO_KEY)
    if isinstance(calls, dict) and n:
        wp = _wget(weights, "w_ap")
        cur = int(wp.data_ptr()) if wp is not None else None
        for fk in [fk for fk, ent in list(calls.items()) if isinstance(ent, dict) and ent.get("w_ptr") != cur]:
            calls.pop(fk, None)
    _PACK_STATS["evicted"] += n
    return n


def shared_geometries():
    with _LOCK:
        return [(k[0], k[1], k[2], k[3], workspace_bytes(k[1], k[3])) for k in _SHARED]


def _device_key(device):
    if device is None:
        try:
            import torch

            device = torch.cuda.current_device() if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            device = None
    d = str(device)
    return d[5:] if d.startswith("cuda:") else d


def _memoise_manifest(F):
    if getattr(F, "_read_manifest_unmemoised", None) is not None:
        return F
    orig_read, orig_archs = F._read_manifest, F.release_archs
    reads, archs = {}, {}
    lock = threading.Lock()

    def _read_manifest(build_dir=None):
        key = os.path.abspath(build_dir or F.BUILD_DIR)
        with lock:
            if key in reads:
                return reads[key]
        man = orig_read(build_dir)
        if man is not None:
            with lock:
                reads[key] = man
        return man

    def release_archs(build_dir=None):
        key = os.path.abspath(build_dir or F.BUILD_DIR)
        with lock:
            if key in archs:
                return set(archs[key])
        out = orig_archs(build_dir)
        if out:
            with lock:
                archs[key] = frozenset(out)
        return set(out)

    _read_manifest.__wrapped__ = orig_read
    release_archs.__wrapped__ = orig_archs
    release_archs.__doc__ = (orig_archs.__doc__ or "") + "  [opt_core shim: memoised per build directory.]"
    F._read_manifest_unmemoised, F._release_archs_unmemoised = orig_read, orig_archs
    F._read_manifest, F.release_archs = _read_manifest, release_archs
    return F


def _memoise_check(F):
    """Memoize the payload's check() so its bitwise self-test runs once per device and settings.

    A check that raises isn't cached, so a later call reruns it.
    """
    if getattr(F, "_check_unmemoised", None) is not None:
        return F
    orig = F.check
    memo = {}
    lock = threading.Lock()

    def check(device=None, *, gate=True, binding=None, cases="gate", verbose=False):
        dev = _device_key(device)
        key = (dev, bool(gate), str(cases), binding, bool(verbose))
        with lock:
            rep = memo.get(key)
            if rep is None and not gate:
                rep = memo.get((dev, True, str(cases), binding, bool(verbose)))
            if rep is None and binding is None:
                for k, v in memo.items():
                    if k[0] == dev and (k[1] or not gate) and k[2] == str(cases) and k[4] == bool(verbose):
                        rep = v
                        break
        if rep is not None:
            return rep
        rep = orig(device=device, gate=gate, binding=binding, cases=cases, verbose=verbose)
        with lock:
            memo[key] = rep
        return rep

    check.__doc__ = (
        orig.__doc__ or ""
    ) + "\n\n[opt_core shim: memoised per (device, gate, cases, binding, verbose); the original is _check_unmemoised.]"
    check.__wrapped__ = orig
    F._check_unmemoised = orig
    F._check_memo = memo
    F.check = check
    return F


def module(name):
    face()
    try:
        return importlib.import_module(_MODNAME + "." + name)
    except Exception as e:  # noqa: BLE001
        raise Unavailable("import:%s:%s" % (name, type(e).__name__), str(e))


def _cc_tuple(cc):
    if isinstance(cc, (tuple, list)) and len(cc) == 2:
        return (int(cc[0]), int(cc[1]))
    s = str(cc).strip()
    if "." in s:
        a, b = s.split(".", 1)
        return (int(a), int(b[:1] or 0))
    if s.isdigit() and len(s) >= 2:
        return (int(s[:-1]), int(s[-1]))
    raise ValueError(cc)


def admits(
    cc, dtype, c_z, c_hidden, n_tokens, direction="outgoing", residency=None, residual=False, batch=1, variant="fast"
):
    """Return None if the payload supports this call on compute capability `cc`, else the reason.

    Needs no torch or GPU.
    """
    try:
        cct = _cc_tuple(cc)
    except (TypeError, ValueError):
        return "cc_unsupported:%r" % (cc,)
    try:
        F = face()
    except Unavailable as e:
        return e.kind
    word = F.admits(
        cct,
        dtype,
        c_z,
        c_hidden,
        n_tokens,
        direction,
        residency=residency,
        residual=residual,
        batch=batch,
        variant=variant,
        build_dir=os.path.join(pkg_dir(), "build"),
    )
    if word is not None:
        return word
    arch = F.ARCH_OF_CC.get(cct)
    if F.DEVICE_CLASS.get(arch) not in device_classes():
        return "vectors:no_%s_class(%s carries expected bytes for %s)" % (
            F.DEVICE_CLASS.get(arch),
            ACTIVE_PKG,
            ",".join(device_classes()) or "-",
        )
    return None


def stamp_dirs(leaf="trimul_native"):
    """Return readable directories for cached self-test results as [(kind, path)], best first."""
    v = os.environ.get(STAMP_ENV)
    cands = []
    if v is not None:
        if v.strip().lower() in ("", "0", "off", "no", "false", "none"):
            return []
        cands.append(("env", os.path.join(v, leaf)))
    else:
        try:
            _cc_verdict_dir = importlib.import_module("opt_core.kernels.triattn.triattn_native")._verdict_dir
            d = _cc_verdict_dir()
            if d:
                cands.append(("triattn_root", os.path.join(os.path.dirname(os.path.abspath(d)), leaf)))
        except Exception:  # noqa: BLE001
            pass
        if os.environ.get("XDG_CACHE_HOME"):
            cands.append(("xdg", os.path.join(os.environ["XDG_CACHE_HOME"], "opt_core", leaf)))
        try:
            cands.append(("home", os.path.join(os.path.expanduser("~"), ".cache", "opt_core", leaf)))
        except Exception:  # noqa: BLE001
            pass
        try:
            import tempfile

            uid = os.getuid() if hasattr(os, "getuid") else 0
            cands.append(("tmp", os.path.join(tempfile.gettempdir(), "opt_core-uid%d" % uid, leaf)))
        except Exception:  # noqa: BLE001
            pass
    out = []
    for kind, d in cands:
        try:
            if kind == "tmp":
                root = os.path.dirname(d)
                os.makedirs(root, mode=0o700, exist_ok=True)
                st = os.stat(root)
                if (hasattr(os, "getuid") and st.st_uid != os.getuid()) or (st.st_mode & 0o022):
                    continue  # Skip a temp root owned by another user or writable by group or others.
            os.makedirs(d, exist_ok=True)
        except OSError:
            if not os.path.isdir(d):
                continue
        if os.path.isdir(d) and os.access(d, os.R_OK):
            out.append((kind, d))
    return out


def stamp_dir():
    for kind, d in stamp_dirs():
        if os.access(d, os.W_OK | os.X_OK):
            return d
    return None


def _stamp_dir_kind(path):
    for kind, d in stamp_dirs():
        if d == path:
            return kind
    return "-"


def stamp_facts(device=None, binding=None, cases="gate", digests=None):
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        idx = torch.cuda.current_device() if device is None else int(device)
        cc = "%d.%d" % tuple(torch.cuda.get_device_capability(idx))
        name = torch.cuda.get_device_name(idx)
        drv = None
        try:
            drv = int(torch.cuda.driver_version()) if hasattr(torch.cuda, "driver_version") else None
        except Exception:  # noqa: BLE001
            drv = None
        facts = collections.OrderedDict(
            [
                ("schema", STAMP_SCHEMA),
                ("sums_sha256", (digests or {}).get("SHA256SUMS") or _sha256(os.path.join(pkg_dir(), "SHA256SUMS"))),
                ("pkg", os.path.abspath(pkg_dir())),
                ("active_pkg", ACTIVE_PKG),
                ("payload_version", payload_version()),
                ("cc", cc),
                ("device_name", name),
                ("driver_version", drv),
                ("cuda_version", str(getattr(torch.version, "cuda", None))),
                ("torch", str(torch.__version__)),
                ("binding", binding or "auto"),
                ("cases", str(cases)),
                ("python", sys.version.split()[0]),
            ]
        )
        return facts
    except Exception:  # noqa: BLE001
        return None


def _stamp_key(facts):
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode("utf-8")).hexdigest()


def _stamp_path(sdir, facts):
    return os.path.join(sdir, "gate-%s.json" % _stamp_key(facts)[:24])


def stamp_read(sdir, facts):
    if not sdir or not facts:
        return None
    p = _stamp_path(sdir, facts)
    try:
        with open(p, encoding="utf-8") as fh:
            st = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(st, dict) or st.get("schema") != STAMP_SCHEMA or st.get("facts") != json.loads(json.dumps(facts)):
        return None
    st["_path"] = p
    return st


def stamp_write(sdir, facts, rep):
    if not sdir or not facts:
        return None
    p = _stamp_path(sdir, facts)
    body = collections.OrderedDict(
        [
            ("schema", STAMP_SCHEMA),
            ("facts", facts),
            ("written_utc", __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())),
            (
                "gate",
                {
                    k: rep.get(k)
                    for k in ("device_class", "arch", "gate", "cases", "units_loaded", "version")
                    if k in rep
                },
            ),
        ]
        + ([("record", rep["record"])] if isinstance(rep, dict) and "record" in rep else [])
    )
    tmp = "%s.%s.tmp" % (p, os.urandom(8).hex())
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            json.dump(body, fh, indent=1, default=str)
        os.replace(tmp, p)
        return p
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return None


GATE_CHUNK_BYTES = 128 << 20  # Memory budget per chunk of int64 temporaries when building self-test inputs.
_GATE_MEM = {"scopes": 0, "max_slab_bytes": 0, "cases_served": 0, "cache_evictions": 0, "released": 0}


def gate_memory_stats():
    return dict(_GATE_MEM)


def vectors_module(F=None):
    F = F if F is not None else face()
    return importlib.import_module(F.__name__.rsplit(".", 1)[0] + ".vectors")


def chunked_closed_form_inputs(V, chunk_bytes=GATE_CHUNK_BYTES):
    """Return a `closed_form_inputs` replacement that builds the same tensors in chunks to save memory."""

    def closed_form_inputs(case, device, weight_salt=0):
        import torch

        cz, ch, n, B = case["c_z"], case["c_hidden"], case["n"], case.get("batch", 1)
        dev = torch.device(device)
        f32z = case["form"] == "f32z"
        if case["form"] not in ("f32z", "bf16"):
            return V_orig(case, device, weight_salt=weight_salt)
        rows = max(1, int(chunk_bytes) // max(1, n * cz * 8 * 4))
        slab = min(rows, n) * n * cz * 8
        _GATE_MEM["max_slab_bytes"] = max(_GATE_MEM["max_slab_bytes"], slab)
        z = torch.empty(
            ((B, n, n, cz) if B > 1 else (n, n, cz)), dtype=(torch.float32 if f32z else torch.bfloat16), device=dev
        )
        j = torch.arange(n, dtype=torch.int64, device=dev).view(1, n, 1)
        c = torch.arange(cz, dtype=torch.int64, device=dev).view(1, 1, cz)
        for b in range(B):
            zb_out = z[b] if B > 1 else z
            for i0 in range(0, n, rows):
                i = torch.arange(i0, min(n, i0 + rows), dtype=torch.int64, device=dev).view(-1, 1, 1)
                r = 100 + (7 * i + 3 * j) % 155
                k = V._h(torch, i, j, c, 1 + 16 * b, dev) % (2 * r + 1) - r
                zb = k.to(torch.float32) / 128.0
                if f32z:
                    k2 = V._h(torch, i, j, c, 2 + 16 * b, dev) % 129 - 64
                    zb = zb + k2.to(torch.float32) * (2.0**-16)
                else:
                    zb = zb.to(torch.bfloat16)
                zb_out[i0 : i0 + rows] = zb
                del i, r, k, zb
        mask = None
        if case["mask"] == "tail3":
            m = torch.ones(n, n, dtype=torch.float32, device=dev)
            m[n - 3 :, :] = 0
            m[:, n - 3 :] = 0
            mask = m if B == 1 else m.unsqueeze(0).expand(B, n, n).contiguous()
        elif case["mask"] != "none":
            raise V.VectorsError("corrupt:mask=%s" % case["mask"])

        def mat(rows_, cols, salt):
            o = torch.arange(rows_, dtype=torch.int64, device=dev).view(rows_, 1)
            q = torch.arange(cols, dtype=torch.int64, device=dev).view(1, cols)
            return ((V._h(torch, o, q, 0, salt, dev) % 255) - 127).to(torch.float32) / 2048.0

        def vec(length, salt, base, scale):
            o = torch.arange(length, dtype=torch.int64, device=dev)
            return base + ((V._h(torch, o, 0, 0, salt, dev) % 65) - 32).to(torch.float32) / scale

        ws = 1000 * int(weight_salt)
        w = {
            "ln_in_w": vec(cz, 21 + ws, 1.0, 256.0),
            "ln_in_b": vec(cz, 22 + ws, 0.0, 512.0),
            "w_ag": mat(ch, cz, 11 + ws),
            "w_ap": mat(ch, cz, 12 + ws),
            "w_bg": mat(ch, cz, 13 + ws),
            "w_bp": mat(ch, cz, 14 + ws),
            "ln_out_w": vec(ch, 23 + ws, 1.0, 256.0),
            "ln_out_b": vec(ch, 24 + ws, 0.0, 512.0),
            "w_o": mat(cz, ch, 15 + ws),
            "w_og": mat(cz, cz, 16 + ws),
        }
        if case["form"] == "bf16":
            w = {k_: v_.to(torch.bfloat16) for k_, v_ in w.items()}
        return z, mask, w

    V_orig = V.closed_form_inputs
    closed_form_inputs._chunked = True
    return closed_form_inputs


class gate_memory_scope(object):
    """Limit device memory used by the self-test in face.check(gate=True)."""

    def __init__(self, F=None, chunk_bytes=GATE_CHUNK_BYTES):
        self.F = F
        self.chunk_bytes = chunk_bytes
        self.V = None
        self._saved = None
        self._last_case = None

    def __enter__(self):
        try:
            self.V = vectors_module(self.F)
        except (Unavailable, ImportError, AttributeError):
            self.V = None
            return self
        V = self.V
        self._saved = (V.closed_form_inputs, V._serve_case)
        orig_serve = V._serve_case
        scope = self

        def serve_case(F_, case, z, mask, w, cache):
            cid = case.get("id") if isinstance(case, dict) else None
            if cache and scope._last_case is not None and cid != scope._last_case:
                n_ = len(cache)
                # Clear only between cases, since some cases check that different weights can share a cache.
                cache.clear()
                _GATE_MEM["cache_evictions"] += n_
            scope._last_case = cid
            _GATE_MEM["cases_served"] += 1
            return orig_serve(F_, case, z, mask, w, cache)

        V.closed_form_inputs = chunked_closed_form_inputs(V, self.chunk_bytes)
        V._serve_case = serve_case
        _GATE_MEM["scopes"] += 1
        return self

    def __exit__(self, *exc):
        if self.V is not None and self._saved is not None:
            self.V.closed_form_inputs, self.V._serve_case = self._saved
        self._saved = None
        release_device_blocks()
        _GATE_MEM["released"] += 1
        return False


def release_device_blocks():
    """Run gc and return cached allocator blocks to the driver."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError, AttributeError):
        pass


def install(device=None, gate=True, binding=None, cases="gate", force_gate=False):
    """Verify, load and self-test the kernels once per process and device.

    A cached pass for the same payload, GPU and software versions skips the self-test, unless
    `force_gate` is set.
    """
    key = (str(device), bool(gate), cases, binding)
    with _LOCK:
        rep = _STATE["report"].get(key)
        if rep is not None and not force_gate:
            return rep
    import time as _time

    t_inst = _time.perf_counter()
    dig = verify_digests()
    F = face()
    facts = stamp = None
    wdir = None
    rdirs = []
    env_off = False
    if gate:
        facts = stamp_facts(device, binding, cases, dig)
        v = os.environ.get(STAMP_ENV)
        env_off = v is not None and v.strip().lower() in ("", "0", "off", "no", "false", "none")
        if facts is not None and not env_off:
            rdirs = stamp_dirs()
            if not force_gate:
                for _kind, d in rdirs:
                    stamp = stamp_read(d, facts)
                    if stamp is not None:
                        stamp["_kind"] = _kind
                        break
            wdir = next((d for _kind, d in rdirs if os.access(d, os.W_OK | os.X_OK)), None)
    run_gate = bool(gate) and stamp is None
    t_chk = _time.perf_counter()
    try:
        if run_gate:
            with gate_memory_scope(F):
                arch_rep = F.check(device=device, gate=run_gate, binding=binding, cases=cases)
        else:
            arch_rep = F.check(device=device, gate=run_gate, binding=binding, cases=cases)
    except F.Refusal as e:
        kind = e.kind
        if kind.startswith(("gate", "vectors", "bytes", "mismatch")):
            kind = "gate_failed:" + kind
        raise Unavailable(kind, getattr(e, "detail", "") or str(e))
    except (ImportError, OSError) as e:
        raise Unavailable("import:%s" % type(e).__name__, str(e))
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("DriverError", "LoadError", "Unresolvable"):
            raise Unavailable(
                "driver_unavailable:%s" % (str(e).split("->")[-1].strip().replace(" ", "_")[:80] or type(e).__name__),
                str(e),
            )
        raise
    cls = arch_rep.get("device_class")
    if cls not in device_classes():
        raise Unavailable(
            "vectors:no_%s_class" % cls, "the payload's vectors carry %s" % (",".join(device_classes()) or "-")
        )
    t_end = _time.perf_counter()
    rep = dict(arch_rep)
    rep.update(
        {
            "pkg": ACTIVE_PKG,
            "payload_version": payload_version(),
            "digests": len(dig),
            "module": _MODNAME,
            "gate_ran": run_gate,
            "gate_mem": gate_memory_stats(),
            "check_s": round(t_end - t_chk, 3),
            "gate_s": round(t_end - t_chk, 3) if run_gate else 0.0,
        }
    )
    if not gate:
        rep["verdict_stamp"] = "not_consulted"
    elif stamp is not None:
        rep["verdict_stamp"] = "hit"
        rep["verdict_stamp_path"] = stamp.get("_path")
        rep["verdict_stamp_dir_kind"] = stamp.get("_kind")
        rep["verdict_stamp_written_utc"] = stamp.get("written_utc")
        rep["gate_note"] = (
            "byte gate PASSED earlier on this installed tree / device / stack (verification stamp); this process: "
            "digests + cubin loads + load check"
        )
    elif env_off:
        rep["verdict_stamp"] = "disabled:env_off"
    elif facts is None:
        rep["verdict_stamp"] = "disabled:no_device_facts"
    elif wdir is None:
        rep["verdict_stamp"] = "disabled:cache_dir_unwritable"
    else:
        pth = stamp_write(wdir, facts, rep)
        rep["verdict_stamp"] = "written" if pth else "unwritable"
        rep["verdict_stamp_path"] = pth
        rep["verdict_stamp_dir_kind"] = _stamp_dir_kind(wdir)
    rep["install_s"] = round(_time.perf_counter() - t_inst, 3)
    with _LOCK:
        _STATE["report"][key] = rep
    return rep


def report(device=None):
    with _LOCK:
        for (dev, _g, _c, _b), rep in _STATE["report"].items():
            if dev == str(device):
                return rep
    return None


def pack(weights, cache=None, device=None):
    F = face()
    try:
        return F.pack_weights(weights, cache, device=device)
    except F.Refusal as e:
        raise Unavailable(e.kind, getattr(e, "detail", ""))


def _storages(weights):
    """Return the storages that back the weights.

    Hold storages, not tensors, since `p.data = other` rebinds a tensor to other memory.
    """
    return [t.untyped_storage() for t in weights.values() if hasattr(t, "untyped_storage")]


def _identity(weights):
    return tuple((k, t.data_ptr(), t.shape, t.dtype) for k, t in weights.items() if hasattr(t, "data_ptr"))


def _versions(weights):
    return [t._version for t in weights.values() if hasattr(t, "data_ptr") and not t.is_inference()]


def _sm80_key(z):
    return "trimul_native.ws", "sm_80", z.device.index, z.is_inference()


def _capture_cache(weights, z):
    """Return a separate cache for CUDA graph capture.

    A graph can outlive the shared caches, so packs it reuses from them are kept permanently.
    """
    _CAPTURED_WEIGHTS.update((s.data_ptr(), s) for s in _storages(weights))
    identity = _identity(weights)
    if identity not in _CAPTURED_WEIGHTS:
        for shared in _SHARED.values():
            for key, pack in [*shared.items(), *shared.get(_sm80_key(z), {}).items()]:
                if isinstance(pack, dict) and pack.get("_identity") == identity:
                    _CAPTURED_WEIGHTS[identity] = key, pack
    key, pack = _CAPTURED_WEIGHTS.get(identity, (None, None))
    if pack is None or pack["_versions"] != _versions(weights):
        return {}
    return {_sm80_key(z): {key: pack}} if key[0] == "_sm80_w" else {key: pack}


def _is_pack_of(key, weights):
    addresses = key[1][:10] if key[0] == "_sm80_w" else [part[0] for part in key[3:]]
    return set(addresses) <= {address for _, address, _, _ in _identity(weights)}


def _refresh_captured(pack):
    """Copy a new pack into the pack that CUDA graphs read, so they don't replay stale weights."""
    import torch

    _, kept = _CAPTURED_WEIGHTS.get(pack["_identity"], (None, None))
    if kept is not None:
        with torch.inference_mode():
            for name, t in pack.items():
                if torch.is_tensor(t) and t.data_ptr() != kept[name].data_ptr():
                    kept[name].copy_(t)
        kept["_versions"] = pack["_versions"]


def _hold_weights(cache, weights, z):
    """Keep the weights' memory alive for as long as their pack is cached.

    Packs are looked up by address, so reused memory would match the wrong weights.
    """
    # The payload keeps sm_80 packs here and never evicts them, so the cap below bounds them.
    sm80 = cache.get(_sm80_key(z), {})
    for d in (cache, sm80):
        key = next((k for k in reversed(list(d)) if _is_packclass_key(k) or k[0] == "_sm80_w"), None)
        newest = d.get(key)
        # After an interrupt, the newest pack may belong to another layer.
        if newest is not None and "_made_of" not in newest and _is_pack_of(key, weights):
            newest.update(_made_of=_storages(weights), _identity=_identity(weights), _versions=_versions(weights))
            _refresh_captured(newest)
    if len(sm80) > 2 * PACK_CACHE_CAP:
        sm80.clear()


def _record_stream(held, stream):
    if getattr(held, "is_cuda", False) is True and hasattr(held, "record_stream"):
        held.record_stream(stream)
    elif isinstance(held, (dict, list, tuple)):
        for part in list(held.values() if isinstance(held, dict) else held):
            _record_stream(part, stream)


def _note_stream(cache, z):
    import torch

    now = torch.cuda.current_stream(z.device), threading.get_native_id()
    # Wait for the previous call's stream. On a new thread, this also binds the CUDA context.
    if cache.last not in (None, now):
        cache.streams |= {cache.last[0], now[0]}
        cache.switched = True
        if not _is_capturing(cache.last[0]):  # Don't pull this stream into another stream's graph capture.
            now[0].wait_stream(cache.last[0])
        if now[0] != cache.last[0] and not now[1] == cache.last[1] == threading.main_thread().native_id:
            # Another thread may evict these buffers while this stream still reads them.
            _record_stream([v for k, v in list(cache.items()) if k != CALLS_MEMO_KEY], now[0])
    cache.last = now


def forward(
    z,
    mask=None,
    *,
    direction,
    weights,
    residual=False,
    cache=None,
    eps=1e-5,
    variant="fast",
    config=None,
    gate=True,
    binding=None,
    pack_policy=None,
):
    """Run triangle multiplication through the payload, installing it on first use.

    `z` is bf16, or fp32 under bf16 autocast.
    """
    import torch

    F = face()
    idx = z.device.index
    irep = install(device=idx, gate=gate, binding=binding)
    cfg = dict(config) if isinstance(config, dict) else {}
    use_caller = cfg.get("cache") == "caller"
    cfg = {
        k: v
        for k, v in cfg.items()
        if k in ("incoming_mode", "k1_cfg", "k3_cfg", "sm80_tiles", "cells", "f32_resident_ok")
    }
    # Key the payload's plan cache on the address of every weight, not just `w_ap`.
    cfg["addresses"] = tuple(t.data_ptr() for t in (_wget(weights, k) for k in F.WEIGHT_KEYS) if t is not None)
    if not irep.get("gate_ran", True):
        cfg["gate"] = False
    with _LOCK:  # Hold the lock through the call, since same-size calls share workspace buffers.
        capturing = not use_caller and z.is_cuda and torch.cuda.is_current_stream_capturing()
        if capturing:
            cache = _capture_cache(weights, z)
        elif not use_caller:  # Layers with the same device and shape share one cache.
            zs = z if z.dim() == 4 else z[None]
            cache = payload_cache(
                idx if idx is not None else 0, int(zs.shape[1]), int(zs.shape[-1]), int(weights["w_ap"].shape[0])
            )
            _note_stream(cache, z)
        evicted = apply_pack_policy(cache, weights, pack_policy_for(policy=pack_policy))
        _keys_before = _packclass_keys(cache)
        if isinstance(cache, _Cache):
            kind = z.shape, z.dtype, variant  # The payload may free its workspace when this changes.
            if (evicted and cache.switched) or kind != cache.kind:
                cache.join_streams()
            cache.kind, cache.switched = kind, cache.switched and bool(_keys_before)
        interrupted = True
        if variant != "fast":
            cfg["variant"] = variant
        try:
            out = F.serve(
                z,
                mask,
                direction=direction,
                weights=weights,
                residual=bool(residual),
                cache=cache,
                eps=eps,
                config=(cfg or None),
            )
            interrupted = False
            return out
        except F.Refusal as e:
            interrupted = False
            raise Unavailable(e.kind, getattr(e, "detail", ""))
        finally:
            if isinstance(cache, _Cache):
                if interrupted:  # The cache may be partly updated after an unexpected exception.
                    cache.clear()
                _hold_weights(cache, weights, z)
            if not capturing:
                after_call(cache, weights, _keys_before)


def _wget(weights, k):
    return weights.get(k) if isinstance(weights, dict) else getattr(weights, k, None)


def notices():
    with _LOCK:
        F = _STATE["face"]
    return list(F.notices()) if F is not None else []
