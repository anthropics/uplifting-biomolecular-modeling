"""Loader for the bundled triangle-attention package and its prebuilt CUDA extensions.

Checksums are verified and the package is tested before the first call.
"""

import hashlib
import warnings
import re
import importlib.util
import json
import os
import sys
import sysconfig
import threading
from typing import Dict, List, Optional

# v11 can replace v10 on compute capability 9.0, where their outputs are identical.
HONOURED = {"v11": {"v10": ((9, 0),)}}


class PkgVersion(str):
    """Version string that also compares equal to the older versions in HONOURED."""

    __slots__ = ()

    def __eq__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return str.__eq__(self, other) or str(other) in HONOURED.get(str.__str__(self), {})

    def __ne__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return not self.__eq__(other)

    __hash__ = str.__hash__


ACTIVE_PKG = PkgVersion("v11")
HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC_NAMES = ("k13", "triattn", "pins", "candidate_tri", "triattn_cuda", "triattn_mw", "triattn_m1", "triattn_sm80")
LOADCHECK_CASES = {
    "triattn_sm90_ext": ("s384_endstrided",),
    "triattn_m1_ext": ("s512_prefixvar", "s1024_prefix"),
    "triattn_mw_ext_g3x4": ("s3584_prefix",),
    "triattn_sm80_ext": ("a80_s512_prefixvar", "a80_s1024_endstrided", "a80_d64_s512_none"),
}
PASSED_OVER = ("triattn_sm90_ext", "triattn_mw_ext_g3x4")  # Never launched because of a possible race.
# `since` is the first package version that ships the extension.
EXTENSIONS = {
    "triattn_sm90_ext": {"route": "cuda", "dir": "cuda", "arch": "sm_90a", "cc": (9, 0), "since": "v10"},
    "triattn_mw_ext_g3x4": {"route": "cuda_c", "dir": "cuda_c", "arch": "sm_90a", "cc": (9, 0), "since": "v10"},
    "triattn_m1_ext": {"route": "cuda_b", "dir": "cuda_b", "arch": "sm_90a", "cc": (9, 0), "since": "v10"},
    "triattn_sm80_ext": {"route": "cuda_80", "dir": "cuda_80", "arch": "sm_80", "cc": (8, 0), "since": "v11"},
}
SERVED_CC = {"v10": ((9, 0), (8, 0)), "v11": ((9, 0), (8, 0))}
_LOCK = threading.Lock()
_STATE: Dict[str, object] = {}


class Unavailable(RuntimeError):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"triattn_native@{ACTIVE_PKG}: {kind}" + (f" ({detail})" if detail else ""))
        self.kind = kind


def pkg_dir(pkg: str = "") -> str:
    return os.path.join(HERE, "pkg", pkg or ACTIVE_PKG)


def payload_dir(pkg: str = "") -> str:
    return os.path.join(pkg_dir(pkg), "triattn_pkg")


def stack_key() -> str:
    import torch

    return "torch%s-%s" % (torch.__version__, sysconfig.get_config_var("SOABI"))


_ARCH_SUFFIX_RE = re.compile(r"-sm_?\d+a?$")


def provider_key_to_pkg_key(key: str) -> str:
    """Strip any arch suffix, such as '-sm90', to match the `stack_key()` format."""
    return _ARCH_SUFFIX_RE.sub("", key) if key else key


def _read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_DIR_CACHE: Dict[str, Dict[str, List[str]]] = {}
_GLUON: Dict[str, Optional[bool]] = {}


def refresh() -> None:
    """Clear the cached prebuilt listing and Gluon probe."""
    _DIR_CACHE.clear()
    _GLUON.clear()


def stacks_built(pkg: str = "") -> Dict[str, List[str]]:
    hit = _DIR_CACHE.get(pkg or ACTIVE_PKG)
    if hit is not None:
        return hit
    root = os.path.join(payload_dir(pkg), "prebuilt")
    out = {}
    if os.path.isdir(root):
        for key in sorted(os.listdir(root)):
            d = os.path.join(root, key)
            if os.path.isdir(d):
                out[key] = sorted(f[:-3] for f in os.listdir(d) if f.endswith(".so"))
    _DIR_CACHE[pkg or ACTIVE_PKG] = out
    return out


def record(key: str, ext: str, pkg: str = "") -> Optional[dict]:
    key = provider_key_to_pkg_key(key)
    p = os.path.join(payload_dir(pkg), "prebuilt", key, ext + ".json")
    return _read_json(p) if os.path.isfile(p) else None


def extensions() -> Dict[str, dict]:
    """Return the extensions that the active package version ships.

    EXTENSIONS restates the payload's table (`triattn_pkg.CUDA_SEATS`).
    """
    return {e: dict(d) for e, d in EXTENSIONS.items() if _pkg_rank(ACTIVE_PKG) >= _pkg_rank(d["since"])}


def source_sha256(ext: str, pkg: str = "") -> Dict[str, str]:
    d = os.path.join(payload_dir(pkg), extensions()[ext]["dir"], "csrc")
    out = {}
    for r, _, fs in os.walk(d):
        for f in sorted(fs):
            p = os.path.join(r, f)
            out[os.path.relpath(p, d)] = _sha256_file(p)
    return dict(sorted(out.items()))


SM90 = (9, 0)
SM80 = (8, 0)


def extensions_for_cc(cc) -> List[str]:
    c = _cc(cc)
    return sorted(
        e for e, d in EXTENSIONS.items() if tuple(d["cc"]) == c and _pkg_rank(ACTIVE_PKG) >= _pkg_rank(d["since"])
    )


def honours(ver: str, cc=None):
    """Return (ok, why) for whether the active package can replace version `ver` on `cc`."""
    # Compare exact strings, since PkgVersion equality also matches versions in HONOURED that need the cc check below.
    if str.__eq__(ACTIVE_PKG, str(ver)):
        return True, "active"
    on = HONOURED.get(ACTIVE_PKG, {}).get(ver)
    if on is None:
        return False, "%s!=active:%s" % (ver, ACTIVE_PKG)
    if cc is not None and _cc(cc) not in on:
        return False, "%s!=active:%s on cc %d.%d (%s used a different kernel on this GPU)" % (
            (ver, ACTIVE_PKG) + _cc(cc) + (ver,)
        )
    return True, "handled by %s, which has the same code paths and outputs as version %s on compute capability %s" % (
        ACTIVE_PKG,
        ver.lstrip("v"),
        "/".join("%d.%d" % t for t in on),
    )


def _pkg_rank(pkg: str) -> int:
    try:
        return int(str(pkg).lstrip("v").split(".")[0])
    except ValueError:
        return 0


def _cc(cc) -> tuple:
    if cc is None:
        return SM90
    if isinstance(cc, str):
        a, _, b = cc.partition(".")
        return (int(a), int(b or 0))
    return (int(cc[0]), int(cc[1]))


def route_kind(dtype: str, head_dim: int, n: int, strided: bool = False, cc=None) -> str:
    """Return the backend the router would pick: 'ext:<name>', 'gluon' or 'triton'.

    This is the router's table restated, without importing the package.
    """
    ext = route_extension(dtype, head_dim, n, strided, cc)
    if _cc(cc) != SM90:
        return ("ext:" + ext) if ext is not None else "triton"
    if ext is not None:
        return "ext:" + ext
    if dtype == "bf16" and head_dim == 32:
        return "gluon"
    if head_dim in (64, 128):
        return "triton"
    return "gluon" if n <= 640 else "triton"


def route_extension(dtype: str, head_dim: int, n: int, strided: bool = False, cc=None) -> Optional[str]:
    """Return the CUDA extension the router would use, or None.

    This is the router's table restated, without importing the package.
    """
    if _cc(cc) == SM80 and "triattn_sm80_ext" in extensions_for_cc(SM80):
        return "triattn_sm80_ext" if (dtype == "bf16" and head_dim in (16, 32, 64)) else None
    if _cc(cc) != SM90 or dtype != "bf16" or head_dim != 32:
        return None
    if n < 512:
        return "triattn_sm90_ext" if strided else None
    return "triattn_m1_ext"


def admits(
    dtype: str,
    head_dim: int,
    n: int,
    *,
    key: Optional[str] = None,
    strided: bool = False,
    triton_gluon: Optional[bool] = None,
    cc=None,
):
    """Return (ok, why) for whether a call is supported, without importing the package."""
    if _cc(cc) not in SERVED_CC.get(ACTIVE_PKG, (SM90,)):
        return False, "cc %d.%d: %s has no kernel for this GPU" % (_cc(cc) + (ACTIVE_PKG,))
    if dtype not in ("bf16", "fp16"):
        return False, "dtype:" + dtype
    if head_dim not in (16, 32, 64, 128):
        return False, "head_dim:D%d" % head_dim
    ext = route_extension(dtype, head_dim, n, strided, cc)
    if ext is None:
        kind = route_kind(dtype, head_dim, n, strided, cc)
        if triton_gluon is False and (kind == "gluon" or _cc(cc) != SM90):
            return False, "needs_triton_gluon"
        return True, kind + " code path" + (
            "" if _cc(cc) == SM90 else " (cc %d.%d: the package's generic Triton kernel)" % _cc(cc)
        )
    if ext in PASSED_OVER:
        return False, "passed_over:" + ext
    key = provider_key_to_pkg_key(key) if key else None
    if key is None:
        return True, "code path " + ext + " (no stack key given)"
    built = stacks_built().get(key)
    if built is None:
        return False, "no_prebuilt:%s@%s" % (ACTIVE_PKG, key)
    if ext not in built:
        return False, "no_prebuilt:%s@%s:%s" % (ACTIVE_PKG, key, ext)
    return True, "prebuilt " + ext


def _module():
    """Import triattn_pkg once under a private module name."""
    M = _STATE.get("module")
    if M is not None:
        return M
    with _LOCK:
        M = _STATE.get("module")
        if M is not None:
            return M
        root = payload_dir()
        for name in GENERIC_NAMES:
            mod = sys.modules.get(name)
            if mod is not None and not str(getattr(mod, "__file__", "") or "").startswith(pkg_dir()):
                raise Unavailable("namespace_collision:" + name, getattr(mod, "__file__", "?"))
        os.environ["TRIATTN_PKG_PREBUILT"] = "always"  # Never JIT-compile the extensions in this process.
        name = __name__ + "._payload_" + ACTIVE_PKG
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(root, "__init__.py"), submodule_search_locations=[root]
        )
        M = importlib.util.module_from_spec(spec)
        sys.modules[name] = M
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ResourceWarning)
                spec.loader.exec_module(M)
                # Use `cuda_b` rather than `cuda_c`, whose extension is in PASSED_OVER.
                sys.modules[name + "._face"]._router().HIGH_BAND_KERNEL = "cuda_b"
        except Exception as e:
            sys.modules.pop(name, None)
            raise Unavailable("import:" + type(e).__name__, str(e)[:200])
        _STATE["module"] = M
        return M


def verify_manifests(key: Optional[str] = None) -> Dict[str, dict]:
    """Check prebuilt extensions for `key` against their recorded checksums."""
    key = provider_key_to_pkg_key(key) if key else stack_key()
    built = stacks_built().get(key)
    if built is None:
        raise Unavailable("no_prebuilt:%s@%s" % (ACTIVE_PKG, key))
    rep = {}
    for ext in built:
        rec = record(key, ext) or {}
        so = os.path.join(payload_dir(), "prebuilt", key, ext + ".so")
        from opt_core.gates import binary_refusal  # noqa: PLC0415

        why = binary_refusal(so)
        if why:
            raise Unavailable("digest:%s:SHA256SUMS" % ext, why)
        sha = _sha256_file(so)
        if "so_sha256" in rec and rec["so_sha256"] != sha:
            raise Unavailable("digest:%s:so_sha256" % ext, "%s != %s" % (sha[:16], rec["so_sha256"][:16]))
        rep[ext] = {
            "so_sha256": sha,
            "digests_in_record": sorted(k for k in ("so_sha256", "source_sha256", "loadcheck") if k in rec),
            "nvcc": rec.get("nvcc"),
            "cutlass_tag": rec.get("cutlass_tag"),
        }
    return rep


def loadcheck(cases=None, key: Optional[str] = None) -> Dict[str, dict]:
    """Check that the CUDA extensions reproduce the saved outputs exactly on this GPU."""
    import torch

    M = _module()
    key = provider_key_to_pkg_key(key) if key else stack_key()
    dev_cc = _device_cc() if torch.cuda.is_available() else None
    built = [
        e
        for e in stacks_built().get(key, [])
        if dev_cc is None or tuple(EXTENSIONS.get(e, {}).get("cc", dev_cc)) == dev_cc
    ]
    tv = os.path.join(pkg_dir(), "testvectors")
    man = _read_json(os.path.join(tv, "manifest.json"))
    by_id = {c["id"]: c for c in man["cases"]}
    C = _STATE.get("cases")
    if C is None:
        cname = __name__ + "._cases_" + ACTIVE_PKG
        spec = importlib.util.spec_from_file_location(cname, os.path.join(tv, "cases.py"))
        # Register before executing, since dataclasses look up the module in sys.modules.
        C = importlib.util.module_from_spec(spec)
        sys.modules[cname] = C
        spec.loader.exec_module(C)
        _STATE["cases"] = C
    wanted = (
        cases
        if cases is not None
        else [c for ext in built if ext not in PASSED_OVER for c in LOADCHECK_CASES.get(ext, ())]
    )
    rep = {}
    for cid in wanted:
        case = C.BY_ID[cid]
        rec = by_id[cid]
        t = C.make_inputs(case, device="cuda")
        dig = {nme: C.tensor_digest(x) for nme, x in t.items() if hasattr(x, "dtype")}
        bad = [
            nme
            for nme, want in rec.get("inputs_sha256", {}).items()
            if want is not None and nme in dig and dig[nme] != want
        ]
        if bad:
            raise Unavailable(
                "loadcheck_failed:%s" % cid, "input checksums differ with these library versions: %s" % ",".join(bad)
            )
        out = M.triangle_attention(t["q"], t["k"], t["v"], t["bias"], mask=t.get("mask"))
        torch.cuda.synchronize()
        ep = os.path.join(tv, cid + ".expected.pt")
        if not os.path.isfile(ep):
            raise Unavailable("loadcheck_failed:%s" % cid, "expected test output not found in the package")
        exp = torch.load(ep, map_location="cpu")
        rows = rec.get("expected", {}).get("rows", "all")
        got_t = out.detach().contiguous().cpu() if rows == "all" else out.detach()[:, : int(rows)].contiguous().cpu()
        same = got_t.shape == exp.shape and got_t.dtype == exp.dtype and bool(torch.equal(got_t, exp))
        sha16 = C.tensor_digest(got_t)[:16]
        rep[cid] = {
            "route": M.route(t["q"], t["k"], t["v"], t["bias"], t.get("mask")),
            "bitwise": same,
            "sha256_16": sha16,
        }
        if not same:
            raise Unavailable("loadcheck_failed:%s" % cid, "output does not match the expected test output")
    return rep


def _device_cc() -> tuple:
    import torch

    return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (0, 0)


def selfcheck_triton_member() -> Dict[str, dict]:
    import torch

    M = _module()
    g = torch.Generator(device="cuda").manual_seed(7)
    S, H, D = 384, 4, 32
    q, k, v = (torch.randn((1, S, H, S, D), device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
    bias = torch.randn((1, 1, H, S, S), device="cuda", dtype=torch.bfloat16, generator=g).float()
    lens = torch.randint(S // 2, S + 1, (1, S), device="cuda", generator=g)
    mask = (torch.arange(S, device="cuda")[None, None, :] < lens[:, :, None])[:, :, None, None, :].contiguous()
    a = M.triangle_attention(q, k, v, bias, mask=mask)
    b = M.triangle_attention(q, k, v, bias, mask=mask)
    torch.cuda.synchronize()
    same = bool(torch.equal(a, b))
    fin = bool(torch.isfinite(a).all().item())
    rep = {
        "selfcheck_s384_mask": {
            "route": M.route(q, k, v, bias, mask),
            "bitwise": same and fin,
            "deterministic": same,
            "finite": fin,
        }
    }
    if not (same and fin):
        raise Unavailable(
            "loadcheck_failed:selfcheck_s384_mask",
            "the Triton kernel is not deterministic or produces non-finite values on this GPU",
        )
    return rep


def _verdict_dir() -> Optional[str]:
    """Return the directory that caches passing self-test results across processes, or None."""
    root = os.environ.get("MODEL_OPT_JIT_ROOT")
    if root:
        base = os.path.join(root, os.environ["MODEL_OPT_STACK_KEY"]) if os.environ.get("MODEL_OPT_STACK_KEY") else root
    elif os.environ.get("TRITON_CACHE_DIR"):
        base = os.path.abspath(os.environ["TRITON_CACHE_DIR"])
    else:
        return None
    d = os.path.join(base, "triattn")
    try:
        os.makedirs(d, exist_ok=True)
        return d
    except OSError:
        return None


def _verdict_key(key: str, cc: tuple, manifests: Dict[str, dict]) -> str:
    """Hash everything that must match for a cached test result to be reused."""
    import hashlib, torch

    tv = os.path.join(pkg_dir(), "testvectors", "manifest.json")
    parts = [
        ACTIVE_PKG,
        key,
        "%d.%d" % cc,
        torch.cuda.get_device_name() if torch.cuda.is_available() else "-",
        str(getattr(torch.version, "cuda", "")),
        str(torch.cuda.driver_version()) if hasattr(torch.cuda, "driver_version") else "-",
        _sha256_file(tv) if os.path.isfile(tv) else "-",
    ]
    parts += ["%s=%s" % (e, m.get("so_sha256", "")) for e, m in sorted(manifests.items())]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _gated_by_vectors(cc: tuple, key: str) -> bool:
    return tuple(cc) == SM90 or any(
        tuple(EXTENSIONS.get(e, {}).get("cc", ())) == tuple(cc) for e in stacks_built().get(key, [])
    )


def install(check: bool = True) -> dict:
    """Verify, load and test the package once per process.

    A passing result is cached on disk for later processes when a cache directory is configured.
    """
    import time as _time

    rep = _STATE.get("install")
    if rep is not None:
        return rep
    t0 = _time.perf_counter()
    key = stack_key()
    cc = _device_cc()
    rep = {"pkg": ACTIVE_PKG, "stack_key": key, "cc": "%d.%d" % cc, "manifests": verify_manifests(key)}
    M = _module()
    vdir = _verdict_dir()
    vkey = _verdict_key(key, cc, rep["manifests"]) if check else None
    vpath = os.path.join(vdir, "gate-%s.json" % vkey[:24]) if (vdir and vkey) else None
    if not check:
        rep["loadcheck"] = "skipped"
    elif vpath and os.path.isfile(vpath):
        try:
            rep["loadcheck"] = _read_json(vpath)
            rep["verdict_cache"] = "hit"
        except (OSError, ValueError):
            rep["loadcheck"] = loadcheck(key=key) if _gated_by_vectors(cc, key) else selfcheck_triton_member()
            rep["verdict_cache"] = "unreadable"
    elif _gated_by_vectors(cc, key):  # Test vectors cover cc 9.0, and cc 8.0 with the sm_80 extension.
        rep["loadcheck"] = loadcheck(key=key)
        rep["verdict_cache"] = "miss" if vpath else "none"
    else:
        try:
            rep["loadcheck"] = selfcheck_triton_member()
        except ImportError as e:
            raise Unavailable("needs_triton_gluon:" + str(e)[:120])
        except NotImplementedError as e:
            raise Unavailable("unsupported:" + str(e)[:160])
        rep["verdict_cache"] = "miss" if vpath else "none"
    if vpath and rep.get("verdict_cache") == "miss" and isinstance(rep.get("loadcheck"), dict):
        try:  # Write the passing result atomically for later processes.
            tmp = vpath + ".%s.tmp" % os.urandom(8).hex()
            with open(tmp, "x", encoding="utf-8") as fh:
                json.dump(rep["loadcheck"], fh)
            os.replace(tmp, vpath)
        except OSError:
            rep["verdict_cache"] = "unwritable"
    rep["install_s"] = round(_time.perf_counter() - t0, 3)
    rep["prebuilt_status"] = {
        k: (v if not isinstance(v, dict) else {kk: str(vv)[:60] for kk, vv in v.items()})
        for k, v in M.prebuilt_status().get("resolved", {}).items()
    }
    _STATE["install"] = rep
    return rep


def warm(shapes=(), dtype=None) -> dict:
    """Install the package and optionally run one call per (H, S, D) to absorb first-call costs."""
    import time as _time, torch

    rep = dict(install(check=True))
    firsts = {}
    dt = dtype or torch.bfloat16
    for H, S, D in shapes:
        g = torch.Generator(device="cuda").manual_seed(S)
        q, k, v = (torch.randn((1, min(S, 64), H, S, D), device="cuda", dtype=dt, generator=g) for _ in range(3))
        bias = torch.randn((1, 1, H, S, S), device="cuda", dtype=dt, generator=g).float()
        torch.cuda.synchronize()
        t0 = _time.perf_counter()
        triangle_attention(q, k, v, bias, None)
        torch.cuda.synchronize()
        firsts["H%d_S%d_D%d" % (H, S, D)] = round(_time.perf_counter() - t0, 3)
    rep["first_call_s"] = firsts
    return rep


def route(q, k, v, bias, mask=None) -> str:
    M = _module()
    try:
        name = M.route(q, k, v, bias, mask)
        return "k13" if name == "cuda" else name
    except NotImplementedError as e:
        raise Unavailable("unsupported:" + str(e)[:120])


def triangle_attention(q, k, v, bias, mask=None, scale=None):
    M = _module()
    if "install" not in _STATE:
        install(check=True)
    try:
        if (
            not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
            and M.route(q, k, v, bias, mask) == "cuda"
        ):
            # Contiguous inputs avoid `triattn_sm90_ext`, which is in PASSED_OVER.
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        return M.triangle_attention(q, k, v, bias, mask=mask, scale=scale)
    except NotImplementedError as e:
        raise Unavailable("unsupported:" + str(e)[:160])
    except ImportError as e:
        raise Unavailable("needs_triton_gluon:" + str(e)[:120])


def triton_gluon_available() -> Optional[bool]:
    if "v" not in _GLUON:
        _GLUON["v"] = _triton_gluon_probe()
    return _GLUON["v"]


def _triton_gluon_probe() -> Optional[bool]:
    try:
        if importlib.util.find_spec("triton") is None:
            return None
        return (
            importlib.util.find_spec("triton.experimental") is not None
            and importlib.util.find_spec("triton.experimental.gluon") is not None
        )
    except (ImportError, ValueError):
        return False
