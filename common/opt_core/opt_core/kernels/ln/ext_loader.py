"""Load a prebuilt fused LayerNorm CUDA extension that runs on the current stream.

It is upstream's extension, built from patched sources with the same device code. Its outputs are
bit-identical to those of upstream's build, and it also supports CUDA graph capture. It only
approximates torch's native LayerNorm.
"""

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import sysconfig

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROWS_DIR = os.path.join(PKG_DIR, "rows", "fast_layernorm_ext")
ROW = "fast_layernorm_ext"
EXPECTED_SYMBOLS = (
    "forward_none_affine",
    "forward_with_bias_affine",
    "forward_with_weight_affine",
    "forward_with_both_affine",
    "backward_none_affine",
    "backward_with_bias_affine",
    "backward_with_weight_affine",
    "backward_with_both_affine",
)
UPSTREAM_SOURCE_SHA256 = {
    "layer_norm_cuda_kernel.cu": "ad75251f6fabbf59bbc83637a9600204c62a20c6ac563a742694bbfc8c0c180a",
    "layer_norm_cuda.cpp": "b03d995042fede126b1e36a8e9c9e73433a598f523ad914789d7aeaeb8ac842d",
    "compat.h": "24da65d5e0a58c6483abd60e7a6d6fca7e4abc9303f08c902975c77bdeacbc08",
    "type_shim.h": "824a0dfdb5bfb1316187b3a3f7c10c9b41496b97259ddf84c882152ccec66a7a",
}
PATCHED_CU_SHA256 = "fc1540b4410728ffd8c0b761fd4c3494290c5a6256e40d84a928f608c6cbbc36"
_STATE = {"modules": {}, "load_s": {}, "refused": {}}


class Unavailable(RuntimeError):
    """Raised when the extension cannot be used, with the reason in `kind`."""

    def __init__(self, kind):
        RuntimeError.__init__(self, "fast_layernorm_ext unavailable: %s" % kind)
        self.kind = kind


def present():
    return bool(_manifests())


def _manifests():
    """Map each prebuilt key to (manifest path, binary path, manifest)."""
    out = {}
    if not os.path.isdir(ROWS_DIR):
        return out
    for root, _dirs, files in os.walk(ROWS_DIR):
        if "manifest.json" not in files:
            continue
        p = os.path.join(root, "manifest.json")
        try:
            with open(p) as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            continue
        so = m.get("so") or m.get("file") or (m.get("name", "") + ".so" if m.get("name") else None)
        if not so or not os.path.isfile(os.path.join(root, so)):
            sos = [f for f in files if f.endswith(".so")]
            if len(sos) != 1:
                continue
            so = sos[0]
        tv = str(m.get("torch") or "")
        py = str(m.get("python") or "")
        if tv:
            key = "torch%s-cp%s" % (tv, "".join(py.split(".")[:2]) if py else "%d%d" % sys.version_info[:2])
        else:
            key = os.path.basename(root)
        out[key] = (p, os.path.join(root, so), m)
    return out


def stack_key(torch_version=None):
    """Return the prebuilt key `torch<version>-cp<xy>` for a torch version."""
    if torch_version is None:
        import torch

        torch_version = torch.__version__
    tag = sysconfig.get_config_var("SOABI") or ""
    py = "cp%d%d" % sys.version_info[:2]
    if tag.startswith("cpython-"):
        py = "cp" + tag.split("-")[1]
    return "torch%s-%s" % (str(torch_version), py)


def keys():
    return sorted(_manifests())


def key_for_stack(stack_word):
    """Return the prebuilt key whose torch version appears in `stack_word`, or None."""
    s = str(stack_word)
    for k in keys():
        tv = k.split("-")[0][len("torch") :]
        if ("torch" + tv) in s.replace(":", ":torch") or tv in s:
            return k
    return None


def manifest(key=None):
    ms = _manifests()
    if not ms:
        raise Unavailable("no_prebuilt")
    key = key or stack_key()
    if key not in ms:
        raise Unavailable("no_prebuilt:%s" % key)
    p, so, m = ms[key]
    m = dict(m)
    m["_key"] = key
    m["_so"] = so
    m["_module_name"] = m.get("module_name") or m.get("name") or os.path.splitext(os.path.basename(so))[0]
    return m


def available(key=None):
    """Return (True, key) if a verified prebuilt exists, else (False, reason)."""
    try:
        m = manifest(key)
        _check_digest(m)
        return True, m["_key"]
    except Unavailable as e:
        return False, e.kind


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_digest(m):
    so = m["_so"]
    if not os.path.isfile(so):
        raise Unavailable("no_prebuilt:%s(%s missing)" % (m["_key"], os.path.basename(so)))
    from opt_core.gates import binary_refusal  # noqa: PLC0415

    why = binary_refusal(so)
    if why:
        raise Unavailable("so_refused:%s(%s)" % (m["_key"], why))
    want = m.get("so_sha256")
    if want and _sha256(so) != want:
        raise Unavailable("so_digest:%s" % m["_key"])


def load(key=None):
    """Verify the binary, then load and cache the extension."""
    key = key or stack_key()
    mod = _STATE["modules"].get(key)
    if mod is not None:
        return mod
    if key in _STATE["refused"]:
        raise Unavailable(_STATE["refused"][key])
    import time

    t0 = time.time()
    try:
        m = manifest(key)
        _check_digest(m)
        import torch  # noqa: F401  # Load libtorch before the extension.

        name = m["_module_name"]
        try:
            loader = importlib.machinery.ExtensionFileLoader(name, m["_so"])
            spec = importlib.util.spec_from_file_location(name, m["_so"], loader=loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            from opt_core.oom import is_oom

            if is_oom(e): raise
            raise Unavailable("load:%s:%s" % (key, ("%s: %s" % (type(e).__name__, e))[:160].replace(" ", "_")))
        missing = [s for s in EXPECTED_SYMBOLS if not hasattr(mod, s)]
        if missing:
            raise Unavailable("symbols:%s" % ",".join(missing))
    except Unavailable as e:
        _STATE["refused"][key] = e.kind
        raise
    _STATE["modules"][key] = mod
    _STATE["load_s"][key] = round(time.time() - t0, 3)
    return mod


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, key=None):
    """Apply LayerNorm, casting weight and bias to x's dtype."""
    mod = load(key)
    ns = tuple(int(s) for s in normalized_shape)
    xc = x if x.is_contiguous() else x.contiguous()
    if weight is not None and weight.dtype != xc.dtype:
        weight = weight.to(xc.dtype)
    if bias is not None and bias.dtype != xc.dtype:
        bias = bias.to(xc.dtype)
    if weight is not None and bias is not None:
        out = mod.forward_with_both_affine(xc, ns, weight.contiguous(), bias.contiguous(), float(eps))
    elif weight is not None:
        out = mod.forward_with_weight_affine(xc, ns, weight.contiguous(), float(eps))
    elif bias is not None:
        out = mod.forward_with_bias_affine(xc, ns, bias.contiguous(), float(eps))
    else:
        out = mod.forward_none_affine(xc, ns, float(eps))
    return out[0]


def describe():
    out = {
        "present": present(),
        "rows_dir": os.path.relpath(ROWS_DIR, os.path.dirname(PKG_DIR)),
        "keys": keys(),
        "running_key": None,
        "loaded": sorted(_STATE["modules"]),
        "load_s": dict(_STATE["load_s"]),
        "refused": dict(_STATE["refused"]),
        "patched_cu_sha256": PATCHED_CU_SHA256,
        "upstream_source_sha256": dict(UPSTREAM_SOURCE_SHA256),
    }
    try:
        out["running_key"] = stack_key()
    except (ImportError, RuntimeError, AttributeError):
        pass
    for k in out["keys"]:
        try:
            m = manifest(k)
            out.setdefault("prebuilt", {})[k] = {
                "so": os.path.basename(m["_so"]),
                "so_sha256": (m.get("so_sha256") or "")[:16],
                "module": m["_module_name"],
                "torch": m.get("torch"),
                "cuda": m.get("cuda"),
                "archs": m.get("archs"),
            }
        except Unavailable as e:
            out.setdefault("prebuilt", {})[k] = {"error": e.kind}
    return out
