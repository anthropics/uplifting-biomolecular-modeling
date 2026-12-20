"""Python interface to the ESMFold2 triangle multiplication kernels.

Route structure (FlashPairformer fpf_trimul_v4 lineage, credited in src/ef2_trimul_v5.py): K1
computes gated projections, cuBLAS runs a batched matmul, and K3 applies LN, output projection, gate
and residual.

The input z [N, N, 256] must have N >= 16, which is not checked here.
"""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SRC = os.path.join(PKG, "src")
BIN = os.path.join(PKG, "bin")
KERNELS = ("v5", "v6", "k3cute", "k3v5")
ALLOW_UNSEALED_LNFOLD0 = False  # Allow an NVRTC build of k3v6 with `lnfold=False`, which has no prebuilt cubin.
ALLOW_WITHDRAWN_LNFOLD0 = False  # Older name for ALLOW_UNSEALED_LNFOLD0.
DEFAULT_V5 = dict(incnt=True, formtab=True, sigmoid=True, stagger=False, k3cute=False, lnfold=True)
DEFAULT_V6 = dict(incnt=True, formtab=True, sigmoid=True, stagger=False, k3cute=True, lnfold=True)
_MODS = {}
_INFO = dict(prebuilt={}, foreign_modules={}, cell=None)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _import(name, filename):
    """Import src/<filename> as `name`, or reuse a module of that name imported from elsewhere.

    Add the module to sys.modules so that ef2_trimul_v5 can import ef2_trimul_v6.
    """
    if name in _MODS:
        return _MODS[name]
    path = os.path.join(SRC, filename)
    if name in sys.modules and os.path.abspath(getattr(sys.modules[name], "__file__", "") or "") != os.path.abspath(
        path
    ):
        _INFO["foreign_modules"][name] = getattr(sys.modules[name], "__file__", "?")
        _MODS[name] = sys.modules[name]
        return _MODS[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _MODS[name] = mod
    return mod


def load(prebuilt=None):
    """Load the v5 and v6 modules and any compatible prebuilt K3 cubins.

    prebuilt=True requires the cubins. prebuilt=False skips them, so v6 compiles with NVRTC.
    """
    v6 = _import("ef2_trimul_v6", "ef2_trimul_v6.py")
    v5 = _import("ef2_trimul_v5", "ef2_trimul_v5.py")
    if prebuilt is not False and not _INFO["prebuilt"]:
        _load_prebuilt(v6, required=(prebuilt is True))
    return v5, v6


def prebuilt_manifest():
    p = os.path.join(BIN, "manifest.json")
    return json.loads(Path(p).read_text()) if os.path.exists(p) else None


def _load_prebuilt(v6, required):
    man = prebuilt_manifest()
    problems = []
    if man is None:
        problems.append("bin/manifest.json absent")
    elif not torch.cuda.is_available():
        problems.append("no CUDA device")
    else:
        cc = torch.cuda.get_device_capability()
        for ent in man.get("kernels", []):
            if ent.get("kernel") != "k3v6":
                continue
            key = (int(ent["fastsig"]), int(ent["lnfold"]))
            cub = os.path.join(BIN, ent["cubin"])
            if f"sm_{cc[0]}{cc[1]}" != ent["arch"].rstrip("a"):
                problems.append(f"{ent['cubin']}: device is sm_{cc[0]}{cc[1]}, cubin is {ent['arch']}")
                continue
            if not os.path.exists(cub) or _sha256(cub) != ent["cubin_sha256"]:
                problems.append(f"{ent['cubin']}: absent or sha256 differs from the manifest")
                continue
            if ent.get("cfg") and dict(ent["cfg"]) != dict(v6._CFG):
                problems.append(f"{ent['cubin']}: built with cfg {ent['cfg']} != module _CFG {v6._CFG}")
                continue
            if key in v6._STATE["kernels"]:
                continue
            v6._check_device()
            # cuModuleLoadData needs a current CUDA context.
            torch.cuda.init()
            torch.empty(1, device="cuda")
            kern = v6._Kernel(Path(cub).read_bytes(), "k3v6", v6._smem_bytes())
            v6._STATE["kernels"][key] = kern
            v6._STATE["compiles"].append(
                dict(fastsig=key[0], lnfold=key[1], smem=kern.smem, origin=f"prebuilt:{ent['cubin']}")
            )
            _INFO["prebuilt"][f"fastsig{key[0]}_lnfold{key[1]}"] = ent["cubin"]
    if required and (problems or len(_INFO["prebuilt"]) < 2):
        raise RuntimeError(
            "esmfold2_trimul: prebuilt k3v6 cubins not usable: "
            f"{problems or 'fewer than the 2 shipped builds (fastsig 0|1, lnfold 1) in the manifest'}"
        )
    _INFO["prebuilt_problems"] = problems
    return not problems


def cell(device=None):
    """Look up the GPU's Triton launch config once per process and return (cfg, key)."""
    if _INFO["cell"] is None:
        import triton

        cells = json.loads(Path(os.path.join(SRC, "ef2_w4_fpf_trimul_v4_cells.json")).read_text())
        cc = "%d.%d" % torch.cuda.get_device_capability(device)
        tmm = ".".join(triton.__version__.split(".")[:2])
        for key in (f"{cc}|{tmm}", f"{cc}|*", "*|*"):
            c = cells.get(key)
            if c:
                _INFO["cell"] = (dict(k1=dict(c["k1"]), k3=dict(c["k3"])), key)
                break
        if _INFO["cell"] is None:
            raise RuntimeError(f"esmfold2_trimul: no cell row for {cc}|{tmm}")
    return _INFO["cell"]


def pack_weights(norm_in_w, norm_in_b, p_in_w, g_in_w, norm_out_w, norm_out_b, p_out_w, g_out_w):
    """Pack the eight TriMul weights in the layouts K1 and K3 read."""
    for name, t, shape in (
        ("p_in_w", p_in_w, (512, 256)),
        ("g_in_w", g_in_w, (512, 256)),
        ("p_out_w", p_out_w, (256, 256)),
        ("g_out_w", g_out_w, (256, 256)),
        ("norm_in_w", norm_in_w, (256,)),
        ("norm_out_w", norm_out_w, (256,)),
    ):
        if tuple(t.shape) != shape:
            raise ValueError(f"esmfold2_trimul: {name} {tuple(t.shape)} (expected {shape})")
    bf = torch.bfloat16

    def f32(t):
        return t.detach().to(bf).float().contiguous()

    def b16(t):
        return t.detach().to(bf)

    return dict(
        ln_in_w=f32(norm_in_w),
        ln_in_b=f32(norm_in_b),
        ln_out_w=f32(norm_out_w),
        ln_out_b=f32(norm_out_b),
        wgT_in=b16(g_in_w).t().contiguous(),
        wpT_in=b16(p_in_w).t().contiguous(),
        wz=b16(p_out_w).contiguous(),
        wg_out=b16(g_out_w).contiguous(),
        C=int(g_out_w.shape[0]),
        CH=int(p_out_w.shape[1]),
    )


def forward(z, direction, mask, w, kernel="v6", out=None, levers=None, eps=1e-5, prebuilt=None):
    """Return z + TriMul(z) for z [N, N, 256] bf16."""
    v5, v6 = load(prebuilt=prebuilt)
    if direction not in ("outgoing", "incoming"):
        raise ValueError(f"esmfold2_trimul: direction {direction!r}")
    lv = dict(dict(v5=DEFAULT_V5, v6=DEFAULT_V6)[kernel] if kernel in ("v5", "v6") else DEFAULT_V6)
    if levers:
        lv.update(levers)
    if kernel not in ("v5", "v6"):
        raise ValueError(f"esmfold2_trimul: forward serves kernel 'v5' or 'v6' (K3 alone: k3_forward); got {kernel!r}")
    _check_lnfold(lv.get("lnfold", True), k3cute=bool(lv.get("k3cute")))
    cfg, _ = cell(z.device)
    return v5.trimul_v5_forward(
        z, direction == "outgoing", mask, w, cfg, eps=eps, residual=True, stock_round=False, out=out, levers=lv
    )


def planes(z, direction, mask, w, levers=None, eps=1e-5):
    """Run K1 and the matmul, returning (x [D, Np, Np], N, Np) for K3."""
    v5, _ = load()
    lv = dict(DEFAULT_V6)
    lv.update(levers or {})
    cfg, _ = cell(z.device)
    k1, k3 = v5._resolve_cfg(cfg)
    z3 = z.contiguous()
    N = z3.shape[0]
    D = int(w["wz"].shape[1])
    Np = v5._ceil_to(N, 16)
    m2 = None
    if mask is not None:
        m2 = mask.to(torch.float32) if mask.dtype == torch.bool else mask
        m2 = m2.reshape(N, N).contiguous()
    outgoing = direction == "outgoing"
    form = v5._form(Np, outgoing, lv, z3.device)
    trans = (form == "NT") != bool(outgoing)
    ab = torch.empty((2 * D, Np, Np), dtype=torch.bfloat16, device=z3.device)
    x = torch.empty((D, Np, Np), dtype=torch.bfloat16, device=z3.device)
    v5.launch_k1(z3, w, m2, ab, N, Np, k1, eps, trans, lv)
    v5.launch_bmm(ab, x, form)
    return x, N, Np


def _check_lnfold(lnfold, k3cute=True):
    if k3cute and not lnfold and not (ALLOW_UNSEALED_LNFOLD0 or ALLOW_WITHDRAWN_LNFOLD0):
        raise RuntimeError(
            "esmfold2_trimul v6.1: the k3v6 LNFOLD=0 build is not part of this package's sealed set (no cubin, no "
            "vectors); use lnfold=True (the configuration of record) or the Triton K3 (kernel='k3v5' / 'v5'), or set "
            "face.ALLOW_UNSEALED_LNFOLD0 = True to build it with NVRTC"
        )


def k3_forward(x, z, w, kernel="k3cute", out=None, fastsig=True, lnfold=True, eps=1e-5, prebuilt=None):
    """Run K3 alone on planes x [256, Np, Np], returning z plus the gated update."""
    _check_lnfold(lnfold, k3cute=(kernel == "k3cute"))
    v5, v6 = load(prebuilt=prebuilt)
    z3 = z.contiguous()
    N = z3.shape[0]
    Np = x.shape[1]
    if out is None:
        out = torch.empty_like(z3)
    if kernel == "k3cute":
        return v6.launch_k3(
            x, z3, w, out, N, Np, eps, fastsig=bool(fastsig), lnfold=bool(lnfold), residual=True, stock_round=False
        )
    if kernel == "k3v5":
        cfg, _ = cell(z.device)
        lv = dict(DEFAULT_V5)
        lv["sigmoid"] = bool(fastsig)
        lv["k3cute"] = False
        v5.launch_k3(x, z3, w, out, N, Np, dict(cfg["k3"]), True, False, eps, lv)
        return out
    raise ValueError(f"esmfold2_trimul: k3_forward serves 'k3cute' | 'k3v5', got {kernel!r}")


def reference_fp32(
    z, direction, mask, norm_in_w, norm_in_b, p_in_w, g_in_w, norm_out_w, norm_out_b, p_out_w, g_out_w, eps=1e-5
):
    """Compute z + TriMul(z) in fp32 with bf16-rounded weights, as a reference."""
    f = lambda t: t.detach().to(torch.bfloat16).float()
    zf = z.float()
    N = zf.shape[0]
    zn = torch.nn.functional.layer_norm(zf, (256,), f(norm_in_w), f(norm_in_b), eps)
    ab = (zn @ f(p_in_w).t()) * torch.sigmoid(zn @ f(g_in_w).t())
    if mask is not None:
        ab = ab * mask.reshape(N, N, 1).float()
    a, b = ab[..., :256], ab[..., 256:]
    if direction == "outgoing":
        x = torch.einsum("ikd,jkd->ijd", a, b)
    else:
        x = torch.einsum("kid,kjd->ijd", a, b)
    return zf + torch.sigmoid(zn @ f(g_out_w).t()) * (
        torch.nn.functional.layer_norm(x, (256,), f(norm_out_w), f(norm_out_b), eps) @ f(p_out_w).t()
    )


def describe():
    d = dict(
        package="esmfold2_trimul",
        generation="v6.1",
        version=Path(os.path.join(PKG, "VERSION")).read_text().strip()
        if os.path.exists(os.path.join(PKG, "VERSION"))
        else "?",
        kernels=KERNELS,
        src=SRC,
        prebuilt=dict(_INFO["prebuilt"]),
        prebuilt_problems=_INFO.get("prebuilt_problems"),
        foreign_modules=dict(_INFO["foreign_modules"]),
    )
    if "ef2_trimul_v6" in _MODS:
        d["v6"] = _MODS["ef2_trimul_v6"].describe()
    if "ef2_trimul_v5" in _MODS:
        d["v5"] = _MODS["ef2_trimul_v5"].describe()
    try:
        d["cell"] = cell()
    except Exception as e:
        d["cell"] = f"unresolved: {e}"
    return d


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(PKG, "tests"))
    import test_vectors

    sys.exit(test_vectors.main())
