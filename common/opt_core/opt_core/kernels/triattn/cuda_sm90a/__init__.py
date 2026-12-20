"""Triangle-attention forward as a custom CUDA kernel for sm_90a (H100/H200).

Follows the cuEquivariance `triangle_attention` call convention, with q, k, v as [B, N, H, S, D]
bf16 (D = 32), bias as [B, 1, H, S, S] and an optional bool mask [B, N, 1, 1, S] where True means
attend. Results are close to cuEquivariance's but not bitwise equal. The first call in a process
allocates scratch, so that call cannot be captured in a CUDA graph.

With a mask, a pair row with no attended key attends uniformly to all S keys (mean of v), as
cuEquivariance does.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

__all__ = [
    "attn", "install", "report", "build_ext", "stack_key", "Refused", "COUNTS", "PROVIDER", "reference",
    "stage_bias", "loadcheck_cases",
]
__version__ = "1.2.0"

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
_INSTALL_REPORT: Dict[str, Any] = {}
EXT_NAME = "triattn_cuda_sm90"
PROVIDER = {
    "name": "triattn_cuda",
    "label": "TIER2",
    "kv_pad": 1,
    "wants_kv_len": False,
    "out_layouts": ("bnhsd", "bhnsd", "bnshd"),
    "accepts_out": True,
}


class Refused(NotImplementedError):
    """Raised when the kernel does not support this environment or input."""


class _Counts(dict):
    """Counters of slow paths. Reading them synchronizes with the GPU."""

    def _sync(self):
        tiles = rows = 0
        for b in _FIX.values():
            c = b[:2].tolist()
            tiles += int(c[0])
            rows += int(c[1])
        dict.__setitem__(self, "fix_tiles", tiles)
        dict.__setitem__(self, "list_rowgroups", rows)

    def __getitem__(self, k):
        self._sync()
        return dict.__getitem__(self, k)

    def get(self, k, d=None):
        self._sync()
        return dict.get(self, k, d)

    def items(self):
        self._sync()
        return dict.items(self)

    def __iter__(self):
        self._sync()
        return dict.__iter__(self)

    def __repr__(self):
        self._sync()
        return dict.__repr__(self)

    def copy(self):
        self._sync()
        return dict(dict.items(self))


COUNTS = _Counts(copy=0, fix_tiles=0, list_rowgroups=0, calls=0)
# Per-device int32 scratch: [0:2] counters, [2] per-call tile count, [3:] tiles to recompute.
_FIX: Dict[Any, torch.Tensor] = {}
PRESIZE_TOKENS = 4096  # Token count (N = S) that the scratch buffer is presized for, at B * H = 8.


def stack_key() -> str:
    """Return 'torch<version>-<SOABI>-sm<major><minor>' for this process."""
    cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    return f"torch{torch.__version__}-{sysconfig.get_config_var('SOABI')}-sm{cc[0]}{cc[1]}"


def _sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def source_sha256() -> Dict[str, str]:
    d = os.path.join(_HERE, "csrc")
    return {fn: _sha(os.path.join(d, fn)) for fn in sorted(os.listdir(d)) if fn.endswith((".cu", ".h", ".cuh"))}


NVCC_FLAGS = [
    "-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr",
    "-DNDEBUG", "-Xptxas", "-v",
]


def build_ext(build_dir: Optional[str] = None, verbose: bool = False):
    """Build the extension with nvcc and import it."""
    import shutil, tempfile
    from torch.utils.cpp_extension import load

    bdir = build_dir or tempfile.mkdtemp(prefix="ptx_ext_")
    os.makedirs(bdir, exist_ok=True)
    stage = os.path.join(bdir, "protenix_fpf_triattn_cuda", "csrc")
    if os.path.exists(stage):
        shutil.rmtree(stage)
    shutil.copytree(os.path.join(_HERE, "csrc"), stage)
    pmap = f"-ffile-prefix-map={bdir}/="
    return load(
        name=EXT_NAME,
        sources=[os.path.join(stage, "triattn_mw.cu")],
        extra_include_paths=[stage],
        extra_cuda_cflags=list(NVCC_FLAGS) + ["-Xcompiler", pmap],
        extra_cflags=["-O3", "-std=c++17", pmap],
        verbose=verbose,
        build_directory=bdir,
    )


def _load_so(path: str, name: str = EXT_NAME):
    loader = importlib.machinery.ExtensionFileLoader(name, path)
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def prebuilt_dir(root: Optional[str] = None) -> str:
    return os.path.join(root or os.path.join(_HERE, "prebuilt"), stack_key())


def install(prebuilt_root: Optional[str] = None, allow_build: bool = False) -> Dict[str, Any]:
    """Load and verify the prebuilt extension once per process, or raise `Refused`.

    `allow_build=True` builds with nvcc when `stack_key()` has no prebuilt manifest.
    """
    global _EXT
    if _EXT is not None:
        return _INSTALL_REPORT
    if not torch.cuda.is_available():
        raise Refused("triattn_cuda: CUDA is not available")
    cc = torch.cuda.get_device_capability()
    if cc != (9, 0):
        raise Refused(
            f"triattn_cuda: compute capability {cc[0]}.{cc[1]}: the kernel is built for sm_90a (H100/H200) only"
        )
    t0 = time.time()
    rep: Dict[str, Any] = {"stack_key": stack_key(), "route": None}
    pdir = prebuilt_dir(prebuilt_root)
    mod = None
    man_path = os.path.join(pdir, "manifest.json")
    if os.path.exists(man_path):
        man = json.loads(Path(man_path).read_text())
        so = os.path.join(pdir, man["so"])
        checks = {"so_exists": os.path.exists(so)}
        if checks["so_exists"]:
            from opt_core.gates import binary_refusal  # noqa: PLC0415

            why = binary_refusal(so)
            if why:
                raise Refused(f"triattn_cuda: cannot use prebuilt binary {so}: {why}")
            checks["so_sha256"] = _sha(so) == man["so_sha256"]
        checks["torch"] = torch.__version__ == man["torch"]
        checks["cuda"] = torch.version.cuda == man["cuda"]
        rep["prebuilt"] = {
            "dir": pdir,
            "checks": checks,
            "built_utc": man.get("built_utc"),
            "so_sha256": man.get("so_sha256"),
        }
        if not all(checks.values()):
            raise Refused(f"triattn_cuda: prebuilt at {pdir} does not match this process: {json.dumps(checks)}")
        try:
            mod = _load_so(so, man.get("module_name", EXT_NAME))
        except Exception as e:  # noqa: BLE001
            raise Refused(f"triattn_cuda: loading {so} failed: {e!r}") from e
        rep["route"] = "prebuilt"
    elif allow_build:
        mod = build_ext()
        rep["route"] = "built (allow_build=True)"
    else:
        raise Refused(f"triattn_cuda: no prebuilt extension found for {stack_key()} in {os.path.dirname(pdir)}")
    for sym in ("fwd", "stage_bias", "stage_mask", "fix_elems", "smem_bytes"):
        if not hasattr(mod, sym):
            raise Refused(f"triattn_cuda: extension is missing symbol {sym}")
    _EXT = mod
    sc = _loadcheck(pdir, required=(rep["route"] == "prebuilt"))
    rep["loadcheck"] = sc
    if not sc["ok"]:
        _EXT = None
        raise Refused(f"triattn_cuda: load-check failed: {sc}")
    # Presize the scratch for PRESIZE_TOKENS so CUDA graph capture need not grow it.
    dev = torch.device("cuda", torch.cuda.current_device())
    _fix_buffer(dev, int(_EXT.fix_elems(1, PRESIZE_TOKENS, 8, PRESIZE_TOKENS)))
    rep["scratch_presized_tokens"] = PRESIZE_TOKENS
    rep["scratch_bytes"] = int(_FIX[dev].numel()) * 4
    rep["load_s"] = round(time.time() - t0, 2)
    _INSTALL_REPORT.clear()
    _INSTALL_REPORT.update(rep)
    return _INSTALL_REPORT


def loadcheck_cases(device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(20260911)

    def rnd(*sh, s=1.0):
        return torch.randn(*sh, generator=g) * s

    cases = []
    B, N, H, S, D = 1, 7, 2, 200, 32
    q, k, v = (rnd(B, N, H, S, D).to(torch.bfloat16) for _ in range(3))
    bias = rnd(B, 1, H, S, S, s=2.0)
    cases.append(dict(name="nomask_S200", q=q, k=k, v=v, bias=bias, mask=None))
    B, N, H, S = 2, 5, 2, 150
    q, k, v = (rnd(B, N, H, S, D).to(torch.bfloat16) for _ in range(3))
    bias = rnd(B, 1, H, S, S, s=3.0).to(torch.bfloat16)
    mask = torch.ones(B, N, 1, 1, S, dtype=torch.bool)
    mask[0, :, 0, 0, 131:] = False
    mask[1, 2, 0, 0, 40:77] = False
    mask[1, 4, 0, 0, :] = False
    cases.append(dict(name="mask_B2_S150", q=q, k=k, v=v, bias=bias, mask=mask))
    B, N0, H, S = 1, 9, 2, 260
    q0, k0, v0 = (rnd(B, N0, H, S, D).to(torch.bfloat16) for _ in range(3))
    bias = rnd(B, 1, H, S, S, s=12.0)
    mask = (torch.arange(S) < 225)[None, None, None, None, :].expand(B, 4, 1, 1, S).contiguous()
    cases.append(dict(name="rows2to6_S260_prefix", q=q0[:, 2:6], k=k0[:, 2:6], v=v0[:, 2:6], bias=bias, mask=mask))
    out = []
    for c in cases:
        out.append({kk: (vv.to(device) if isinstance(vv, torch.Tensor) else vv) for kk, vv in c.items()})
    return out


def _loadcheck(pdir: str, required: bool = True) -> Dict[str, Any]:
    ref_path = os.path.join(pdir, "loadcheck.pt")
    if not os.path.exists(ref_path):
        if required:
            return {"ok": False, "expected": None, "cases": {}, "mode": f"missing {ref_path}"}
        ref_path = None
    cases = loadcheck_cases()
    res: Dict[str, Any] = {"expected": ref_path, "cases": {}}
    ok = True
    baked = torch.load(ref_path, map_location="cuda") if ref_path else None
    for c in cases:
        o = attn(c["q"], c["k"], c["v"], c["bias"], mask=c["mask"])
        r32 = reference(c["q"], c["k"], c["v"], c["bias"], c["mask"])
        err = (o.float() - r32).abs().max().item()
        entry = {"max_abs_vs_fp32": err, "finite": bool(torch.isfinite(o.float()).all())}
        good = entry["finite"] and err < 2e-2
        if baked is not None:
            entry["bitwise"] = bool(c["name"] in baked and torch.equal(o, baked[c["name"]]))
            good = good and entry["bitwise"]
        entry["ok"] = good
        ok = ok and good
        res["cases"][c["name"]] = entry
    res["ok"] = ok
    res["mode"] = (
        "bitwise vs loadcheck.pt + fp32 bound"
        if baked is not None
        else "fp32 bound only (no loadcheck.pt for this environment)"
    )
    return res


def report() -> Dict[str, Any]:
    """Return the install record and slow-path counters for this process."""
    r = {"unit": __name__, "version": __version__, "pid": os.getpid(), "installed": _EXT is not None}
    r.update(
        {
            k: _INSTALL_REPORT.get(k)
            for k in ("stack_key", "route", "load_s", "scratch_presized_tokens", "scratch_bytes")
        }
    )
    if "prebuilt" in _INSTALL_REPORT:
        r["so_sha256"] = _INSTALL_REPORT["prebuilt"].get("so_sha256")
    if "loadcheck" in _INSTALL_REPORT:
        r["loadcheck_ok"] = _INSTALL_REPORT["loadcheck"].get("ok")
        r["loadcheck_mode"] = _INSTALL_REPORT["loadcheck"].get("mode")
    r["counts"] = COUNTS.copy() if _EXT is not None else dict(dict.items(COUNTS))
    return r


def bake_loadcheck(path: str) -> Dict[str, str]:
    outs = {c["name"]: attn(c["q"], c["k"], c["v"], c["bias"], mask=c["mask"]).cpu() for c in loadcheck_cases()}
    torch.save(outs, path)
    return {
        k: hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16] for k, v in outs.items()
    }


def _ext():
    if _EXT is None:
        install()
    return _EXT


def _five_axes(t):
    if t.dim() >= 5:
        return t
    return _five_axes(t[None])  # Put back a leading axis of size 1 that the caller left out.


def _misfit_text(q, k, v, bias, mask):
    """Say which tensor to change, going by the size that most of the tensors have on each axis."""
    table = (
        ("q", q, "batch, row, head, query, channel"),
        ("k", k, "batch, row, head, key, channel"),
        ("v", v, "batch, row, head, key, channel"),
        ("bias", bias, "batch, 1, head, query, key"),
        ("mask", mask, "batch, row, 1, 1, key"),
    )
    given = [(name, t.shape, axes) for name, t, axes in table if t is not None]
    seen = {}
    for _, shape, axes in given:
        batch = shape[:-4].numel()  # Extra leading axes belong in the batch.
        for axis, size in zip(axes.split(", "), (batch, *shape[-4:])):
            seen.setdefault(axis, []).append(1 if axis == "1" else size)
    for name, shape, axes in given:
        wanted = tuple(max(seen[axis], key=seen[axis].count) for axis in axes.split(", "))
        if shape != wanted:
            return f"change the shape of {name} from {tuple(shape)} to {wanted}: its axes are ({axes})"


def _axis_sizes(q, k, v, bias, mask):
    """Return the batch, row, head, length and channel sizes. `Refused` marks shapes that another kernel may take."""
    q_shape, k_shape = q.shape, k.shape
    if len(q_shape) == len(k_shape) == 5:
        B, N, H, S, D = q_shape
        if k_shape[3] != S and k_shape[:3] == (B, N, H):
            name, shape, wanted = ("q", q_shape, k_shape) if k_shape == v.shape else ("k", k_shape, q_shape)
            raise Refused(
                f"triattn_cuda: change the shape of {name} from {tuple(shape)} to {tuple(wanted)}: "
                "this kernel needs as many keys as queries"
            )
        if q_shape == k_shape == v.shape and bias.shape == (B, 1, H, S, S):
            if mask is None or mask.shape == (B, N, 1, 1, S):
                return B, N, H, S, D
            if mask.ndim == 5 and mask.shape[2:4] != (1, 1):
                raise Refused(
                    f"triattn_cuda: change the shape of mask from {tuple(mask.shape)} to {(B, N, 1, 1, S)}: "
                    "this kernel can't mask by head or query"
                )
    raise ValueError(f"triattn_cuda: {_misfit_text(q, k, v, bias, mask)}")


def _tma_ok(t: torch.Tensor) -> bool:
    # TMA needs a 16-byte-aligned base, last stride 1, and other strides in multiples of 8 elements.
    return (
        t.stride(-1) == 1 and all(int(s) % 8 == 0 and int(s) >= 0 for s in t.stride()[:-1]) and t.data_ptr() % 16 == 0
    )


def _ldq_ok(t: torch.Tensor) -> bool:
    return t.stride(-1) == 1 and all(int(s) % 2 == 0 and int(s) >= 0 for s in t.stride()[:-1]) and t.data_ptr() % 4 == 0


_FIX_OUTGROWN: list = []  # Outgrown scratch buffers, kept since CUDA graphs may still write to them.


def _fix_buffer(device, n: int) -> torch.Tensor:
    n = 2 * n - 3  # Allow two tile-list entries per tile, since two passes can each list the same tile.
    b = _FIX.get(device)
    if b is None or b.numel() < n:
        nb = torch.zeros(max(n, 1 << 16, 2 * b.numel() if b is not None else 0), dtype=torch.int32, device=device)
        if b is not None:
            nb[:2] = b[:2]
            _FIX_OUTGROWN.append(b)
        _FIX[device] = b = nb
    return b


def stage_mask(mask: torch.Tensor, B: int, N: int, S: int):
    """Build the kernel's mask tables from a [B, N, 1, 1, S] mask."""
    if mask.dim() == 5 and (mask.shape[2] != 1 or mask.shape[3] != 1):
        raise Refused(f"triattn_cuda: mask shape {tuple(mask.shape)} not supported, expected [B,N,1,1,S]")
    if mask.numel() != B * N * S and not (
        mask.dim() == 5 and mask.shape[0] == B and mask.shape[1] == N and mask.shape[4] == S
    ):
        raise ValueError(f"triattn_cuda: change the shape of mask from {tuple(mask.shape)} to {(B, N, 1, 1, S)}")
    m = mask.reshape(B, N, S)
    if m.dtype == torch.bool:
        m = m.contiguous().view(torch.uint8)
    elif m.dtype != torch.uint8:
        m = (m != 0).view(torch.uint8)
    m = m.contiguous()
    keyany, rowkind, irr, ktend, mtab, ctab, ktendr = _ext().stage_mask(m)
    return m, keyany, rowkind, irr, ktend, mtab, ctab, ktendr


def stage_bias(bias: torch.Tensor, scale: float, keyany: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return `bias / scale` in fp32, padded and reordered for the kernel.

    With a mask, `keyany` from `stage_mask` is required for correct results.
    """
    return _ext().stage_bias(_five_axes(bias)[:, 0], float(scale), keyany)


OUT_LAYOUTS = ("bnhsd", "bhnsd", "bnshd")


def attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    *,
    bias_staged: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_layout: str = "bnhsd",
    _dbg: int = 0,
) -> torch.Tensor:
    """Compute triangle attention in the cuEquivariance convention.

    Returns a [B, N, H, S, D] tensor. `out_layout` sets its memory layout unless `out` is given.
    """
    ext = _ext()
    if out_layout not in OUT_LAYOUTS:
        raise ValueError(f"triattn_cuda: out_layout {out_layout!r} not in {OUT_LAYOUTS}")
    q, k, v, bias = _five_axes(q), _five_axes(k), _five_axes(v), _five_axes(bias)
    mask = None if mask is None else _five_axes(mask)
    B, N, H, S, D = _axis_sizes(q, k, v, bias, mask)
    if torch.is_autocast_enabled():
        dtype = torch.get_autocast_dtype("cuda")
        if not (q.dtype == k.dtype == v.dtype == dtype):
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise Refused(f"triattn_cuda: dtype {q.dtype}/{k.dtype}/{v.dtype} not supported, q, k and v must be bf16")
    if D != 32:
        raise Refused(f"triattn_cuda: head dim {D} not supported, must be 32")
    if S > 65536:
        raise Refused(f"triattn_cuda: S = {S} not supported, must be at most 65536")
    if not q.is_cuda:
        raise Refused("triattn_cuda: tensors must be on a CUDA device")
    if bias.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise Refused(f"triattn_cuda: bias dtype {bias.dtype} not supported")
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    if out is not None:
        if tuple(out.shape) != (B, N, H, S, D) or out.dtype != torch.bfloat16 or out.device != q.device:
            raise ValueError(
                f"triattn_cuda: out must be a bf16 [B,N,H,S,D] = {(B, N, H, S, D)} tensor on {q.device}; got "
                f"{tuple(out.shape)} {out.dtype} {out.device}"
            )
        if out.stride(4) != 1 or any((st % 2) or st < 0 for st in out.stride()[:4]):
            raise ValueError(
                f"triattn_cuda: out strides {out.stride()} not supported, expected d-stride 1 and "
                "even, non-negative strides"
            )
    elif out_layout == "bnhsd":
        out = torch.empty(B, N, H, S, D, dtype=torch.bfloat16, device=q.device)
    elif out_layout == "bhnsd":
        out = torch.empty(B, H, N, S, D, dtype=torch.bfloat16, device=q.device).permute(0, 2, 1, 3, 4)
    else:
        out = torch.empty(B, N, S, H, D, dtype=torch.bfloat16, device=q.device).permute(0, 1, 3, 2, 4)
    if out.numel() == 0:
        return out
    ops = []
    for t, ok in ((q, _ldq_ok(q)), (k, _tma_ok(k)), (v, _tma_ok(v))):
        if not ok:
            COUNTS["copy"] = dict.get(COUNTS, "copy") + 1
            t = t.contiguous()
        ops.append(t)
    q_, k_, v_ = ops
    mask_u8 = keyany = rowkind = irr = ktend = mtab = ctab = ktendr = None
    if mask is not None:
        mask_u8, keyany, rowkind, irr, ktend, mtab, ctab, ktendr = stage_mask(mask, B, N, S)
    if bias_staged is None:
        bias_staged = ext.stage_bias(bias[:, 0], float(scale), keyany)
    fix = _fix_buffer(q.device, ext.fix_elems(B, N, H, S))
    ext.fwd(
        q_, k_, v_, bias_staged, mask_u8, rowkind, irr, ktend, mtab, ctab, ktendr, float(scale),
        out, fix, int(_dbg), None,
    )
    dict.__setitem__(COUNTS, "calls", dict.get(COUNTS, "calls") + 1)
    return out


def reference(q, k, v, bias, mask=None, scale=None, dtype=torch.float32):
    """Plain PyTorch evaluation of the op (fp32 by default) with cuEquivariance's fully-masked-row convention (uniform over all keys)."""
    q, k, v, bias = _five_axes(q), _five_axes(k), _five_axes(v), _five_axes(bias)
    B, N, H, S, D = q.shape
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    s = torch.einsum("bnhqd,bnhkd->bnhqk", q.to(dtype), k.to(dtype)) * scale + bias.to(dtype)
    if mask is not None:
        keep = mask.reshape(B, N, 1, 1, S).to(torch.bool)
        allmasked = ~keep.any(dim=-1, keepdim=True)
        s = torch.where(keep | allmasked, s, torch.full_like(s, float("-inf")))
        s = torch.where(allmasked.expand_as(s), torch.zeros_like(s), s)
    return torch.einsum("bnhqk,bnhkd->bnhqd", torch.softmax(s, dim=-1), v.to(dtype))
