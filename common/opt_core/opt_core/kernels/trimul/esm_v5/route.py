"""Forward triangle multiplication for ESM models using Triton and cuBLAS kernels.

The launch cell is read from `ef2_w4_fpf_trimul_v4_cells.json`. `Unavailable` is raised before any
launch if the kernels cannot run. Torch is imported inside functions so kernel configs can be looked
up without torch installed. LayerNorm vectors pass through bf16 because upstream's fused path casts
parameters to bf16.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_PATH = os.path.join(HERE, "ef2_w4_fpf_trimul_v4_cells.json")
DEFAULT_CELL = "*|*"
LEVERS_FWD = dict(incnt=True, formtab=True, sigmoid=True, stagger=False, k3cute=False, lnfold=True)
LEVER_NAMES = tuple(LEVERS_FWD)
N_MIN = 16
SUPPORTED_C = (64, 128, 256)  # Requires c_hidden == c_z.
PAD = 16


class Unavailable(Exception):
    def __init__(self, reason):
        Exception.__init__(self, reason)
        self.reason = reason


_K = {}


def kernels():
    """Import the Triton kernel module, or raise `Unavailable` if it cannot be used."""
    m = _K.get("mod")
    if m is not None:
        return m
    err = _K.get("err")
    if err is not None:
        raise Unavailable(err)
    try:
        import triton
        import triton.language as tl
    except ImportError as e:
        _K["err"] = "import:triton(%s)" % str(e).split("\n")[0][:60].replace(" ", "_")
        raise Unavailable(_K["err"])
    from opt_core.kernels.safe_settings import has_safe_tma

    if not hasattr(tl, "make_tensor_descriptor") or not has_safe_tma():
        _K["err"] = "triton:%s(no_tl.make_tensor_descriptor/triton.set_allocator)" % getattr(triton, "__version__", "?")
        raise Unavailable(_K["err"])
    try:
        from . import ef2_trimul_v5 as m
    except ImportError as e:
        _K["err"] = "import:ef2_trimul_v5(%s)" % str(e).split("\n")[0][:60].replace(" ", "_")
        raise Unavailable(_K["err"])
    _K["mod"] = m
    return m


def triton_mm():
    """Return Triton's major.minor version, or None without Triton."""
    try:
        import triton

        return ".".join(str(triton.__version__).split(".")[:2])
    except ImportError:
        return None


_CELLS = {}


def cells(path=None):
    p = path or CELLS_PATH
    t = _CELLS.get(p)
    if t is None:
        with open(p, encoding="utf-8") as fh:
            t = _CELLS[p] = json.load(fh)
    return t


def cell(device=None, cc=None, triton_version=None, path=None):
    """Return (cfg, key, kind) with the kernel config for this GPU and Triton version."""
    if cc is None:
        import torch

        dev = device if device is not None else (torch.cuda.current_device() if torch.cuda.is_available() else None)
        if dev is None:
            raise Unavailable("no_cuda_device")
        cc = "%d.%d" % tuple(torch.cuda.get_device_capability(dev))
    elif isinstance(cc, (tuple, list)):
        cc = "%d.%d" % (int(cc[0]), int(cc[1]))
    tmm = triton_version if triton_version is not None else triton_mm()
    tmm = ".".join(str(tmm).split(".")[:2]) if tmm else "none"
    tab = cells(path)
    for key, kind in (("%s|%s" % (cc, tmm), "exact"), ("%s|*" % cc, "generic"), (DEFAULT_CELL, "default")):
        c = tab.get(key)
        if c and "k1" in c and "k3" in c:
            return dict(k1=dict(c["k1"]), k3=dict(c["k3"])), key, kind
    raise Unavailable("no_cell:%s|%s" % (cc, tmm))


def pack(weights):
    """Pack the ten weight tensors into the layout the kernels expect.

    All tensors are rounded to bf16 first, and LayerNorm vectors are then kept in fp32.
    """
    import torch

    w = weights
    bf = torch.bfloat16

    def b16(t):
        return t.detach().to(bf)

    def f32(t):
        return t.detach().to(bf).float().contiguous()

    p_in = torch.cat([b16(w["w_ap"]), b16(w["w_bp"])], 0)
    g_in = torch.cat([b16(w["w_ag"]), b16(w["w_bg"])], 0)
    return dict(
        ln_in_w=f32(w["ln_in_w"]),
        ln_in_b=f32(w["ln_in_b"]),
        ln_out_w=f32(w["ln_out_w"]),
        ln_out_b=f32(w["ln_out_b"]),
        wgT_in=g_in.t().contiguous(),
        wpT_in=p_in.t().contiguous(),
        wz=b16(w["w_o"]).contiguous(),
        wg_out=b16(w["w_og"]).contiguous(),
        C=int(w["w_og"].shape[0]),
        CH=int(w["w_o"].shape[1]),
    )


def levers(overrides=None):
    """Return the optimization flags with `overrides` applied."""
    lv = dict(LEVERS_FWD)
    for k, v in (overrides or {}).items():
        if k not in lv:
            raise ValueError("esm_v5_fwd: unknown optimization %r (known: %s)" % (k, ", ".join(LEVER_NAMES)))
        lv[k] = bool(v)
    if lv.get("k3cute"):
        raise Unavailable("lever:k3cute(not supported by esm_v5_fwd)")
    return lv


def check(z, wp):
    import torch

    if not z.is_cuda:
        raise Unavailable("device:%s(cuda only)" % z.device.type)
    if z.dtype != torch.bfloat16:
        raise Unavailable("dtype:%s!=bf16" % str(z.dtype).replace("torch.", ""))
    if z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        raise Unavailable("shape:%s(z must be [N,N,C] or [B,N,N,C])" % (tuple(z.shape),))
    C, N = int(z.shape[-1]), int(z.shape[-2])
    if C not in SUPPORTED_C or int(wp["C"]) != C or int(wp["CH"]) != C:
        raise Unavailable(
            "c_z=%d,c_hidden=%d(c_z == c_hidden in %s)" % (C, int(wp["CH"]), "|".join(str(c) for c in SUPPORTED_C))
        )
    if N < N_MIN:
        raise Unavailable("n<%d" % N_MIN)


def forward(z, outgoing, mask, wp, *, residual=False, cfg=None, lever_overrides=None, eps=1e-5, out=None, pad=PAD):
    """Apply triangle multiplication to bf16 z [N,N,C] or [B,N,N,C].

    Returns the update, or z + update when `residual` is set.
    """
    import torch

    K = kernels()
    check(z, wp)
    lv = levers(lever_overrides)
    if cfg is None:
        cfg = cell(z.device)[0]
    zs = z if z.dim() == 4 else z[None]
    zs = zs if zs.is_contiguous() else zs.contiguous()
    B, N = int(zs.shape[0]), int(zs.shape[1])
    ms = None
    if mask is not None:
        ms = mask if mask.dim() == 3 else mask[None]
        if ms.dtype == torch.bool:
            ms = ms.to(torch.float32)
        if tuple(ms.shape[-2:]) != (N, N):
            raise Unavailable("mask:%s(expected [..,%d,%d])" % (tuple(mask.shape), N, N))
    o4 = out if out is not None else torch.empty_like(zs)
    o4 = o4 if o4.dim() == 4 else o4[None]
    for b in range(B):
        mb = None if ms is None else ms[min(b, ms.shape[0] - 1)].contiguous()
        K.trimul_v5_forward(
            zs[b],
            bool(outgoing),
            mb,
            wp,
            cfg,
            eps=eps,
            residual=bool(residual),
            stock_round=False,
            out=o4[b],
            levers=lv,
            pad=pad,
        )
    return o4 if z.dim() == 4 else o4[0]


def describe(device=None):
    try:
        cfg, key, kind = cell(device)
        c = dict(cell=key, kind=kind, k1=cfg["k1"], k3=cfg["k3"])
    except Unavailable as e:
        c = dict(cell=None, reason=e.reason)
    c["levers"] = dict(LEVERS_FWD)
    c["triton"] = triton_mm()
    return c
