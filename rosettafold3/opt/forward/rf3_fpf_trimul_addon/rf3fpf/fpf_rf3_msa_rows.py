"""Fused Triton kernels for RF3's outer product mean and pair-weighted averaging.

Component `msa` runs the fast kernels. Its outer product mean keeps upstream's LayerNorm, proj_left,
proj_right and 1/S code. Its pair-weighted averaging keeps upstream's norm_pair, to_bias and softmax
code (bitwise). The file also provides component 'smsa' (exact class candidate; unit pwa2x): the
pair-weighted averaging with RF3's own torch statements on the pair side and the core's
exact-replica kernels on the MSA side (msa_pwa2: _vg / _wv / _po), the K = I contraction issued in a
cuBLAS summation structure (kmode, R). A bitwise match is never assumed. The first call for each (I,
S) shape runs upstream's code and checks every distinct candidate against it with torch.equal. Later
calls in the process use the matching one. If none matches, they fall back to upstream and are
counted as 'bitcmp_failed:<I>x<S>'.

Calls that the kernels cannot handle run upstream's forward instead.
"""

import os
import types

import torch

from opt_core.oom import is_oom

UNITS = ("opm", "pwa")
COMPONENT_WORDS = {
    "msa": ("card", "pwa", "opm", "both"),
}
DEFAULT_WORD = {c: w[0] for c, w in COMPONENT_WORDS.items()}
CARD_ROWS = {  # Kernels enabled by the default `card` setting, by compute capability.
    "msa": {(9, 0): "both", (8, 0): "pwa"},  # On 8.0 the OPM kernel is slower than upstream's GEMMs.
}
CARD_ELSE = {"msa": "pwa"}
# Reason the `card` setting leaves a kernel disabled, by compute capability.
CARD_ASIDE = {(8, 0): {"opm": "cc8.0:opm_cell_row_a2=x0.53-0.55_of_cuBLAS"}}
MIN_I = {
    "opm": int(os.environ.get("FPF_RF3_MSA_OPM_MIN_I", "0") or 0),
    "pwa": int(os.environ.get("FPF_RF3_MSA_PWA_MIN_I", "0") or 0),
}
STATE = {
    "on": False,
    "units": (),
    "word": None,
    "card": {},
    "counts": {u: {"served": 0, "fallback": {}} for u in UNITS},
    "shapes": {},
    "cfg": {},
    "errors": 0,
    "first": None,
}
# `classes` maps each MSA shape to the kernel config that matched upstream bitwise, or None.
EXACT = {"on": False, "served": 0, "stock": 0, "fallback": {}, "classes": {}, "probes": []}
EXACT_MIN_S, EXACT_MIN_ROWS = 16, 65536  # Minimum MSA depth and depth * length for the exact kernels.
_ORIG = {}


def _count(unit, reason):
    d = STATE["counts"][unit]["fallback"]
    d[reason] = d.get(reason, 0) + 1


def _classes():
    import rf3.model.layers.pairformer_layers as PL

    return PL.OuterProductMean_AF3, PL.MSAPairWeightedAverage


def _autocast_bf16():
    try:
        return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    except TypeError:  # Older PyTorch versions do not accept a device argument for these autocast queries.
        return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16


def _opm_gate(m, msa):
    if msa.dim() != 4:
        return "rank"
    if not msa.is_cuda:
        return "device"
    if not _autocast_bf16():
        return "autocast"
    CH = m.proj_left.out_features
    if (
        CH != 32
        or m.proj_right.out_features != CH
        or m.proj_out.in_features != CH * CH
        or m.proj_out.out_features != 128
    ):
        return "dims"
    if msa.shape[2] < MIN_I["opm"]:
        return "I<%d" % MIN_I["opm"]
    return None


def _opm_shim(m):
    """Expose RF3's OPM layers under the attribute names that msa_opm.pack expects.

    Packed weights are cached on the shim, so it is rebuilt when a weight changes.
    """
    key = tuple((p.data_ptr(), p._version) for p in (m.proj_left.weight, m.proj_right.weight, m.proj_out.weight))
    sh = getattr(m, "_rf3msa_opm_shim", None)
    if sh is None or sh.key != key:
        sh = types.SimpleNamespace(
            linear_1=m.proj_left, linear_2=m.proj_right, linear_out=m.proj_out, layer_norm=m.norm, key=key
        )
        m._rf3msa_opm_shim = sh
    return sh


def opm_cfg(device):
    """Return the msa_opm launch config for this GPU."""
    from opt_core.ops import msa_opm as O

    cfg, src = O.cfg_for("mask_norm", 128, device)
    STATE["cfg"]["opm"] = (O.cfg_name(cfg) or "custom") + ":" + src
    return cfg


def _opm_forward(self, msa):
    why = _opm_gate(self, msa)
    if why is not None:
        _count("opm", why)
        return _ORIG["opm"](self, msa)
    try:
        from opt_core.ops import msa_opm as O

        B, N, L = msa.shape[:3]
        x = self.norm(msa)  # Upstream LayerNorm and projections, unchanged.
        left = self.proj_left(x)
        right = self.proj_right(x)
        right = right / float(N)
        cache = O.pack(_opm_shim(self), "scalar_norm")
        cfg = opm_cfg(msa.device)
        outs = [
            O.opm_core(
                left[b].contiguous().to(torch.bfloat16),
                right[b].contiguous().to(torch.bfloat16),
                cache,
                "scalar_norm",
                norm_scalar=1.0,
                proj_in_kernel=True,
                cfg=cfg,
            )
            for b in range(B)
        ]
        out = outs[0].unsqueeze(0) if B == 1 else torch.stack(outs, 0)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        STATE["errors"] += 1
        if STATE["first"] is None:
            STATE["first"] = "opm: %s: %s" % (type(e).__name__, str(e)[:300])
        raise
    STATE["counts"]["opm"]["served"] += 1
    k = "opm:S%d_I%d" % (N, L)
    STATE["shapes"][k] = STATE["shapes"].get(k, 0) + 1
    return out


def _pwa_gate(m, msa, pair):
    if msa.dim() != 3 or pair.dim() != 3:
        return "rank"
    if not (msa.is_cuda and pair.is_cuda):
        return "device"
    if not _autocast_bf16():
        return "autocast"
    if not m.separate_gate_for_every_channel:
        return "gate_per_head"
    if m.n_heads != 8 or m.weighted_average_channels != 32 or m.msa_channels != 64:
        return "dims"
    if msa.shape[1] < MIN_I["pwa"]:
        return "I<%d" % MIN_I["pwa"]
    return None


def _pwa_wot(m, dtype):
    key = (m.to_out.weight.data_ptr(), m.to_out.weight._version, dtype)
    w = getattr(m, "_rf3msa_pwa_wot", None)
    if w is None or w[0] != key:
        w = (key, m.to_out.weight.detach().to(dtype).t().contiguous())  # [H*C, c_m]
        m._rf3msa_pwa_wot = w
    return w[1]


def _pwa_forward(self, msa_SI, pair_II):
    why = _pwa_gate(self, msa_SI, pair_II)
    if why is not None:
        _count("pwa", why)
        return _ORIG["pwa"](self, msa_SI, pair_II)
    try:
        from opt_core.ops import msa_pwa as P

        S, I = msa_SI.shape[:2]
        H, C = self.n_heads, self.weighted_average_channels
        cfg = P._cfg_override() or P._CFG[C]
        STATE["cfg"]["pwa"] = next((n for n, r in P.CFG_VARIANTS.items() if dict(r) == dict(cfg)), "custom")
        bias_IIH = self.to_bias(self.norm_pair(pair_II))
        w_IIH = torch.softmax(bias_IIH, dim=-2)
        # Head-major [H, I, J], cast to bf16 as upstream's einsum does.
        w16 = w_IIH.permute(2, 0, 1).to(torch.bfloat16).contiguous()
        m = msa_SI.unsqueeze(0)
        if cfg.get("pro") == "fused" and cfg.get("kernel") != "fg":
            v, g = P.ln_proj_vg(
                m,
                self.norm_msa,
                self.to_v.weight,
                self.to_gate.weight,
                sig=not cfg.get("fuse_sig", False),
                BM=cfg.get("PBM", 64),
                num_warps=cfg.get("pwarps", 8),
            )
        else:
            mn = self.norm_msa(m)
            v = self.to_v(mn)
            g = self.to_gate(mn)
            if not cfg.get("fuse_sig", False):
                g = torch.sigmoid(g)
            if v.dtype != torch.bfloat16:
                v = v.to(torch.bfloat16)
                g = g.to(torch.bfloat16)
        v = v.contiguous()
        g = g.contiguous()
        if cfg.get("kernel") in ("fo", "fohp"):
            wot = _pwa_wot(self, v.dtype)
            out = torch.empty((S, I, self.msa_channels), dtype=v.dtype, device=v.device)
            P.pwa_core_fo(v[0], w16, g[0], wot, out, H, C, cfg)
        else:
            o = P.pwa_core(v[0], w16, g[0], H, C, cfg)
            out = self.to_out(o)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        STATE["errors"] += 1
        if STATE["first"] is None:
            STATE["first"] = "pwa: %s: %s" % (type(e).__name__, str(e)[:300])
        raise
    STATE["counts"]["pwa"]["served"] += 1
    k = "pwa:S%d_I%d" % (S, I)
    STATE["shapes"][k] = STATE["shapes"].get(k, 0) + 1
    return out


def _pwa2_weights(m):
    key = tuple((p.data_ptr(), p._version) for p in (m.to_v.weight, m.to_gate.weight, m.to_out.weight))
    w = getattr(m, "_rf3msa_pwa2_w", None)
    if w is None or w["key"] != key:
        with torch.no_grad():
            w = {
                "key": key,
                "wmT": m.to_v.weight.detach().to(torch.bfloat16).t().contiguous(),
                "wgT": m.to_gate.weight.detach().to(torch.bfloat16).t().contiguous(),
                "woT": m.to_out.weight.detach().to(torch.bfloat16).t().contiguous(),
            }
        m._rf3msa_pwa2_w = w
    return w


def pwa_exact_candidate(self, msa_SI, pair_II, kmode=0, R=0, BI=64, BS=8, num_warps=4, num_stages=3):
    """Run a (kmode, R) candidate, bit-exact only if verified for the shape.

    MSAPairWeightedAverage.forward with RF3's own pair-side statements (norm_pair, to_bias, softmax
    over j) and the carried exact-replica kernels on the MSA side (msa_pwa2: LN(m) -> RNE bf16 -> v
    | sigmoid(g); the K = I contraction in summation structure (kmode, R) -> bf16 -> x gate; to_out
    as one K = 256 fp32-accumulated dot, EPI 1 = RF3's single to_out GEMM).
    """
    import triton
    from opt_core.ops import msa_pwa2 as X

    S, I = msa_SI.shape[:2]
    m = self.norm_msa(msa_SI)
    W = _pwa2_weights(self)
    x = m.reshape(S * I, X.C_M)
    if not x.is_contiguous():
        x = x.contiguous()
    Mrows = S * I
    V = torch.empty((Mrows, X.HC), device=m.device, dtype=torch.bfloat16)
    Gt = torch.empty_like(V)
    X._vg_kernel[(triton.cdiv(Mrows, 64),)](
        x, W["wmT"], W["wgT"], V, Gt, Mrows, C=X.C_M, HCc=X.HC, BM=64, num_warps=8, num_stages=2
    )
    bias_IIH = self.to_bias(self.norm_pair(pair_II))
    w_IIH = torch.softmax(bias_IIH, dim=-2)
    w16 = w_IIH.permute(2, 0, 1).to(torch.bfloat16).contiguous()
    OG = torch.empty((Mrows, X.HC), device=m.device, dtype=torch.bfloat16)
    BK = 16 if kmode == 2 else 64
    X._wv_kernel[(triton.cdiv(I, BI), triton.cdiv(S, BS), X.HEADS)](
        w16,
        V,
        Gt,
        OG,
        I,
        S,
        int(R),
        CH=X.C_H,
        HCc=X.HC,
        BI=BI,
        BS=BS,
        BK=BK,
        KMODE=2 if kmode == 2 else 0,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    del V, Gt
    out = torch.empty((1, S, I, X.C_M), device=m.device, dtype=torch.bfloat16)
    X._po_kernel[(triton.cdiv(Mrows, 128),)](
        OG, W["woT"], out, Mrows, H=X.HEADS, CH=X.C_H, HCc=X.HC, CM=X.C_M, BM=128, EPI=1, num_warps=4, num_stages=2
    )
    return out[0]


def pwa_exact_probe(self, msa_SI, pair_II, stock_out=None):
    """Compare every distinct (kmode, R) candidate with upstream's output.

    Return (results, upstream output). In the results, 'candidates' lists (kmode, R, equal, n_diff,
    max_abs) tuples. 'locked' is the matching (kmode, R) that smsa uses, or None.
    """
    from opt_core.ops import msa_pwa2 as X

    S, I = msa_SI.shape[:2]
    ref = _ORIG.get("pwa", type(self).forward)(self, msa_SI, pair_II) if stock_out is None else stock_out
    rec = {"I": int(I), "S": int(S), "candidates": [], "locked": None}
    for km, R in X.distinct_candidates(int(I)):
        out = pwa_exact_candidate(self, msa_SI, pair_II, kmode=km, R=R)
        eq = bool(torch.equal(out, ref))
        nd = int((out != ref).sum().item())
        mx = float((out.float() - ref.float()).abs().max().item())
        rec["candidates"].append((int(km), int(R), eq, nd, mx))
        if eq and rec["locked"] is None:
            rec["locked"] = (int(km), int(R))
    return rec, ref


def _pwa_exact_gate(m, msa, pair):
    why = _pwa_gate(m, msa, pair)
    if why is not None:
        return why if not why.startswith("I<") else None  # Ignore the fast path's `MIN_I` threshold.
    S, I = msa.shape[:2]
    if S < EXACT_MIN_S or S * I < EXACT_MIN_ROWS:
        return "floor:S<%d_or_rows<%d" % (EXACT_MIN_S, EXACT_MIN_ROWS)
    if msa.dtype not in (torch.bfloat16, torch.float32) or pair.dtype not in (torch.bfloat16, torch.float32):
        return "dtype"
    return None


def _pwa_exact_forward(self, msa_SI, pair_II):
    why = _pwa_exact_gate(self, msa_SI, pair_II)
    if why is not None:
        EXACT["fallback"][why] = EXACT["fallback"].get(why, 0) + 1
        return _ORIG["pwa"](self, msa_SI, pair_II)
    S, I = (int(s) for s in msa_SI.shape[:2])
    cls = (I, S)
    if cls not in EXACT["classes"]:  # For a new shape, run upstream once and compare each candidate to it bitwise.
        rec, ref = pwa_exact_probe(self, msa_SI, pair_II)
        EXACT["classes"][cls] = rec["locked"]
        EXACT["probes"].append(rec)
        EXACT["stock"] += 1
        return ref  # Return the upstream output computed during the check.
    lock = EXACT["classes"][cls]
    if lock is None:
        w = "bitcmp_failed:%dx%d" % cls
        EXACT["fallback"][w] = EXACT["fallback"].get(w, 0) + 1
        return _ORIG["pwa"](self, msa_SI, pair_II)
    try:
        out = pwa_exact_candidate(self, msa_SI, pair_II, kmode=lock[0], R=lock[1])
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        STATE["errors"] += 1
        if STATE["first"] is None:
            STATE["first"] = "pwa2x: %s: %s" % (type(e).__name__, str(e)[:300])
        raise
    EXACT["served"] += 1
    return out


def card_cc():
    """Return the GPU's compute capability, or None without CUDA."""
    try:
        return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def units_for(word=None, cc="probe"):
    """Resolve an `msa` setting to the kernels it enables and a summary dict."""
    word = word or DEFAULT_WORD["msa"]
    if word not in COMPONENT_WORDS["msa"]:
        raise ValueError("msa: unknown option %r, expected one of: %s" % (word, COMPONENT_WORDS["msa"]))
    if cc == "probe":
        cc = card_cc()
    row = word
    if word == "card":
        row = CARD_ROWS["msa"].get(cc, CARD_ELSE["msa"]) if cc is not None else CARD_ELSE["msa"]
    units = UNITS if row == "both" else (row,)
    aside = {u: r for u, r in CARD_ASIDE.get(cc, {}).items() if u not in units} if word == "card" else {}
    return units, {"cc": ("%d.%d" % cc) if cc else None, "word": word, "row": row, "aside": aside}


def enable(units=UNITS, on=True, word=None):
    """Install or remove the fused OPM and PWA forward methods."""
    OPM, PWA = _classes()
    card = {}
    if word is not None:
        units, card = units_for(word)
    if "opm" not in _ORIG:
        _ORIG["opm"] = OPM.forward
    if "pwa" not in _ORIG:
        _ORIG["pwa"] = PWA.forward
    units = tuple(u for u in units if u in UNITS)
    bad = [u for u in units if u not in UNITS]
    if bad:
        raise ValueError("msa: unknown optimization(s) %s, expected one of: %s" % (bad, UNITS))
    OPM.forward = _opm_forward if (on and "opm" in units) else _ORIG["opm"]
    if not EXACT["on"]:
        PWA.forward = _pwa_forward if (on and "pwa" in units) else _ORIG["pwa"]
    elif on and "pwa" in units:
        raise ValueError(
            "msa: the fast pwa kernel and the exact pwa2x kernel (smsa) cannot both be enabled. Choose one."
        )
    STATE["on"] = bool(on and units)
    STATE["units"] = units if on else ()
    STATE["word"] = (word or "units") if on else None
    STATE["card"] = card if on else {}
    return STATE["on"]


def enable_exact(on=True):
    """Install or remove the bit-exact PWA forward method."""
    _OPM, PWA = _classes()
    if "pwa" not in _ORIG:
        _ORIG["pwa"] = PWA.forward
    if on and STATE["on"] and "pwa" in STATE["units"]:
        raise ValueError("smsa: cannot be enabled together with the fast pwa kernel (msa). Choose one.")
    PWA.forward = (
        _pwa_exact_forward if on else (_pwa_forward if (STATE["on"] and "pwa" in STATE["units"]) else _ORIG["pwa"])
    )
    EXACT["on"] = bool(on)
    return EXACT["on"]


def describe():
    return {
        "on": STATE["on"],
        "units": list(STATE["units"]),
        "word": STATE["word"],
        "card": dict(STATE["card"]),
        "min_i": dict(MIN_I),
        "cfg": dict(STATE["cfg"]),
        "errors": STATE["errors"],
        "first": STATE["first"],
        "served": sum(c["served"] for c in STATE["counts"].values()),
        "counts": {u: {"served": c["served"], "fallback": dict(c["fallback"])} for u, c in STATE["counts"].items()},
        "shapes": dict(STATE["shapes"]),
        "exact": {
            "on": EXACT["on"],
            "served": EXACT["served"],
            "stock": EXACT["stock"],
            "fallback": dict(EXACT["fallback"]),
            "classes": {"%dx%d" % k: (list(v) if v else None) for k, v in EXACT["classes"].items()},
        },
    }
