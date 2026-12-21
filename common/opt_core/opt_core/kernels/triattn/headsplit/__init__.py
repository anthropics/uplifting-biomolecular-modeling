"""Run triangle attention one head at a time on long inputs, with bit-identical output.

Above a key length N that depends on the GPU's L2 size, `exact_headsplit` calls the cuEquivariance
attention core once per head. cuDNN's sm80 fmha (what cuequivariance 0.11 runs on sm_90) re-reads
the fp32 pair bias [8, N, N] per row tile; at N > ~1024 that bias (>= 34 MB) no longer fits H100's
L2 and the kernel slows down (measured). One head's bias slice (N^2*4 B) stays L2-resident; every
CTA computes exactly what it computed before, so outputs are BITWISE equal (torch.equal per-head vs
full: True at every size measured; the lever also shape-checks the first call of every new shape
(bitwise) and REFUSES BY NAME on a mismatch — never a silent fallback).

cuequivariance's public wrapper copies any non-contiguous q/k/v/bias. A head-major prologue, when
available, makes each head's q/k/v contiguous, so the slices pass through without a copy.

Tested on cc 9.0 (H100, cuequivariance 0.11.1, torch 2.13/cu130).

On other GPUs the split still runs, with the same first-call check. A mismatch raises `Refused`.
"""

from __future__ import annotations
import os, sys, json, atexit
import torch

__version__ = "1.0.2"
LEVER = "triatt_headsplit_exact"
SWITCH = "PTX_TRIATT_HEADSPLIT"
N_SPLIT_FLOOR = 1024  # Never split at or below Protenix's chunking threshold.
# Split when the 8-head fp32 bias 8*N^2*4 B exceeds this fraction of the device L2.
# On H100, cuequivariance 0.11.1 was measured to slow down from there.
L2_FRACTION = 0.6
N_SPLIT = N_SPLIT_FLOOR
TESTED_CC = ((9, 0),)

_STATE = {
    "installed": False,
    "why": "",
    "patched": [],
    "cells": None,
    "rebound": None,
    "device": {},
    "untested": None,
    "calls": {
        "pro_hm": 0,
        "pro_hm_padded": 0,
        "pro_passthru": 0,
        "pro_padded_passthru": 0,
        "tl_split_zc": 0,
        "tl_split_copy": 0,
        "tl_single": 0,
        "pad8_split_zc": 0,
        "pad8_split_copy": 0,
        "pad8_single": 0,
        "head_calls": 0,
        "masked_split": 0,
        "max_n_split": 0,
        "min_n_split": 0,
    },
    "shapecheck": {"shapes": [], "eq": 0, "ne": 0},
}
_C = _STATE["calls"]
# Call counters for each code path.
_T = {"zc": 0, "copy": 0, "single": 0, "pro_hm": 0, "pro_pass": 0, "heads": 0, "chk_eq": 0, "chk_ne": 0}


class Refused(RuntimeError):
    """Raised when the split cannot be installed or a bitwise check fails."""


def _say(msg):
    print(f"[FPF] fpf_triatt_headsplit {msg}", file=sys.stderr, flush=True)


def enabled_by_env() -> bool:
    return (os.environ.get(SWITCH, "0") or "0") not in ("", "0")


def stats() -> dict:
    return {
        "version": __version__,
        "lever": LEVER,
        "installed": _STATE["installed"],
        "why": _STATE["why"],
        "patched": list(_STATE["patched"]),
        "n_split": N_SPLIT,
        "device": dict(_STATE["device"]),
        "untested": _STATE["untested"],
        "tested_cc": [list(c) for c in TESTED_CC],
        "cells": _STATE["cells"],
        "rebound_closure_cells": _STATE["rebound"],
        "tally": dict(_T),
        "calls": dict(_C),
        "shapecheck": {
            "shapes": [list(s) for s in _STATE["shapecheck"]["shapes"]],
            "eq": _STATE["shapecheck"]["eq"],
            "ne": _STATE["shapecheck"]["ne"],
        },
    }


report = stats


def marker() -> str:
    if not _STATE["installed"]:
        return f"HEADSPLIT:refused({_STATE['why']})"
    pro = "f1hm" if "prologue" in _STATE["patched"] else "none(copy-route)"
    cell = f"UNTESTED({_STATE['untested']})" if _STATE["untested"] else "tested"
    return (
        f"HEADSPLIT:on(n>{N_SPLIT},L2={_STATE['device'].get('l2_mb')}MB,g=1,prologue={pro},sites="
        f"{'+'.join(p for p in _STATE['patched'] if p in ('tl', 'pad8'))},cell={cell})"
    )


def _write_report(path):
    try:
        with open(path, "a") as fh:
            fh.write(
                json.dumps({"fpf_triatt_headsplit": stats(), "unit": "fpf_triatt_headsplit", "pid": os.getpid()}) + "\n"
            )
    except Exception as e:  # pragma: no cover
        _say(f"report write failed: {e!r}")


def _is_head_major(t) -> bool:
    """Return True if each head's [R, S, D] slab is contiguous and disjoint."""
    if t.dim() == 5:
        if t.shape[0] != 1:
            return False
    elif t.dim() != 4:
        return False
    R, H, S, D = (int(x) for x in t.shape[-4:])
    if H < 2:
        return False
    sr, sh, ss, sd = t.stride(-4), t.stride(-3), t.stride(-2), t.stride(-1)
    return sd == 1 and ss == D and sr == S * D and sh >= R * S * D


def _narrow_head(t, h):
    v = t.narrow(-3, h, 1)
    if getattr(t, "_fpf_padfilled", False):  # Keep the flag marking bias pad columns as already filled.
        try:
            v._fpf_padfilled = True
        except Exception:
            pass
    return v


def _as_tensor(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def _make_split(orig, site):
    """Wrap a triangle attention function to call it once per head above `N_SPLIT` keys."""
    sc = _STATE["shapecheck"]

    def split_attn(q, k, v, bias, mask=None, scale=None, *a, **kw):
        if not (
            torch.is_tensor(q)
            and torch.is_tensor(k)
            and torch.is_tensor(v)
            and q.dim() in (4, 5)
            and k.dim() == q.dim()
            and v.dim() == q.dim()
            and int(q.shape[-3]) > 1
            and int(k.shape[-2]) > N_SPLIT
            and (q.dim() == 4 or int(q.shape[0]) == 1)
            and torch.is_tensor(bias)
            and bias.dim() >= 3
            and int(bias.shape[-3]) == int(q.shape[-3])
        ):
            _C[site + "_single"] += 1
            _T["single"] += 1
            return orig(q, k, v, bias, mask, scale, *a, **kw)
        H = int(q.shape[-3])
        S = int(k.shape[-2])
        R = int(q.shape[-4])
        # Zero-copy if q/k/v are head-major, else cuequivariance copies each head.
        zc = _is_head_major(q) and _is_head_major(k) and _is_head_major(v)
        outs = []
        for h in range(H):
            outs.append(
                _as_tensor(
                    orig(
                        _narrow_head(q, h),
                        _narrow_head(k, h),
                        _narrow_head(v, h),
                        _narrow_head(bias, h),
                        mask,
                        scale,
                        *a,
                        **kw,
                    )
                )
            )
        o = torch.cat(outs, dim=-3)
        _C[site + ("_split_zc" if zc else "_split_copy")] += 1
        _C["head_calls"] += H
        _T["zc" if zc else "copy"] += 1
        _T["heads"] += H
        if mask is not None:
            _C["masked_split"] += 1
        _C["max_n_split"] = max(_C["max_n_split"], S)
        _C["min_n_split"] = S if not _C["min_n_split"] else min(_C["min_n_split"], S)
        key = (site, R, H, S, int(q.shape[-1]), mask is not None, zc)
        if key not in sc["shapes"]:
            # On each new shape, check the per-head result equals the full call bitwise.
            ref = _as_tensor(orig(q.contiguous(), k.contiguous(), v.contiguous(), bias, mask, scale, *a, **kw))
            eq = (ref.shape == o.shape) and bool(torch.equal(ref, o))
            del ref
            sc["eq" if eq else "ne"] += 1
            _T["chk_eq" if eq else "chk_ne"] += 1
            if not eq:
                raise Refused(
                    f"fpf_triatt_headsplit ({LEVER}): ERROR: per-head attention output differs from the full call at "
                    f"site={site} rows={R} H={H} N={S} mask={'yes' if mask is not None else 'no'} "
                    f"route={'zc' if zc else 'copy'} device={_STATE['device']}. Run with MODEL_OPT_LEVERS_OFF={LEVER} "
                    "and report this message."
                )
            sc["shapes"].append(key)
        return o

    split_attn.__wrapped__ = orig
    split_attn._fpf_headsplit = site
    return split_attn


def _cells_from_mkpf():
    """Return the config of the `fpf_mkpf` prologue, or None if it is not installed."""
    try:
        import fpf_mkpf as MKP
    except ImportError:
        return None
    st = getattr(MKP, "_STATE", {})
    if not st.get("installed") or "triatt_prologue" not in st.get("patched", ()):
        return None
    cells = st.get("cells") or MKP.resolve_cells()
    if not cells or "f1" not in cells:
        return None
    arith = os.environ.get("FPF_MKPF_LN", cells.get("ln_arith", "fused"))  # Must match fpf_mkpf.install().
    return dict(
        cfg=dict(cells["f1"]["cfg"]),
        ln_arith=arith,
        mkpf_class=str(cells.get("class", "")),
        mkpf_levers=sorted(st.get("levers") or []),
    )


def _device_policy():
    """Compute the split threshold from the GPU's L2 cache size."""
    import math

    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    l2 = int(getattr(props, "L2_cache_size", 0) or 0)
    src = "device"
    if l2 <= 0:
        l2 = 50 * 2**20
        src = "assumed(50MB, torch does not report L2_cache_size)"
    n_l2 = int(math.floor(math.sqrt(L2_FRACTION * l2 / 32.0)))
    cc = (int(props.major), int(props.minor))
    return dict(
        name=str(props.name),
        cc=list(cc),
        l2_bytes=l2,
        l2_mb=round(l2 / 2**20),
        l2_source=src,
        n_l2=n_l2,
        n_split=max(N_SPLIT_FLOOR, n_l2),
    ), cc


def install(verbose=True):
    """Install the per-head split and, when available, the head-major prologue."""
    global N_SPLIT
    if _STATE["installed"]:
        return stats()
    if not torch.cuda.is_available():
        raise Refused("fpf_triatt_headsplit: CUDA not available")
    pol, cc = _device_policy()
    N_SPLIT = int(pol["n_split"])
    _STATE["device"] = pol
    _STATE["untested"] = None if cc in TESTED_CC else f"cc{cc[0]}.{cc[1]}"
    cells = _cells_from_mkpf()
    _STATE["cells"] = cells

    if cells is not None:
        _install_prologue(cells)

    import protenix.model.triangular.layers as TL

    if not getattr(TL.cuequivariance_triangular_attn, "_fpf_headsplit", None):
        TL.cuequivariance_triangular_attn = _make_split(TL.cuequivariance_triangular_attn, "tl")
        _STATE["patched"].append("tl")
    try:
        import fpf_cueq_pad8exact as P8

        if getattr(P8, "_cue_tri", None) is not None and not getattr(P8._cue_tri, "_fpf_headsplit", None):
            P8._cue_tri = _make_split(P8._cue_tri, "pad8")
            _STATE["patched"].append("pad8")
    except ImportError:
        pass
    _STATE["installed"] = True
    _STATE["why"] = (
        f"{pol['name']} cc {cc[0]}.{cc[1]} L2={pol['l2_mb']}MB({pol['l2_source']}) gives "
        f"n_split=max({N_SPLIT_FLOOR},{pol['n_l2']})={N_SPLIT}; "
        + (
            f"f1 config {cells['cfg']} arith={cells['ln_arith']}"
            if cells
            else "MK-PF F1 not enabled: prologue unchanged, per-head split uses cuequivariance's per-head copies"
        )
        + (
            ""
            if not _STATE["untested"]
            else (
                f"; untested device {_STATE['untested']} (tested: {['%d.%d' % c for c in TESTED_CC]}), enabled with a "
                "bitwise check of each new shape"
            )
        )
    )
    try:
        import ptx_trunk2_levers as LEV

        LEV._STATS["applied"].append(marker())
        LEV._STATS["headsplit"] = _T
    except Exception:
        pass
    rep = os.environ.get("PTX_LEVER_REPORT")
    if rep:
        atexit.register(_write_report, rep)
    if verbose:
        _say(
            f"v{__version__} installed: {marker()} :: {_STATE['why']} patched={_STATE['patched']} "
            f"rebound={_STATE['rebound']}"
        )
    return stats()


def _install_prologue(cells):
    import ptx_trunk2_levers as LEV
    import fpf_triatt_pro.prologue as PRO
    import fpf_mkpf as MKP
    from . import prologue_hm as HM

    f1cfg, arith = cells["cfg"], cells["ln_arith"]
    inner = PRO.triatt_prologue

    def triatt_prologue(module, z, ending=False, ln_mode="fused", x_ln=None, **kw):
        if ln_mode == "mkpf" and z.dim() == 3 and int(z.shape[0] if ending else z.shape[1]) > N_SPLIT:
            _C["pro_hm"] += 1
            _T["pro_hm"] += 1
            out = HM.prologue_ln_hm(
                module, z, PRO.get_cache(module, z.device), f1cfg, ending=bool(ending), ln_arith=arith
            )
            return out
        _C["pro_passthru"] += 1
        _T["pro_pass"] += 1
        return inner(module, z, ending=ending, ln_mode=ln_mode, x_ln=x_ln, **kw)

    triatt_prologue.__wrapped__ = inner
    PRO.triatt_prologue = triatt_prologue
    _STATE["patched"].append("prologue")
    _STATE["rebound"] = None
    try:  # Update closures that already captured the old prologue.
        MKP._rebind_levers_prologue(LEV, inner, triatt_prologue)
        _STATE["rebound"] = MKP._STATE.get("rebound_closure_cells")
    except Exception as e:
        _STATE["rebound"] = f"ERR {e!r}"[:120]
    inner_pad = getattr(PRO, "triatt_prologue_padded", None)
    if inner_pad is not None:

        def triatt_prologue_padded(module, z, out, ending=False, ln_mode="stock", x_ln=None, **kw):
            if ln_mode == "mkpf" and z.dim() == 3 and int(z.shape[0] if ending else z.shape[1]) > N_SPLIT:
                _C["pro_hm_padded"] += 1
                _T["pro_hm"] += 1
                res = HM.prologue_ln_hm(
                    module,
                    z,
                    PRO.get_cache(module, z.device),
                    f1cfg,
                    ending=bool(ending),
                    ln_arith=arith,
                    out=out,
                )
                return res
            HM.mark_padded_layout(out, "rm")
            _C["pro_padded_passthru"] += 1
            _T["pro_pass"] += 1
            return inner_pad(module, z, out, ending=ending, ln_mode=ln_mode, x_ln=x_ln, **kw)

        triatt_prologue_padded.__wrapped__ = inner_pad
        PRO.triatt_prologue_padded = triatt_prologue_padded
        _STATE["patched"].append("prologue_padded")
