"""Custom sm_90a CUDA kernel for the triangle-attention prologue.

The kernel fuses LayerNorm, the q, k, v, g projections and the pair bias. Its arithmetic matches the
Triton prologue, which emulates upstream's fast_layernorm. New shapes are checked bitwise against
the Triton prologue outside CUDA graph capture.
"""

import os, sys, json, atexit
import torch

__version__ = "0.9.1"
LEVER = "triatt_prologue_cuda"
SWITCH = "PTX_TRIATT_PROCUDA"
TESTED_CC = ((9, 0),)

_STATE = {"installed": False, "why": "", "patched": [], "cells": None, "manifest": None, "shapes": []}
_T = {
    "cuda": 0,
    "rm": 0,
    "hm": 0,
    "pad": 0,
    "pass_shape": 0,
    "pass_wx": 0,
    "chk_eq": 0,
    "chk_ne": 0,
    "chk_defer": 0,
    "chk_pending": 0,
}
_DEFERRED = set()


class Refused(RuntimeError):
    """Raised when the CUDA prologue is unsupported or differs bitwise from the Triton prologue."""


def _say(msg):
    print(f"[FPF] protenix_fpf_triatt_procuda {msg}", file=sys.stderr, flush=True)


def requested():
    return (os.environ.get(SWITCH, "0") or "0") not in ("", "0")


def marker():
    if not _STATE["installed"]:
        return f"PROCUDA:unavailable({_STATE['why'] or 'not installed'})"
    man = _STATE["manifest"] or {}
    return f"PROCUDA:on(sm90a,so={str(man.get('so_sha256', '?'))[:10]},sites={'+'.join(_STATE['patched'])})"


def stats():
    return {
        "version": __version__,
        "lever": LEVER,
        "installed": _STATE["installed"],
        "why": _STATE["why"],
        "patched": list(_STATE["patched"]),
        "tally": dict(_T),
        "shapes": [list(s) for s in _STATE["shapes"]],
        "manifest": _STATE["manifest"],
        "cells": _STATE["cells"],
    }


def _write_report(path):
    try:
        with open(path, "a") as f:
            f.write(json.dumps({"protenix_fpf_triatt_procuda": stats(), "unit": "protenix_fpf_triatt_procuda", "pid": os.getpid()}, default=str) + "\n")
    except Exception as e:
        _say(f"report write failed: {e!r}")


def _shape_check(key, mine, ref_fn):
    """Check a new shape's outputs bitwise against the Triton prologue."""
    if key in _STATE["shapes"]:
        return
    if torch.cuda.is_current_stream_capturing():
        if key not in _DEFERRED:
            # Defer the check to the next call outside CUDA graph capture.
            _DEFERRED.add(key)
            _T["chk_defer"] += 1
            _T["chk_pending"] += 1
        return
    ref = ref_fn()
    q, k, v, g, b = mine
    rq, rk, rv, rg, rb = ref[:5]
    if key[3]:  # Padded outputs: compare only the valid region.
        NI, NJ = key[0], key[1]
        pairs = (
            (q[:NI, :, :NJ], rq[:NI, :, :NJ]),
            (k[:NI, :, :NJ], rk[:NI, :, :NJ]),
            (v[:NI, :, :NJ], rv[:NI, :, :NJ]),
            (g, rg),
            (
                (b if b.dim() == 4 else b.unsqueeze(0))[:, :, :NI, :NJ],
                (rb if rb.dim() == 4 else rb.unsqueeze(0))[:, :, :NI, :NJ],
            ),
        )
    else:
        pairs = ((q, rq), (k, rk), (v, rv), (g, rg), (b, rb))
    eq = all(x.shape == y.shape and bool(torch.equal(x, y)) for x, y in pairs)
    del ref
    if eq:  # A shape that failed is checked again at its next call.
        _STATE["shapes"].append(key)
    _T["chk_eq" if eq else "chk_ne"] += 1
    if key in _DEFERRED:
        _DEFERRED.discard(key)
        _T["chk_pending"] -= 1
    if not eq:
        raise Refused(
            f"protenix_fpf_triatt_procuda ({LEVER}): ERROR: CUDA prologue output does not match the F1 reference "
            f"kernel for shape NI={key[0]} NJ={key[1]} ending={key[2]} padded={key[3]} head_major={key[4]}. Run with "
            f"MODEL_OPT_LEVERS_OFF={LEVER} and report this message."
        )


def _scratch_like(out):
    """Return reference output buffers with the same padded shapes as `out`."""
    q = out["q"]
    b = out["bias"]
    ref = {"q": torch.zeros_like(q), "k": torch.zeros_like(q), "v": torch.zeros_like(q), "bias": b.clone()}
    return ref


def _make_prologue(orig, B, head_major, HMmod=None):
    """Wrap a Triton prologue to run the CUDA kernel on supported calls."""

    def prologue(module, z, cch, cfg, ending, ln_arith="fused", out=None, write_x=False, **kw):
        if write_x or kw:
            _T["pass_wx"] += 1
            return (
                orig(module, z, cch, cfg, ending, ln_arith=ln_arith, out=out, write_x=write_x, **kw)
                if not head_major
                else orig(module, z, cch, cfg, ending, ln_arith=ln_arith, out=out, **kw)
            )
        if ln_arith != "welford" or not B.fits(z, cch):
            _T["pass_shape"] += 1
            return orig(module, z, cch, cfg, ending, ln_arith=ln_arith, out=out)
        if out is not None and head_major and HMmod is not None:
            HMmod.mark_padded_layout(out, "hm")
        res = B.launch(z, cch, bool(ending), out=out, head_major=head_major)
        _T["cuda"] += 1
        _T["hm" if head_major else "rm"] += 1
        if out is not None:
            _T["pad"] += 1
        NI, NJ = (int(z.shape[1]), int(z.shape[0])) if ending else (int(z.shape[0]), int(z.shape[1]))
        key = (
            NI,
            NJ,
            bool(ending),
            out is not None,
            bool(head_major),
            int(out["q"].shape[0]) if out is not None else 0,
        )
        if key not in _STATE["shapes"]:

            def ref_fn():
                if out is None:
                    return orig(module, z, cch, cfg, ending, ln_arith=ln_arith)
                scratch = _scratch_like(out)
                r = orig(module, z, cch, cfg, ending, ln_arith=ln_arith, out=scratch)
                if head_major and HMmod is not None:
                    pass
                return r

            _shape_check(key, res, ref_fn)
        return res

    prologue.__wrapped__ = orig
    prologue._procuda = "hm" if head_major else "rm"
    return prologue


def install(verbose=True):
    """Install the CUDA prologue (idempotent), raising an error if unsupported."""
    if _STATE["installed"]:
        return stats()
    if os.environ.get("PTX_BLK", "0") != "2":
        raise Refused("protenix_fpf_triatt_procuda: requires the BLK2 code path (PTX_BLK=2, set by the kit's env.sh)")
    if not torch.cuda.is_available():
        raise Refused("protenix_fpf_triatt_procuda: CUDA not available")
    cc = torch.cuda.get_device_capability()
    if cc[0] != 9:
        raise Refused(
            f"protenix_fpf_triatt_procuda: compute capability {cc[0]}.{cc[1]} not supported (the "
            "kernel is built for sm_90a)"
        )
    import fpf_mkpf as MKP

    st = getattr(MKP, "_STATE", {})
    if not st.get("installed") or "triatt_prologue" not in st.get("patched", ()):
        raise Refused(
            "protenix_fpf_triatt_procuda: requires the MK-PF F1 kernel to be enabled for the triangle "
            "attention prologue (PTX_MK_PF=F1)"
        )
    cells = st.get("cells") or MKP.resolve_cells()
    arith = os.environ.get("FPF_MKPF_LN", cells.get("ln_arith", "fused"))  # Keep in sync with fpf_mkpf.install().
    if arith != "welford":
        raise Refused(f"protenix_fpf_triatt_procuda: F1 configuration arith={arith} not supported, expected 'welford'")
    from . import binding as B

    try:
        B.load()
    except Exception as e:
        raise Refused(f"protenix_fpf_triatt_procuda: {e}")
    _STATE["manifest"] = {k: B.manifest().get(k) for k in ("so_sha256", "src_sha256", "nvcc", "arch", "built_utc")}
    _STATE["cells"] = dict(f1=dict(cells["f1"]["cfg"]), ln_arith=arith, mkpf_class=str(cells.get("class", "")))
    import fpf_mkpf.kernels as MK

    if not getattr(MK.prologue_ln, "_procuda", None):
        MK.prologue_ln = _make_prologue(MK.prologue_ln, B, head_major=False)
        _STATE["patched"].append("f1")
    HM = None
    for name in ("protenix_fpf_triatt_headsplit.prologue_hm", "fpf_triatt_headsplit.prologue_hm"):
        try:
            HM = __import__(name, fromlist=["prologue_ln_hm"])
            break
        except ImportError:
            continue
    if HM is not None and not getattr(HM.prologue_ln_hm, "_procuda", None):
        HM.prologue_ln_hm = _make_prologue(HM.prologue_ln_hm, B, head_major=True, HMmod=HM)
        _STATE["patched"].append("f1hm")
    _STATE["installed"] = True
    _STATE["why"] = (
        f"compute capability {cc[0]}.{cc[1]}, F1 configuration {cells['f1']['cfg']} arith={arith}, binary checksum "
        f"{_STATE['manifest'].get('so_sha256', '?')[:12]}"
    )
    try:
        import ptx_trunk2_levers as LEV

        LEV._STATS["applied"].append(marker()); LEV._STATS["procuda"] = _T
    except Exception:
        pass
    rep = os.environ.get("PTX_LEVER_REPORT")
    if rep:
        atexit.register(_write_report, rep)
    if verbose:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _say(f"v{__version__} installed: {marker()} :: {_STATE['why']} patched={_STATE['patched']}")
    return stats()
