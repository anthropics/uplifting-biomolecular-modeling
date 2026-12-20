"""Model-agnostic triangle multiplication (TriMul) that takes tensors, not modules.

Unsupported inputs raise TrimulUnsupported so callers can fall back to upstream code.

Precision class: bf16 tensor-core GEMMs with fp32 accumulation, fp32 LayerNorm statistics, fp32
gating, rounding points of the cuEq fused TriMul (Tier-2 vs an fp32 torch module; same class as
torch-under-bf16-autocast).
"""

import atexit, math, os, sys, json, torch
from . import __version__
from . import kernels as K
from . import cells as CELLS
from . import kdesc as KD

__all__ = [
    "trimul", "trimul_packed", "pack_weights", "supported", "TrimulUnsupported", "COUNTS", "N_MIN", "BATCH_MODE",
    "BATCH_MODES", "workspace_bytes", "probe", "SAME_CLASS_RMS", "SAME_CLASS_MAX",
]
# Default minimum N. Below it, cuEquivariance's TriMul runs a different (small-N PyTorch) algorithm,
# so upstream's code handles those sizes.
N_MIN = int(os.environ.get("FPF_TRIMUL_V4_NMIN", "101"))
_STOCK_ROUND = os.environ.get("FPF_TRIMUL_V4_STOCK_ROUND", "1") != "0"
BATCH_MODES = ("native", "loop")
BATCH_MODE = os.environ.get("FPF_TRIMUL_V4_BATCH", "native")
if BATCH_MODE not in BATCH_MODES:
    raise ImportError("FPF_TRIMUL_V4_BATCH=%r: must be one of %s" % (BATCH_MODE, BATCH_MODES))
COUNTS = {
    "version": __version__,
    "generic_calls": 0,
    "generic_served": 0,
    "unsupported": {},
    "first_call": None,
    "batch_mode": BATCH_MODE,
    "batched_calls": 0,
    "batch_loop_fallback": {},
    "probe": {},
    "kernels": K.LAUNCHES,
}
SAME_CLASS_RMS = 1.25  # Allowed RMS error vs fp64, as a multiple of PyTorch's error under bf16 autocast.
SAME_CLASS_MAX = 2.5  # Likewise for the maximum absolute error.
PROBE_CHUNK_BYTES = 128 << 20  # Memory budget per block of the fp64 reference in `probe`.
_PROBE_MEM = {"blocked_refs": 0, "max_block_rows": 0, "released": 0, "stamp_hits": 0, "stamp_writes": 0, "runs": 0}
PROBE_STAMP_SCHEMA = "opt_core.fpf_trimul_v4.probe_stamp/v1"  # A stamp is a passing probe result cached on disk.
PROBE_STAMP_LEAF = "fpf_trimul_v4"
PROBE_N = 128
_PROBES = {}
_WARM = set()


TrimulUnsupported = K.TrimulUnsupported  # Raised before any launch for unsupported inputs. `.reason` is a short tag.


def workspace_bytes(N, D, C=None, elem_out=2, pad=16, B=1):
    """Estimate the transient GPU memory, in bytes, that one call allocates.

    Free memory is not checked before a call.
    """
    N, D, pad, B = int(N), int(D), int(pad), int(B)
    Np = K.ceil_to(N, pad)
    return B * (3 * D * Np * Np * 2 + N * N * int(D if C is None else C) * int(elem_out))


def _log(msg):
    sys.stderr.write("[fpf_trimul_v4.generic] %s\n" % msg)
    sys.stderr.flush()


_DIRS = {"outgoing": True, "out": True, "incoming": False, "in": False}


def pack_weights(
    *,
    ln_in_w,
    ln_in_b,
    ln_out_w,
    ln_out_b,
    w_o,
    w_og,
    w_ag=None,
    w_ap=None,
    w_bg=None,
    w_bp=None,
    b_ag=None,
    b_ap=None,
    b_bg=None,
    b_bp=None,
    w_proj=None,
    b_proj=None,
    proj_split=("ag", "ap", "bg", "bp"),
    b_o=None,
    b_og=None,
    cache_owner=None,
    cache_key="default",
):
    """Pack TriMul weights, optionally caching them on `cache_owner`.

    Pass w_ag, w_ap, w_bg, w_bp as [D, C], or a fused w_proj [4D, C] with row blocks ordered by
    `proj_split`.
    """
    if cache_owner is not None:
        cache = getattr(cache_owner, "_fpf_cache", None)
        if cache is None:
            cache = cache_owner._fpf_cache = {}
        k = ("trimul_v4_generic", cache_key)
        if k in cache:
            return cache[k]
    if w_proj is not None:
        assert w_proj.dim() == 2 and w_proj.shape[0] % 4 == 0, "w_proj must be [4D, C]"
        D = w_proj.shape[0] // 4
        blocks = dict(zip(proj_split, torch.split(w_proj.detach(), D, 0)))
        bblocks = dict(zip(proj_split, torch.split(b_proj.detach(), D, 0))) if b_proj is not None else {}
        assert set(blocks) == {"ag", "ap", "bg", "bp"}, "proj_split must be a permutation of ('ag','ap','bg','bp')"
        w_ag, w_ap, w_bg, w_bp = blocks["ag"], blocks["ap"], blocks["bg"], blocks["bp"]
        if bblocks:
            b_ag, b_ap, b_bg, b_bp = bblocks["ag"], bblocks["ap"], bblocks["bg"], bblocks["bp"]
    assert all(t is not None for t in (w_ag, w_ap, w_bg, w_bp)), (
        "either w_ag, w_ap, w_bg and w_bp or w_proj must be given"
    )
    w = K.pack_generic(
        ln_in_w=ln_in_w,
        ln_in_b=ln_in_b,
        w_ag=w_ag,
        w_ap=w_ap,
        w_bg=w_bg,
        w_bp=w_bp,
        b_ag=b_ag,
        b_ap=b_ap,
        b_bg=b_bg,
        b_bp=b_bp,
        ln_out_w=ln_out_w,
        ln_out_b=ln_out_b,
        w_o=w_o,
        w_og=w_og,
        b_o=b_o,
        b_og=b_og,
    )
    if cache_owner is not None:
        cache_owner._fpf_cache[("trimul_v4_generic", cache_key)] = w
    return w


def supported(z, mask=None, *, weights=None, c_z=None, d_hidden=None, n_min=None, float16=False):
    """Return (ok, reason) without raising or launching anything."""
    try:
        _check(z, mask, weights, c_z, d_hidden, n_min=n_min, float16=float16)
        return True, "ok"
    except TrimulUnsupported as e:
        return False, e.reason


def _check(z, mask, w, c_z, d_hidden, *, n_min=None, float16=False):
    if not torch.is_tensor(z) or not z.is_cuda:
        raise TrimulUnsupported("device", "z must be a CUDA tensor")
    if z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        raise TrimulUnsupported("shape", "z must be [N,N,C] or [B,N,N,C], got %s" % (tuple(z.shape),))
    C = int(z.shape[-1])
    N = int(z.shape[-2])
    if c_z is not None and C != int(c_z):
        raise TrimulUnsupported("c_z", "z has C=%d, expected %d" % (C, c_z))
    if C not in K.SUPPORTED_C:
        raise TrimulUnsupported("c_z", "C=%d not in %s" % (C, K.SUPPORTED_C))
    if w is not None:
        if w["C"] != C:
            raise TrimulUnsupported("c_z", "weights packed for C=%d, z has %d" % (w["C"], C))
        if w["D"] not in K.SUPPORTED_D:
            raise TrimulUnsupported("d_hidden", "D=%d not in %s" % (w["D"], K.SUPPORTED_D))
    if d_hidden is not None and int(d_hidden) not in K.SUPPORTED_D:
        raise TrimulUnsupported("d_hidden", "D=%d not in %s" % (d_hidden, K.SUPPORTED_D))
    if z.dtype not in ((torch.float16,) if float16 else (torch.bfloat16, torch.float32)):
        raise TrimulUnsupported(
            "dtype",
            "unsupported z dtype %s (%s)"
            % (z.dtype, "float16=True needs float16" if float16 else "expected bf16 or fp32"),
        )
    nmin = N_MIN if n_min is None else int(n_min)
    if N < nmin:
        raise TrimulUnsupported("N<%d" % nmin, "N=%d" % N)
    if mask is not None:
        if (
            not torch.is_tensor(mask)
            or tuple(mask.shape[-2:]) != (N, N)
            or mask.dim() not in (2, 3)
            or (mask.dim() == 3 and z.dim() == 4 and mask.shape[0] not in (1, z.shape[0]))
            or (mask.dim() == 3 and z.dim() == 3 and mask.shape[0] != 1)
        ):
            raise TrimulUnsupported(
                "mask-shape", "mask shape %s does not match z shape %s" % (tuple(mask.shape), tuple(z.shape))
            )
    cfg = CELLS.cell_for(z.device)
    if cfg is None:  # No kernel config for this GPU, or the optimization is disabled.
        raise TrimulUnsupported(CELLS.off_word() or "no-cell", CELLS.INFO.get(str(z.device), {}).get("source", ""))
    D = int(w["D"]) if w is not None else (int(d_hidden) if d_hidden is not None else C)
    pr = _PROBES.get(
        (str(z.device), C, D, bool(w.get("has_bias")) if w is not None else False, z.dtype == torch.float32)
    )
    if pr is not None and not pr["ok"]:
        raise TrimulUnsupported("probe-failed", pr["line"])
    k1, k3 = K.resolve_cfg(cfg, C, D, bool(w.get("has_bias")) if w is not None else False)
    # Reject if even one [N, N, C] input is too large for one launch.
    lim = K.batch_launch_limit(1, N, k1, z.dtype == torch.float32, k3)
    if lim is not None:
        raise TrimulUnsupported(lim, "N=%d: too many token rows (N*N) in one pair representation" % N)
    return cfg


def trimul_packed(
    z, mask, *, outgoing, weights, residual=False, eps=1e-5, stock_round=None, pad=16, n_min=None, float16=False
):
    """Run TriMul with pre-packed weights and return a new tensor in z's dtype.

    The first call per configuration may run `probe` and compile Triton kernels.
    """
    wk = (
        str(z.device),
        int(weights["C"]),
        int(weights["D"]),
        bool(weights.get("has_bias")),
        z.dtype == torch.float32,
        bool(residual),
        mask is not None,
    )
    if wk not in _WARM:
        _WARM.add(wk)
        try:
            from opt_core.kernels.trimul import _pystack as _PS, stock_preload_once as _spo
        except ImportError:  # pragma: no cover
            return _trimul_packed(
                z,
                mask,
                outgoing=outgoing,
                weights=weights,
                residual=residual,
                eps=eps,
                stock_round=stock_round,
                pad=pad,
                n_min=n_min,
                float16=float16,
            )
        _spo()  # Preload cuEquivariance before the model imports it lazily.
        return _PS.padded_call(_trimul_packed, z, mask, outgoing=outgoing, weights=weights, residual=residual, eps=eps, stock_round=stock_round, pad=pad, n_min=n_min, float16=float16)
    return _trimul_packed(
        z,
        mask,
        outgoing=outgoing,
        weights=weights,
        residual=residual,
        eps=eps,
        stock_round=stock_round,
        pad=pad,
        n_min=n_min,
        float16=float16,
    )


def _trimul_packed(
    z, mask, *, outgoing, weights, residual=False, eps=1e-5, stock_round=None, pad=16, n_min=None, float16=False
):
    COUNTS["generic_calls"] += 1
    try:
        cfg = _check(z, mask, weights, None, None, n_min=n_min, float16=float16)
    except TrimulUnsupported as e:
        COUNTS["unsupported"][e.reason] = COUNTS["unsupported"].get(e.reason, 0) + 1
        raise
    N = int(z.shape[-2])
    pk = (str(z.device), int(weights["C"]), int(weights["D"]), bool(weights.get("has_bias")), z.dtype == torch.float32)
    if pk not in _PROBES:  # Run the numerics probe once per (device, C, D, bias, dtype).
        try:
            if probe(z.device, pk[1], pk[2], pk[3], pk[4]) is not None:
                # The probe may change the kernel config or reject this input, so check again.
                cfg = _check(z, mask, weights, None, None, n_min=n_min, float16=float16)
        except TrimulUnsupported as e:
            COUNTS["unsupported"][e.reason] = COUNTS["unsupported"].get(e.reason, 0) + 1
            raise
    zs = z if z.dim() == 4 else z.unsqueeze(0)
    B = int(zs.shape[0])
    sr = _STOCK_ROUND if stock_round is None else bool(stock_round)

    def fwd(zz, mm, c):
        try:
            return CELLS.run(
                lambda cc_: K.trimul_v4_forward(
                    zz, bool(outgoing), mm, weights, cc_, eps=eps, residual=bool(residual), stock_round=sr, pad=pad
                ),
                c,
                z.device,
            )
        except TrimulUnsupported as e:
            COUNTS["unsupported"][e.reason] = COUNTS["unsupported"].get(e.reason, 0) + 1
            raise

    lim = None
    if BATCH_MODE == "native" and B > 1:  # If the batch is too large for one launch, launch once per batch element.
        k1, k3 = K.resolve_cfg(cfg, weights["C"], weights["D"], bool(weights.get("has_bias")))
        lim = K.batch_launch_limit(B, N, k1, z.dtype == torch.float32, k3)
        if lim is not None:
            if lim not in COUNTS["batch_loop_fallback"]:
                print(
                    "[fpf_trimul_v4.generic] BATCH LOOP FALLBACK: %s (B = %d, N = %d). Batches over this limit run "
                    "one element at a time (same output, slower)." % (lim, B, N),
                    file=sys.stderr,
                    flush=True,
                )
            COUNTS["batch_loop_fallback"][lim] = COUNTS["batch_loop_fallback"].get(lim, 0) + 1
    if (BATCH_MODE == "native" and lim is None) or B == 1:
        zc = zs if zs.is_contiguous() else zs.contiguous()
        out = fwd(zc, mask, cfg)
        if B > 1:
            COUNTS["batched_calls"] += 1
    else:
        ms = None
        if mask is not None:
            ms = mask if mask.dim() == 3 else mask.unsqueeze(0)
            if ms.shape[0] != B:
                ms = ms.expand(B, N, N)
        outs = []
        for bi in range(B):
            zb = zs[bi] if zs[bi].is_contiguous() else zs[bi].contiguous()
            mb = None if ms is None else ms[bi]
            outs.append(fwd(zb, mb, cfg))
        out = torch.stack(outs, 0)
    out = out[0] if z.dim() == 3 else out
    COUNTS["generic_served"] += 1
    if COUNTS["first_call"] is None:
        COUNTS["first_call"] = {
            "N": N,
            "B": B,
            "batch_mode": BATCH_MODE,
            "pad": pad,
            "C": weights["C"],
            "D": weights["D"],
            "dir": "out" if outgoing else "in",
            "residual": bool(residual),
            "mask": mask is not None,
            "bias": bool(weights.get("has_bias")),
            "dtype": str(z.dtype),
            "device": torch.cuda.get_device_name(z.device),
        }
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                "FIRST CALL: %s %s cfg=%s cells_sha=%s"
                % (
                    COUNTS["first_call"],
                    CELLS.cell_word(z.device),
                    json.dumps(CELLS.cell_for(z.device)),
                    CELLS.cells_sha(),
                )
            )
    return out


def probe_sizes(cfg, C, D, has_bias, in_f32):
    """Return the values of N that the probe checks.

    The kernels in kdesc.py only run at padded N >= N_MIN_DESC, so PROBE_N alone would miss them.
    """
    sizes = [PROBE_N]
    k1, k3 = K.resolve_cfg(cfg, int(C), int(D), bool(has_bias))
    if not in_f32 and KD.HAS_TD and any(KD.names_desc(k1, k3)) and KD.N_MIN_DESC > PROBE_N:
        sizes.append(int(KD.N_MIN_DESC))
    return sizes


def _report():
    if any(not str(k).startswith("N<") for k in COUNTS["unsupported"]) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        if COUNTS["generic_calls"]:
            _log("COUNTS " + json.dumps(COUNTS, default=str))


atexit.register(_report)


def probe(device, C, D, has_bias, in_f32):
    """Compare the kernels with an fp64 reference and cache the result.

    During CUDA graph capture, return None unless this process already has a result.
    """
    key = (str(device), int(C), int(D), bool(has_bias), bool(in_f32))
    if key in _PROBES:
        return _PROBES[key]
    if torch.cuda.is_current_stream_capturing():
        if not COUNTS["probe"].get("deferred"):
            COUNTS["probe"]["deferred"] = True
            _log(
                "warm probe deferred: CUDA graph capture in progress. The kernel runs unchecked until its "
                "next call outside capture."
            )
        return None
    cfg = CELLS.cell_for(device)
    if cfg is None:
        return None
    C, D = int(C), int(D)
    sizes = probe_sizes(cfg, C, D, has_bias, in_f32)
    try:
        facts = probe_stamp_facts(device, C, D, has_bias, in_f32, sizes)
        st = probe_stamp_read(facts)
    except _STAMP_ERRORS + (AssertionError, LookupError):
        facts, st = None, None
    if st is not None:  # Reuse a passing result cached by an earlier process.
        rec = dict(st.get("record") or {})
        line = (
            "warm probe (C=%d, D=%d, %s, %s input, N=%s) %s: passed on an earlier run with the same GPU and "
            "library versions (%s), enabled"
            % (
                C,
                D,
                "bias" if has_bias else "no bias",
                "fp32" if in_f32 else "bf16",
                "+".join(str(n) for n in sizes),
                CELLS.cell_word(device),
                st.get("_path", "-"),
            )
        )
        _PROBES[key] = {
            "ok": True,
            "ratio_max": float(rec.get("ratio_max", 0.0)),
            "ratio_rms": float(rec.get("ratio_rms", 0.0)),
            "cell": CELLS.cell_word(device),
            "line": line,
            "stamp": "hit",
        }
        COUNTS["probe"][
            "%s C%d D%d %s %s" % (key[0], C, D, "bias" if has_bias else "nobias", "f32" if in_f32 else "bf16")
        ] = {"ok": True, "stamp": "hit"}
        _PROBE_MEM["stamp_hits"] += 1
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(line)
        return _PROBES[key]
    g = torch.Generator(device="cpu").manual_seed(5489)
    rnd = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float32)
    raw = dict(
        ln_in_w=1.0 + 0.1 * rnd(C),
        ln_in_b=0.1 * rnd(C),
        w_ag=rnd(D, C) * C**-0.5,
        w_ap=rnd(D, C) * C**-0.5,
        w_bg=rnd(D, C) * C**-0.5,
        w_bp=rnd(D, C) * C**-0.5,
        ln_out_w=1.0 + 0.1 * rnd(D),
        ln_out_b=0.1 * rnd(D),
        w_o=rnd(C, D) * D**-0.5,
        w_og=rnd(C, C) * C**-0.5,
    )
    if has_bias:
        raw.update(
            b_ag=0.1 * rnd(D),
            b_ap=0.1 * rnd(D),
            b_bg=0.1 * rnd(D),
            b_bp=0.1 * rnd(D),
            b_o=0.1 * rnd(C),
            b_og=0.1 * rnd(C),
        )
    raw = {k: v.to(device) for k, v in raw.items()}
    w = pack_weights(**raw)
    worst = {"max": 0.0, "rms": 0.0}
    _PROBE_MEM["runs"] += 1
    try:
        with torch.no_grad():
            for n in sizes:
                z = rnd(n, n, C).to(device=device, dtype=torch.float32 if in_f32 else torch.bfloat16)
                for outgoing in (True, False):
                    served = CELLS.run(
                        lambda c: K.trimul_v4_forward(
                            z, outgoing, None, w, c, eps=1e-5, residual=False, stock_round=_STOCK_ROUND, pad=16
                        ),
                        CELLS.cell_for(device) or cfg,
                        device,
                    )
                    with torch.autocast("cuda", torch.bfloat16):
                        cls = reference_torch(
                            z, None, direction="outgoing" if outgoing else "incoming", dtype=torch.float32, **raw
                        )
                    stt = probe_error_stats(
                        served, cls, z, None, direction="outgoing" if outgoing else "incoming", raw=raw
                    )
                    del cls
                    # max() below would ignore a NaN, so record infinite error.
                    if not math.isfinite(stt["ss_s"] + stt["ss_c"]):
                        worst = {"max": math.inf, "rms": math.inf}
                    worst["max"] = max(worst["max"], stt["max_s"] / max(stt["max_c"], 1e-30))
                    worst["rms"] = max(
                        worst["rms"],
                        (stt["ss_s"] / stt["count"]) ** 0.5 / max((stt["ss_c"] / stt["count"]) ** 0.5, 1e-30),
                    )
                    del served
                del z
    finally:
        del w, raw
        release_probe_memory()
    ok = worst["rms"] <= SAME_CLASS_RMS and worst["max"] <= SAME_CLASS_MAX
    shape = "C=%d, D=%d, %s, %s in" % (C, D, "bias" if has_bias else "no bias", "fp32" if in_f32 else "bf16")
    line = (
        "warm probe (%s, N=%s, outgoing and incoming) %s: error vs fp64 is %.2fx (rms) and %.2fx (max) that of the "
        "bf16-autocast reference (limits: rms <= %.2fx, max <= %.1fx): %s"
        % (
            shape,
            "+".join(str(n) for n in sizes),
            CELLS.cell_word(device),
            worst["rms"],
            worst["max"],
            SAME_CLASS_RMS,
            SAME_CLASS_MAX,
            "served" if ok else "this optimization cannot run for this shape (probe-failed), falling back",
        )
    )
    _PROBES[key] = {
        "ok": ok,
        "ratio_max": worst["max"],
        "ratio_rms": worst["rms"],
        "cell": CELLS.cell_word(device),
        "line": line,
        "stamp": "-",
    }
    if ok and facts is not None:  # Only passing results are cached on disk.
        pth = probe_stamp_write(
            facts,
            {
                "ok": True,
                "ratio_max": round(worst["max"], 6),
                "ratio_rms": round(worst["rms"], 6),
                "sizes": sizes,
                "cell": CELLS.cell_word(device),
            },
        )
        _PROBES[key]["stamp"] = "written:%s" % pth if pth else "unwritable"
    COUNTS["probe"][
        "%s C%d D%d %s %s" % (key[0], C, D, "bias" if has_bias else "nobias", "f32" if in_f32 else "bf16")
    ] = {
        "ok": ok,
        "ratio_max": round(worst["max"], 3),
        "ratio_rms": round(worst["rms"], 3),
        "cell": CELLS.cell_word(device),
    }
    if not ok or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(line)
    return _PROBES[key]


def probe_memory_stats():
    return dict(_PROBE_MEM)


def release_probe_memory():
    import gc

    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    _PROBE_MEM["released"] += 1


def probe_block_rows(n, C, D, esize, chunk_bytes=PROBE_CHUNK_BYTES):
    per_row = 6 * int(n) * max(int(C), int(D)) * int(esize)
    return max(1, min(int(n), int(chunk_bytes) // max(1, per_row)))


def reference_torch_blocks(
    z,
    mask,
    *,
    direction,
    dtype=torch.float32,
    block_rows=None,
    chunk_bytes=PROBE_CHUNK_BYTES,
    residual=False,
    eps=1e-5,
    **w,
):
    """Yield the output of `reference_torch` for a 3-D z as (row slice, column slice, block)."""
    import torch.nn.functional as F

    t = lambda x: None if x is None else x.detach().to(dtype)
    n, C = int(z.shape[0]), int(z.shape[-1])
    D = int(w["w_ap"].shape[0])
    rows = (
        int(block_rows)
        if block_rows
        else probe_block_rows(n, C, D, torch.empty((), dtype=dtype).element_size(), chunk_bytes)
    )
    _PROBE_MEM["blocked_refs"] += 1
    _PROBE_MEM["max_block_rows"] = max(_PROBE_MEM["max_block_rows"], rows)
    out_dir = _DIRS[direction]
    lw, lb, low, lob = t(w["ln_in_w"]), t(w["ln_in_b"]), t(w["ln_out_w"]), t(w["ln_out_b"])
    wag, bag, wap, bap = t(w["w_ag"]), t(w.get("b_ag")), t(w["w_ap"]), t(w.get("b_ap"))
    wbg, bbg, wbp, bbp = t(w["w_bg"]), t(w.get("b_bg")), t(w["w_bp"]), t(w.get("b_bp"))
    wo, bo, wog, bog = t(w["w_o"]), t(w.get("b_o")), t(w["w_og"]), t(w.get("b_og"))

    def ln_in(zpart):
        return F.layer_norm(zpart.detach().to(dtype), (C,), lw, lb, eps)

    def proj(x, wg, bg, wp, bp, mpart):
        v = torch.sigmoid(F.linear(x, wg, bg)) * F.linear(x, wp, bp)
        return v if mpart is None else v * mpart

    def mrows(sl, cols=None):
        if mask is None:
            return None
        m = mask.to(dtype)
        return (m[sl] if cols is None else m[:, cols]).unsqueeze(-1)

    for i0 in range(0, n, rows):
        I = slice(i0, min(n, i0 + rows))
        if out_dir:
            a_I = proj(ln_in(z[I]), wag, bag, wap, bap, mrows(I))
        else:
            a_I = proj(ln_in(z[:, I]), wag, bag, wap, bap, mrows(None, I))
        for j0 in range(0, n, rows):
            J = slice(j0, min(n, j0 + rows))
            if out_dir:
                b_J = proj(ln_in(z[J]), wbg, bbg, wbp, bbp, mrows(J))
                X = torch.einsum("ikd,jkd->ijd", a_I, b_J)
            else:
                b_J = proj(ln_in(z[:, J]), wbg, bbg, wbp, bbp, mrows(None, J))
                X = torch.einsum("kid,kjd->ijd", a_I, b_J)
            del b_J
            zIJ = z[I][:, J]
            x_IJ = ln_in(zIJ)
            o = torch.sigmoid(F.linear(x_IJ, wog, bog)) * F.linear(F.layer_norm(X, (D,), low, lob, eps), wo, bo)
            if residual:
                o = o + zIJ.detach().to(dtype)
            del X, x_IJ
            yield I, J, o
        del a_I


def probe_error_stats(served, cls, z, mask, *, direction, raw, chunk_bytes=PROBE_CHUNK_BYTES, block_rows=None):
    """Return error statistics, streaming the fp64 reference over output blocks."""
    n, C = int(z.shape[0]), int(z.shape[-1])
    D = int(raw["w_ap"].shape[0])
    rows = int(block_rows) if block_rows else probe_block_rows(n, C, D, 8, chunk_bytes)
    out = {"max_s": 0.0, "max_c": 0.0, "ss_s": 0.0, "ss_c": 0.0, "count": 0}
    for I, J, r64 in reference_torch_blocks(z, mask, direction=direction, dtype=torch.float64, block_rows=rows, **raw):
        e_s = served[I][:, J].double() - r64
        e_c = cls[I][:, J].double() - r64
        out["max_s"] = max(out["max_s"], float(e_s.abs().max()))
        out["max_c"] = max(out["max_c"], float(e_c.abs().max()))
        out["ss_s"] += float(e_s.pow(2).sum(dtype=torch.float64))
        out["ss_c"] += float(e_c.pow(2).sum(dtype=torch.float64))
        out["count"] += int(e_s.numel())
        del e_s, e_c, r64
    return out


_PKG_DIGEST = {}


def package_digest():
    """Return a sha256 over this package's .py and .json files."""
    if "d" not in _PKG_DIGEST:
        import hashlib

        h = hashlib.sha256()
        here = os.path.dirname(os.path.abspath(__file__))
        for fn in sorted(os.listdir(here)):
            if fn.endswith((".py", ".json")):
                with open(os.path.join(here, fn), "rb") as fh:
                    h.update(fn.encode())
                    h.update(b"\0")
                    h.update(fh.read())
                    h.update(b"\0")
        _PKG_DIGEST["d"] = h.hexdigest()
    return _PKG_DIGEST["d"]


def probe_stamp_facts(device, C, D, has_bias, in_f32, sizes):
    """Return the key for a cached probe result, or None if device info is unavailable."""
    import collections

    try:
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        cc = "%d.%d" % tuple(torch.cuda.get_device_capability(idx))
        name = torch.cuda.get_device_name(idx)
        try:
            drv = int(torch.cuda.driver_version()) if hasattr(torch.cuda, "driver_version") else None
        except (RuntimeError, AttributeError, TypeError):
            drv = None
        try:
            import triton

            tv = str(triton.__version__)
        except ImportError:
            tv = None
        return collections.OrderedDict(
            [
                ("schema", PROBE_STAMP_SCHEMA),
                ("package", "fpf_trimul_v4"),
                ("version", str(__version__)),
                ("digest", package_digest()),
                ("C", int(C)),
                ("D", int(D)),
                ("bias", bool(has_bias)),
                ("in_f32", bool(in_f32)),
                ("sizes", [int(n) for n in sizes]),
                ("cell", str(CELLS.cell_word(device))),
                ("bars", [SAME_CLASS_RMS, SAME_CLASS_MAX]),
                ("cc", cc),
                ("device_name", name),
                ("driver_version", drv),
                ("cuda_version", str(getattr(torch.version, "cuda", None))),
                ("torch", str(torch.__version__)),
                ("triton", tv),
                ("python", sys.version.split()[0]),
            ]
        )
    except _STAMP_ERRORS + (AssertionError,):
        return None


_STAMP_ERRORS = (ImportError, OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError)


def _stamp_api():
    """Import the on-disk cache helpers, or return None.

    The import is absolute because this package may be loaded as top-level `fpf_trimul_v4`.
    """
    import importlib

    try:
        return importlib.import_module("opt_core.kernels.trimul.native")
    except ImportError:
        return None


def probe_stamp_read(facts):
    if facts is None:
        return None
    try:
        NV = _stamp_api()
        if NV is None or not hasattr(NV, "stamp_dirs"):
            return None
        for kind, d in NV.stamp_dirs(leaf=PROBE_STAMP_LEAF):
            st = NV.stamp_read(d, facts)
            if st is not None:
                st["_kind"] = kind
                return st
    except _STAMP_ERRORS:
        return None
    return None


def probe_stamp_write(facts, record):
    if facts is None:
        return None
    try:
        NV = _stamp_api()
        if NV is None or not hasattr(NV, "stamp_dirs"):
            return None
        for _kind, d in NV.stamp_dirs(leaf=PROBE_STAMP_LEAF):
            if os.access(d, os.W_OK | os.X_OK):
                pth = NV.stamp_write(d, facts, {"record": record, "gate_note": "fpf_trimul_v4 warm probe PASSED"})
                if pth:
                    _PROBE_MEM["stamp_writes"] += 1
                return pth
    except _STAMP_ERRORS:
        return None
    return None


def probe_all_classes(device=None, log=print):
    """Run the probe for every supported combination of C, D, bias and dtype."""
    dev = torch.device(device if device is not None else "cuda")
    out = []
    for C in K.SUPPORTED_C:
        for D in K.SUPPORTED_D:
            for has_bias in (False, True):
                for in_f32 in (False, True):
                    try:
                        rec = probe(dev, C, D, has_bias, in_f32)
                    except TrimulUnsupported as e:
                        rec = {"ok": False, "line": "unsupported: %s" % getattr(e, "reason", e)}
                    out.append(((C, D, has_bias, in_f32), rec))
                    if log:
                        log(
                            "[fpf_trimul_v4 probe] C=%d D=%d %s %s: %s"
                            % (
                                C,
                                D,
                                "bias" if has_bias else "nobias",
                                "f32" if in_f32 else "bf16",
                                "-"
                                if rec is None
                                else ("%s (stamp %s)" % ("ok" if rec.get("ok") else "REFUSED", rec.get("stamp", "-"))),
                            )
                        )
    return out


def trimul(
    z,
    mask=None,
    *,
    direction,
    weights=None,
    residual=False,
    eps=1e-5,
    pad=16,
    ln_in_w=None,
    ln_in_b=None,
    w_ag=None,
    w_ap=None,
    w_bg=None,
    w_bp=None,
    b_ag=None,
    b_ap=None,
    b_bg=None,
    b_bp=None,
    w_proj=None,
    b_proj=None,
    proj_split=("ag", "ap", "bg", "bp"),
    ln_out_w=None,
    ln_out_b=None,
    w_o=None,
    w_og=None,
    b_o=None,
    b_og=None,
    cache_owner=None,
    cache_key="default",
    n_min=None,
    float16=False,
):
    """Apply triangle multiplication using packed or raw weights.

    With `cache_owner`, use a distinct `cache_key` for each weight set on that owner.
    """
    if direction not in _DIRS:
        raise TrimulUnsupported("direction", repr(direction))
    if weights is None:
        weights = pack_weights(
            ln_in_w=ln_in_w,
            ln_in_b=ln_in_b,
            w_ag=w_ag,
            w_ap=w_ap,
            w_bg=w_bg,
            w_bp=w_bp,
            b_ag=b_ag,
            b_ap=b_ap,
            b_bg=b_bg,
            b_bp=b_bp,
            w_proj=w_proj,
            b_proj=b_proj,
            proj_split=proj_split,
            ln_out_w=ln_out_w,
            ln_out_b=ln_out_b,
            w_o=w_o,
            w_og=w_og,
            b_o=b_o,
            b_og=b_og,
            cache_owner=cache_owner,
            cache_key=cache_key,
        )
    return trimul_packed(
        z,
        mask,
        outgoing=_DIRS[direction],
        weights=weights,
        residual=residual,
        eps=eps,
        pad=pad,
        n_min=n_min,
        float16=float16,
    )


def reference_torch(
    z,
    mask,
    *,
    direction,
    ln_in_w,
    ln_in_b,
    w_ag,
    w_ap,
    w_bg,
    w_bp,
    ln_out_w,
    ln_out_b,
    w_o,
    w_og,
    b_ag=None,
    b_ap=None,
    b_bg=None,
    b_bp=None,
    b_o=None,
    b_og=None,
    residual=False,
    eps=1e-5,
    dtype=torch.float32,
):
    """Compute TriMul in plain PyTorch at `dtype`."""
    import torch.nn.functional as F

    t = lambda x: None if x is None else x.detach().to(dtype)
    zz = z.detach().to(dtype)
    C = zz.shape[-1]
    D = w_ap.shape[0]
    x = F.layer_norm(zz, (C,), t(ln_in_w), t(ln_in_b), eps)
    m = None if mask is None else mask.to(dtype).unsqueeze(-1)

    def proj(wg, bg, wp, bp):
        v = torch.sigmoid(F.linear(x, t(wg), t(bg))) * F.linear(x, t(wp), t(bp))
        return v if m is None else v * m

    a = proj(w_ag, b_ag, w_ap, b_ap)
    b = proj(w_bg, b_bg, w_bp, b_bp)
    if _DIRS[direction]:
        X = torch.einsum("...ikd,...jkd->...ijd", a, b)
    else:
        X = torch.einsum("...kid,...kjd->...ijd", a, b)
    del a, b  # Free a and b before the LayerNorm over D, where memory peaks.
    o = torch.sigmoid(F.linear(x, t(w_og), t(b_og))) * F.linear(
        F.layer_norm(X, (D,), t(ln_out_w), t(ln_out_b), eps), t(w_o), t(b_o)
    )
    return o + zz if residual else o
