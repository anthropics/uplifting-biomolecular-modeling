# SPDX-License-Identifier: Apache-2.0
"""Exact-mode triangle multiplicative update for Protenix on Hopper GPUs.

Handles triangle_multiplicative == "cuequivariance" with c_z == c_hidden == 256, bf16 CUDA input
under bf16 autocast, one square pair tensor [N, N, C] or [1, N, N, C], and a 0/1 mask of shape
[N, N] or [1, N, N], or none. N must be above 100, since cuEquivariance itself takes another
function at N <= 100. Other calls run upstream's forward.

A one-time self-test per direction raises TrimulTxUnavailable if results differ from upstream.

Output == the stock module's output bit for bit: both LayerNorms run inside K1 / K3 with a summation
order chosen so results are bitwise identical to the stock op for supported shapes, the contraction
is the stock expression on unpadded planes (the stock cuBLAS problem), projection / gating /
residual arithmetic in the stock order.
"""

import atexit, json, sys
import torch
from . import ops

N_MIN_EXCLUSIVE = 100
# Self-check sizes that cover both summation trees of the stock transposing LayerNorm (N % 4 == 0 |
# != 0) and both plane layouts (direct | packed).
LIVECHECK_N = (160, 162)
COUNTS = {
    "provider": "protenix_fpf_trimul_tx.exact",
    "calls": 0,
    "served": 0,
    "fallback": {},
    "first_call": None,
    "loaded": None,
    "livecheck": {},
    "cannot_run": None,
    "kernel_error": None,
}
_SAID = set()


def _log(msg):
    sys.stderr.write("[protenix_fpf_trimul_tx.exact] %s\n" % msg)
    sys.stderr.flush()


def _fallback(reason, module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative):
    import fpf

    COUNTS["fallback"][reason] = COUNTS["fallback"].get(reason, 0) + 1
    if reason not in _SAID and len(_SAID) < 12:
        _SAID.add(reason)
        _log(
            "Falling back to the original implementation for this call (reason: %s; N=%s c=%s)"
            % (reason, z.shape[-2] if z.dim() >= 2 else "?", z.shape[-1])
        )
    return fpf.original("trimul_out" if module._outgoing else "trimul_in")(
        module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative
    )


def _stock_forward(module):
    try:
        import fpf

        return fpf.original("trimul_out" if module._outgoing else "trimul_in")
    except ImportError:
        return type(module).forward


def _livecheck(module, w, inplace_safe, _add_with_inplace, _inplace_chunk_size):
    """Check once per direction that the kernel output matches upstream bit for bit.

    Raise TrimulTxUnavailable on a mismatch.
    """
    key = "out" if module._outgoing else "in"
    if key in COUNTS["livecheck"]:
        return
    dev = next(module.parameters()).device
    residual = bool(inplace_safe is True and _add_with_inplace)
    for n in LIVECHECK_N:
        z, mask, _ = ops._closed_form_inputs(n, dev)
        with torch.no_grad():
            ref = _stock_forward(module)(
                module,
                z.reshape(1, n, n, ops.C).clone(),
                mask.reshape(1, n, n).clone(),
                inplace_safe,
                _add_with_inplace,
                _inplace_chunk_size,
                "cuequivariance",
            )
            out = ops.trimul_exact(z, bool(module._outgoing), mask, w, residual=residual)
        torch.cuda.synchronize(dev)
        ref = ref.reshape(n, n, ops.C)
        if not torch.equal(out, ref):
            d = (out.float() - ref.float()).abs()
            COUNTS["livecheck"][key] = "NE@%d" % n
            reason = (
                "livecheck: exact path != the installed cuEquivariance TriMul on the N=%d closed-form tile "
                "(%s: %d of %d elements differ, max |d| %.3g) — a cuEquivariance version / "
                "tile-configuration change moved the stock bits"
                % (n, key, int((out != ref).sum()), out.numel(), d.max().item())
            )
            COUNTS["cannot_run"] = reason
            _log("CANNOT RUN (kernel unavailable): %s" % reason)
            raise ops.TrimulTxUnavailable(reason)
    COUNTS["livecheck"][key] = "eq"
    _log(
        "livecheck=eq (%s, N=%s closed-form tiles, this process's installed cuEquivariance TriMul, residual=%s)"
        % (key, "/".join(str(n) for n in LIVECHECK_N), residual)
    )


def _weights(module):
    cache = getattr(module, "_fpf_cache", None)
    if cache is None:
        cache = module._fpf_cache = {}
    key = ("trimul_tx", torch.bfloat16)
    if key not in cache:
        cache[key] = ops.pack_weights(module)
    return cache[key]


def fn(
    module,
    z,
    mask=None,
    inplace_safe=False,
    _add_with_inplace=False,
    _inplace_chunk_size=256,
    triangle_multiplicative="torch",
):
    COUNTS["calls"] += 1
    fb = lambda why: _fallback(
        why, module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative
    )
    if triangle_multiplicative != "cuequivariance":
        return fb("backend!=cuequivariance")
    if int(getattr(module, "c_z", 0)) != ops.C or int(getattr(module, "c_hidden", 0)) != ops.C or z.shape[-1] != ops.C:
        return fb("c!=256")
    if not z.is_cuda or z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3] or (z.dim() == 4 and z.shape[0] != 1):
        return fb("shape/batch")
    N = int(z.shape[-2])
    if N <= N_MIN_EXCLUSIVE:
        return fb("N<=%d" % N_MIN_EXCLUSIVE)
    if (
        not (torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        or z.dtype != torch.bfloat16
    ):
        return fb("not-bf16-autocast")
    if mask is not None and (tuple(mask.shape[-2:]) != (N, N) or mask.numel() != N * N):
        return fb("mask-shape")
    if torch.cuda.get_device_capability(z.device) != (9, 0):
        return fb("cc!=9.0")
    if COUNTS["cannot_run"]:
        raise ops.TrimulTxUnavailable(COUNTS["cannot_run"])
    try:
        ops.load()
    except ops.TrimulTxUnavailable as e:
        COUNTS["cannot_run"] = e.reason
        _log("CANNOT RUN (kernel unavailable): %s" % e.reason)
        raise
    if COUNTS["loaded"] is None:
        COUNTS["loaded"] = ops._STATE["loaded"]
        _log("loaded %s loadcheck=%s" % (json.dumps(ops._STATE["loaded"]), "ok" if ops._STATE["loadcheck"] else "-"))
    w = _weights(module)
    _livecheck(module, w, inplace_safe, _add_with_inplace, _inplace_chunk_size)
    residual = bool(inplace_safe is True and _add_with_inplace)
    zz = z.reshape(N, N, ops.C)
    if not zz.is_contiguous():
        zz = zz.contiguous()
    mm = None
    if mask is not None:
        mm = mask.reshape(N, N)
        if mm.dtype != torch.float32:
            mm = mm.to(torch.float32)
        mm = mm.contiguous()
    try:
        out = ops.trimul_exact(zz, bool(module._outgoing), mm, w, residual=residual)
    except ops.TrimulTxUnavailable:
        raise
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        COUNTS["kernel_error"] = repr(e)[:300]
        _log("KERNEL ERROR (raised): %r" % (e,))
        raise
    out = out.reshape(z.shape)
    COUNTS["served"] += 1
    if COUNTS["first_call"] is None:
        COUNTS["first_call"] = {
            "N": N,
            "dir": "out" if module._outgoing else "in",
            "residual": residual,
            "mask": mask is not None,
            "device": torch.cuda.get_device_name(z.device),
        }
        _log("FIRST CALL: %s %s" % (json.dumps(COUNTS["first_call"]), ops.describe()))
    return out


def _report():
    _log("COUNTS " + json.dumps(COUNTS, default=str))
    try:
        import ptx_trunk2_levers as LEV

        LEV._STATS["protenix_fpf_trimul_tx.exact"] = dict(COUNTS)
    except Exception:
        pass


atexit.register(_report)
