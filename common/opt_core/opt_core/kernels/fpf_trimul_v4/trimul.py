"""Fused triangle multiplication forward for bf16 pair tensors with 256 channels.

Unsupported inputs fall back to the upstream forward, but kernel failures raise. With `inplace_safe`
and `_add_with_inplace`, the result is a new tensor z + update, as in upstream's
cuEquivariance path.
"""

import os, sys, json, atexit, torch
from . import __version__
from . import kernels as K
from . import cells as CELLS
from . import generic as G

__all__ = ["fn", "COUNTS", "cells_sha"]
# cuEquivariance uses a different PyTorch code path below this N, so fall back to upstream.
N_MIN = int(os.environ.get("FPF_TRIMUL_V4_NMIN", "101"))
_CFG_OVERRIDE = CELLS._CFG_OVERRIDE
_STOCK_ROUND = os.environ.get("FPF_TRIMUL_V4_STOCK_ROUND", "1") != "0"
COUNTS = {
    "version": __version__,
    "calls": 0,
    "served": 0,
    "fallback": {},
    "cell": None,
    "first_call": None,
    "engineering": bool(_CFG_OVERRIDE),
    "stock_round": _STOCK_ROUND,
}
_SAID = set()


def _log(msg):
    sys.stderr.write("[fpf_trimul_v4] %s\n" % msg)
    sys.stderr.flush()


def cells_sha():
    return CELLS.cells_sha()


def _cell_for(device):
    cfg = CELLS.cell_for(device)
    COUNTS["cell"] = CELLS.INFO.get(str(device))
    return cfg


def _fallback(reason, module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative):
    import fpf

    COUNTS["fallback"][reason] = COUNTS["fallback"].get(reason, 0) + 1
    if reason not in _SAID and len(_SAID) < 12:
        _SAID.add(reason)
        _log(
            "falling back to the original forward (reason: %s, N=%s c=%s)"
            % (reason, z.shape[-2] if z.dim() >= 2 else "?", z.shape[-1])
        )
    return fpf.original("trimul_out" if module._outgoing else "trimul_in")(
        module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative
    )


def _weights(module, cdt):
    cache = getattr(module, "_fpf_cache", None)
    if cache is None:
        cache = module._fpf_cache = {}
    key = ("trimul_v4", cdt)
    if key not in cache:
        cache[key] = K.pack_weights(module, cdt)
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
    if int(getattr(module, "c_z", 0)) != 256 or int(getattr(module, "c_hidden", 0)) != 256 or z.shape[-1] != 256:
        return fb("c!=256")
    if not z.is_cuda or z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        return fb("shape/device")
    N = int(z.shape[-2])
    if N < N_MIN:
        return fb("N<%d" % N_MIN)
    if (
        not (torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        or z.dtype != torch.bfloat16
    ):
        return fb("not-bf16-autocast")
    if mask is not None and tuple(mask.shape[-2:]) != (N, N):
        return fb("mask-shape")
    cfg = _cell_for(z.device)
    if cfg is None:
        if CELLS.off_word():  # Kernel was disabled earlier in this process, so raise instead of falling back.
            COUNTS["cannot_run"] = CELLS.off_word()
            raise G.TrimulUnsupported(CELLS.off_word(), CELLS.INFO.get(str(z.device), {}).get("source", ""))
        return fb("no-cell")
    w = _weights(module, torch.bfloat16)
    residual = bool(inplace_safe is True and _add_with_inplace)
    if mask is not None and mask.dim() == 3 and z.dim() == 3 and mask.shape[0] != 1:
        return fb("mask-shape")
    try:
        out = G.trimul_packed(
            z, mask, outgoing=bool(module._outgoing), weights=w, residual=residual, eps=1e-5, stock_round=_STOCK_ROUND
        )
    except G.TrimulUnsupported as e:
        if e.cannot_run:
            COUNTS["cannot_run"] = e.reason
            raise
        return fb("generic:" + e.reason)
    except Exception as e:
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        COUNTS["kernel_error"] = repr(e)[:300]
        _log("KERNEL ERROR (re-raised): %r" % (e,))
        raise
    COUNTS["served"] += 1
    if COUNTS["first_call"] is None:
        COUNTS["first_call"] = {
            "N": N,
            "dir": "out" if module._outgoing else "in",
            "residual": residual,
            "mask": mask is not None,
            "device": torch.cuda.get_device_name(z.device),
        }
        _log(
            "FIRST CALL: %s %s cfg=%s cells_sha=%s stock_round=%s"
            % (
                COUNTS["first_call"],
                CELLS.cell_word(z.device),
                json.dumps(_cell_for(z.device)),
                cells_sha(),
                _STOCK_ROUND,
            )
        )
    return out


def _report():
    _log("COUNTS " + json.dumps(COUNTS, default=str))
    try:
        import ptx_trunk2_levers as LEV

        LEV._STATS["fpf_trimul_v4"] = dict(COUNTS)
    except Exception:
        pass


atexit.register(_report)
