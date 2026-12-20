# Fused kernels for the outer product mean in xfold's MSA module (inference only).
#
# Enabling `opm` replaces the forward methods of xfold.nn.primitives.OuterProductMean and
# xfold.nn.pairformer.EvoformerBlock. Unsupported inputs fall back to upstream. Results are close to
# upstream's but not bit-identical.
import sys, weakref
import torch

from xfold.nn import primitives as XP, pairformer as XPF
from opt_core.oom import is_oom

LEVERS = ("opm",)
_ON = set()
_ORIG = {}
COUNTS = {k: {} for k in LEVERS}
_DEAD = {}
_SEEN = set()
OPM_ROWS = 256  # Pair-tensor rows computed per outer-product chunk.
OPM_CELLS = {  # Tile sizes and warp count by major compute capability.
    9: dict(BA=64, BD=64, warps=4),
    8: dict(BA=64, BD=64, warps=4),
}
_SERVED = dict(c_msa=64, c_outer=32, c_z=128)  # Channel sizes the kernels support.

try:
    import af3_kernels as _K

    for _k in LEVERS:
        _K.COUNTS.setdefault(_k, COUNTS[_k])
        COUNTS[_k] = _K.COUNTS[_k]
except Exception:  # pragma: no cover
    _K = None


def _log(msg):
    print("[af3t_msa] " + msg, file=sys.stderr, flush=True)


def _count(lever, key):
    d = COUNTS[lever]
    d[key] = d.get(key, 0) + 1


def _fallback(lever, reason):
    _count(lever, "fallback:" + reason)
    if (lever, reason) not in _SEEN:
        _SEEN.add((lever, reason))
        _log("%s: falling back to the original code (%s)" % (lever, reason))


def _kernel_error(lever, e):
    _count(lever, "kernel_error")
    _DEAD[lever] = repr(e)[:300]
    if _K is not None:
        _K._DEAD[lever] = _DEAD[lever]
    _log("%s: KERNEL ERROR: %r. Using the original code for the rest of this run." % (lever, e))


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _autocast_bf16():
    return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16


def census():
    out = {k: dict(v) for k, v in COUNTS.items()}
    out["on"] = sorted(_ON)
    out["dead"] = dict(_DEAD)
    return out


def clear_caches():
    _NORM.clear()


_NORM = {}


def _opm_weights(self):
    ck = getattr(self, "_af3m", None)
    if ck is None:
        with torch.no_grad():
            WT = (
                torch.cat([self.left_projection.weight, self.right_projection.weight], 0)
                .detach()
                .to(torch.bfloat16)
                .t()
                .contiguous()
            )
            ck = dict(
                WT=WT,
                W16=self.output_w.detach().to(torch.bfloat16).reshape(-1, self.output_w.shape[-1]).contiguous(),
                bias=self.output_b.detach().float().contiguous(),
                lnw=self.layer_norm_input.weight.detach().float().contiguous(),
                lnb=self.layer_norm_input.bias.detach().float().contiguous(),
                eps=float(self.layer_norm_input.eps),
            )
        self._af3m = ck
    return ck


def _mask_norm(mask):
    """Return mask^T mask in bf16, memoized per mask tensor."""
    ent = _NORM.get(id(mask))
    if ent is not None and ent[0]() is mask:
        _count("opm", "norm_memo_hit")
        return ent[1]
    m16 = mask.to(torch.bfloat16)
    norm16 = torch.mm(m16.t(), m16)
    if len(_NORM) > 8:
        _NORM.clear()
    try:
        _NORM[id(mask)] = (weakref.ref(mask), norm16)
    except TypeError:
        pass
    return norm16


def _opm_cell_reason(self, msa, mask, residual):
    if "opm" not in _ON:
        return "off"
    if not msa.is_cuda:
        return "cpu"
    if not _autocast_bf16():
        return "no-bf16-autocast"
    if torch.is_grad_enabled() and (msa.requires_grad or self.output_w.requires_grad):
        return "autograd"
    if msa.dim() != 3 or mask.dim() != 2 or tuple(mask.shape) != tuple(msa.shape[:2]):
        return "shape"
    if self.c_msa != _SERVED["c_msa"] or msa.shape[-1] != self.c_msa:
        return "c_msa=%d" % msa.shape[-1]
    if self.num_outer_channel != _SERVED["c_outer"] or self.num_output_channel != _SERVED["c_z"]:
        return "c=%d,c_z=%d" % (self.num_outer_channel, self.num_output_channel)
    if msa.dtype not in (torch.bfloat16, torch.float32):
        return "dtype=%s" % msa.dtype
    if residual is not None and (
        residual.dtype != torch.bfloat16
        or tuple(residual.shape) != (msa.shape[1], msa.shape[1], self.num_output_channel)
        or not residual.is_contiguous()
    ):
        return "residual=%s" % (residual.dtype if residual.dtype != torch.bfloat16 else "layout")
    cc = torch.cuda.get_device_capability(msa.device)[0]
    if cc not in OPM_CELLS: return "arch=sm_%d%d" % torch.cuda.get_device_capability(msa.device)
    return None


def opm_kernels(self, msa, mask, residual=None, rows=None, done=None):
    """Return the fp32 OPM update [N, N, c_z], or add it to `residual` in place."""
    import af3t_opm as KO

    cell = OPM_CELLS[torch.cuda.get_device_capability(msa.device)[0]]
    W = _opm_weights(self)
    S, N, C = msa.shape
    CO = self.num_outer_channel
    F = self.num_output_channel
    msa = msa.contiguous()
    mask_c = mask.contiguous()
    with torch.autocast("cuda", enabled=False):
        LT, R = KO.ln_proj2(msa, W["lnw"], W["lnb"], W["WT"], mask_c, W["eps"], BA=cell["BA"], num_warps=cell["warps"])
        norm16 = _mask_norm(mask_c)
        rows = int(rows or OPM_ROWS)
        rows = N if rows >= N else rows
        A = LT.view(N * CO, S)
        B = R.view(S, N * CO)
        T = torch.empty((rows * CO, N * CO), device=msa.device, dtype=torch.bfloat16)
        dst = residual if residual is not None else torch.empty((N, N, F), device=msa.device, dtype=torch.float32)
        for b0 in range(0, N, rows):
            nb = min(rows, N - b0)
            Tn = T[: nb * CO]
            # Outer product of the left and right projections, summed over sequences.
            torch.mm(A[b0 * CO : (b0 + nb) * CO], B, out=Tn)
            KO.opm_out(
                Tn, W["W16"], W["bias"], norm16, float(self.epsilon), b0, nb, N, dst, residual is not None,
                BD=cell["BD"],
                num_warps=cell["warps"],
            )
            if done is not None:
                done[0] = b0 + nb
    return dst


def _opm_forward(self, msa, mask, residual=None):
    """Replacement for OuterProductMean.forward that can also add the result to `residual`."""
    lever = "opm"
    why = _opm_cell_reason(self, msa, mask, residual)
    if why is None and lever not in _DEAD:
        done = [0]
        try:
            out = opm_kernels(self, msa, mask, residual, done=done)
        except Exception as e:
            if is_oom(e) or _capturing(): raise  # Let OOM and errors during graph capture reach the caller.
            _kernel_error(lever, e)
            if residual is not None and done[0]:
                raise RuntimeError(
                    "opm: the kernel failed (%s) after updating %d of %d pair rows in place, so this seed cannot be "
                    "completed. opm is off for the rest of this process. Run the input again, or use --mode exact, "
                    "which does not use this kernel" % (type(e).__name__, done[0], residual.shape[0])
                ) from e
        else:
            _count(lever, "served:%s" % ("block" if residual is not None else "module"))
            return out
    elif why not in ("off",):
        _fallback(lever, why if lever not in _DEAD else "dead")
    upd = _ORIG["opm"](self, msa, mask)
    if residual is None:
        return upd
    residual += upd
    return residual


def _evoformer_forward(self, msa, pair, msa_mask, pair_mask):
    """Run the Evoformer block with the OPM update fused into the pair tensor.

    Follows xfold EvoformerBlock.forward with `pair += self.outer_product_mean(msa, msa_mask)`
    computed by the opm kernels' residual epilogue (in place). The rest is verbatim.
    """
    pair = _opm_forward(self.outer_product_mean, msa, msa_mask, residual=pair)
    msa += self.msa_attention1(msa, msa_mask, pair)
    msa += self.msa_transition(msa)
    pair += self.triangle_multiplication_outgoing(pair, mask=pair_mask)
    pair += self.triangle_multiplication_incoming(pair, mask=pair_mask)
    pair += self.pair_attention1(pair, mask=pair_mask)
    pair += self.pair_attention2(pair, mask=pair_mask)
    pair += self.pair_transition(pair)
    return msa, pair


def _install():
    if not _ORIG:
        _ORIG["opm"] = XP.OuterProductMean.forward
        _ORIG["evoformer"] = XPF.EvoformerBlock.forward
    XP.OuterProductMean.forward = _opm_forward if "opm" in _ON else _ORIG["opm"]
    XPF.EvoformerBlock.forward = _evoformer_forward if "opm" in _ON else _ORIG["evoformer"]


def enable(levers=LEVERS):
    if isinstance(levers, str):
        levers = LEVERS if levers == "all" else [p for p in levers.replace(",", "+").split("+") if p]
    bad = [l for l in levers if l not in LEVERS]
    if bad:
        raise ValueError("unknown optimizations %s; available: %s" % (bad, LEVERS))
    _ON.clear()
    _ON.update(levers)
    _install()
    return sorted(_ON)


def disable():
    _ON.clear()
    if _ORIG:
        _install()
    clear_caches()
    return []


def active():
    return sorted(_ON)
