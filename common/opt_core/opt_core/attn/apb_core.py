"""Batched attention with pair bias and a fused sigmoid gate.

Follows AlphaFold3 Algorithm 24, running S samples in one kernel launch. The `rows` layout takes q,
k and v as [S*N, H*D], and `shnd` takes them as [S, H, N, D]. The default scale is D ** -0.5.
Results match upstream within a tolerance, not bit for bit.
"""

import importlib
import math
import threading
from typing import Any, Dict, Optional

KERNEL = "apb_attn"
LAYOUTS = ("rows", "shnd")
CENSUS: Dict[str, Any] = {"served": 0, "refused": {}, "events": {}, "by_shape": {}}
_LOCK = threading.Lock()
_MOD: Dict[str, Any] = {"kernel": None, "error": None}


class Unsupported(Exception):
    """Raised before any work when a call can't use the kernel. `.event` names the reason."""

    def __init__(self, event: str, detail: str = ""):
        super().__init__(f"{event}: {detail}" if detail else event)
        self.event, self.detail = event, detail


def _book(event: Optional[str], key: Optional[str] = None, counter: str = "refused") -> None:
    with _LOCK:
        if event is None:
            CENSUS["served"] += 1
            if key is not None and (key in CENSUS["by_shape"] or len(CENSUS["by_shape"]) < 32):
                CENSUS["by_shape"][key] = CENSUS["by_shape"].get(key, 0) + 1
        else:
            CENSUS[counter][event] = CENSUS[counter].get(event, 0) + 1


def census() -> Dict[str, Any]:
    with _LOCK:
        out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in CENSUS.items()}
    k = _MOD["kernel"]
    out["kernel"] = getattr(k, "__version__", None) if k is not None else None
    if k is not None and hasattr(k, "launch_census"):
        out["launch"] = k.launch_census()
    return out


def kernel():
    """Return the bundled kernel module, importing it once per process."""
    if _MOD["kernel"] is not None:
        return _MOD["kernel"]
    if _MOD["error"] is not None:
        raise Unsupported("import:" + KERNEL, _MOD["error"])
    try:
        from opt_core.kernels import route

        route(KERNEL)
        _MOD["kernel"] = importlib.import_module(KERNEL)
    except Exception as e:  # noqa: BLE001
        _MOD["error"] = "%s: %s" % (type(e).__name__, str(e)[:160])
        raise Unsupported("import:" + KERNEL, _MOD["error"])
    return _MOD["kernel"]


def pair_bias_attention(
    q,
    k,
    v,
    pair_bias,
    key_mask=None,
    *,
    gate=None,
    num_samples: Optional[int] = None,
    num_heads: Optional[int] = None,
    layout: str = "rows",
    out=None,
    scale: Optional[float] = None,
    inf: float = 1e9,
    config: Optional[dict] = None,
):
    import torch

    try:
        K = kernel()
        if not math.isfinite(float(inf)) or (scale is not None and not math.isfinite(float(scale))):
            raise Unsupported("nonfinite:inf_or_scale", f"inf and scale must be finite, got inf={inf} scale={scale}")
        if layout == "shnd":
            if q.dim() != 4:
                raise Unsupported("rank", f"layout shnd expects q/k/v of shape [S,H,N,D], got {tuple(q.shape)}")
            S, H, N, D = (int(x) for x in q.shape)
            if num_samples is not None and int(num_samples) != S:
                raise Unsupported("shape:num_samples", f"num_samples={num_samples} but q has S={S}")
            q4, k4, v4 = q, k, v
            g3 = gate
            if g3 is not None and g3.dim() == 4:
                if g3.stride(-1) != 1 or g3.stride(-2) != g3.shape[-1]:
                    raise Unsupported("stride:gate", "gate [S,N,H,D] must merge to [S,N,H*D] without a copy")
                g3 = g3.reshape(g3.shape[0], g3.shape[1], -1)
            out3 = out
        elif layout == "rows":
            if num_samples is None or num_heads is None:
                raise Unsupported("layout:rows_needs_S_H", "layout rows needs num_samples and num_heads")
            S, H = int(num_samples), int(num_heads)
            for name, t in (("q", q), ("k", k), ("v", v)) + ((("gate", gate),) if gate is not None else ()):
                if t.dim() != 2 or t.shape[0] % S or t.shape[1] % H or t.stride(1) != 1:
                    raise Unsupported(
                        f"shape:{name}",
                        f"layout rows expects {name} to be 2-D [S*N, H*D] with unit column stride, got shape "
                        f"{tuple(t.shape)} strides {tuple(t.stride())}",
                    )
            N, D = int(q.shape[0]) // S, int(q.shape[1]) // H
            NK = int(k.shape[0]) // S
            if gate is not None and tuple(gate.shape) != (S * N, H * D):
                raise Unsupported(
                    "shape:gate",
                    f"layout rows expects gate of shape [S*N, H*D] = {(S * N, H * D)}, got {tuple(gate.shape)}",
                )

            def as4(t, n):  # View [S*n, H*D] rows as [S, H, n, D] without a copy.
                rs = t.stride(0)
                return t.as_strided((S, H, n, D), (n * rs, D, rs, 1), t.storage_offset())

            q4, k4, v4 = as4(q, N), as4(k, NK), as4(v, NK)
            g3 = (
                None
                if gate is None
                else gate.as_strided((S, N, H * D), (N * gate.stride(0), gate.stride(0), 1), gate.storage_offset())
            )
            out3 = None
            if out is not None:
                if out.dim() != 2 or tuple(out.shape) != (S * N, H * D) or out.stride(1) != 1:
                    raise Unsupported(
                        "shape:out",
                        f"layout rows expects out of shape [S*N, H*D] with unit column stride, got {tuple(out.shape)}",
                    )
                out3 = out.as_strided((S, N, H * D), (N * out.stride(0), out.stride(0), 1), out.storage_offset())
        else:
            raise Unsupported(f"layout:{layout}", "known layouts: " + ", ".join(LAYOUTS))
        pb = pair_bias
        while pb.dim() > 4 and int(pb.shape[0]) == 1:
            pb = pb[0]
        if pb.dim() == 4 and int(pb.shape[0]) == 1:
            pb = pb[0]
        if pb.dim() not in (3, 4):
            raise Unsupported(
                "shape:pair_bias",
                f"pair_bias must be [H,N,N] or [S,H,N,N] after leading singleton dims, got {tuple(pair_bias.shape)}",
            )
        km = None
        if key_mask is not None:
            km = key_mask
            while km.dim() > 2 and int(km.shape[0]) == 1:
                km = km[0]
            if km.dim() == 1:
                km = km[None, :]
            if km.dim() != 2 or int(km.shape[0]) not in (1, S):
                raise Unsupported(
                    "shape:mask",
                    "key_mask must be [N], [1,N] or [S,N] (leading singleton dims allowed), "
                    f"got {tuple(key_mask.shape)}",
                )
        try:
            pb, km = K.check(q4, k4, v4, pb, km, g3, out3)  # Reject unsupported inputs before the relayout copy below.
        except K.Unsupported as e:
            raise Unsupported(e.event, e.detail)
        if int(pb.stride(-1)) != 1 and int(pb.shape[-1]) > 1:
            pb = pb.contiguous()  # Copy a bias permuted from [N, N, H] to head-major layout.
            _book("relayout_copy", counter="events")
        info: Dict[str, Any] = {}
        res = K.apb_attention(
            q4,
            k4,
            v4,
            pb,
            mask=km,
            gate=g3,
            out=out3,
            scale=scale,
            mask_neg=-float(inf),
            config=config,
            info=info,
            checked=True,
        )
        if not info.get("bias_rows_aligned", True):
            _book("rows_unaligned", counter="events")
    except Unsupported as e:
        _book(e.event)
        raise
    _book(None, f"S{S}H{H}N{N}D{D}")
    if layout == "rows":
        return out if out is not None else res.view(S * N, H * D)
    return out if out is not None else res
