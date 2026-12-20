"""Fused template embedder for the OF3 model family.

Patches `TemplateEmbedderAllAtom.forward(batch, z, pair_mask, ...)`
(core/model/latent/template_module.py) to run the feature embedding and the mean/relu/linear_t tail
as fused kernels. The template pair stack runs unchanged. Outputs are close to upstream's but not
bit-identical. Unsupported calls fall back to the upstream forward.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
from typing import Any, Dict, Optional

PREFIX = "[opt_core/of3_trunk.templ_embed]"
ENV: Optional[str] = None
VALUES = ("1",)
KERNEL = "templ_embed"
M_TEMPLATE: Optional[str] = None  # Model module that defines TemplateEmbedderAllAtom.
CONFIGURABLE = ("PREFIX", "ENV", "M_TEMPLATE")


def configure(**kw) -> None:
    """Set the log prefix, environment variable and model module before calling `install()`."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "impl": None,
    "served": 0,
    "fallback": {},
    "first": None,
    "patched": [],
}
_K: Dict[str, Any] = {"mod": None}
_LOCK = threading.Lock()
_ONCE = set()
FEATS = (
    "template_distogram",
    "template_unit_vector",
    "template_pseudo_beta_mask",
    "template_backbone_frame_mask",
    "template_restype",
    "asym_id",
)
MIN_CC = (8, 0)  # Needs bf16 tensor-core MMA.


def _log(msg: str, once_key=None) -> None:
    if once_key is not None:
        if once_key in _ONCE:
            return
        _ONCE.add(once_key)
    sys.stderr.write(f"{PREFIX} {msg}\n")


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:  # Not configured by a kit adapter.
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return STATE["state"] == "on"


class _Refuse(Exception):
    pass


def _pack(mod):
    """Build the kernel weights once and cache them on the module."""
    P = getattr(mod, "_of3opt_templ_embed_w", None)
    if P is not None:
        return P
    pe = mod.template_pair_embedder
    for name in (
        "dgram_linear", "pseudo_beta_mask_linear", "aatype_linear_1", "aatype_linear_2", "x_linear", "y_linear",
        "z_linear", "backbone_mask_linear", "linear_z",
    ):
        if getattr(pe, name).bias is not None:
            raise _Refuse("bias:%s" % name)
    if mod.linear_t.bias is not None:
        raise _Refuse("bias:linear_t")
    K = _K["mod"]
    try:
        P = K.pack_weights(
            w_dgram=pe.dgram_linear.weight,
            w_pb=pe.pseudo_beta_mask_linear.weight,
            w_x=pe.x_linear.weight,
            w_y=pe.y_linear.weight,
            w_z=pe.z_linear.weight,
            w_bb=pe.backbone_mask_linear.weight,
            w_t=mod.linear_t.weight,
        )
    except K.Unsupported as e:
        raise _Refuse("kernel:%s" % e.event)
    mod._of3opt_templ_embed_w = P
    return P


def _autocast_dtype(torch):
    """Return the CUDA autocast dtype across torch versions."""
    f = getattr(torch, "get_autocast_dtype", None)
    return f("cuda") if f is not None else torch.get_autocast_gpu_dtype()


def refusal(mod, batch, z) -> Optional[str]:
    """Return None if the fused path supports this call, else the fallback reason."""
    import torch

    K = _K["mod"]
    if not z.is_cuda:
        return "cuda:no"
    cc = tuple(torch.cuda.get_device_capability(z.device))
    if cc < MIN_CC:
        return "cc:%d.%d" % cc
    if mod.training:
        return "training"
    if not (torch.is_autocast_enabled() and _autocast_dtype(torch) == torch.bfloat16):
        return "autocast:%s" % (
            "off" if not torch.is_autocast_enabled() else str(_autocast_dtype(torch)).replace("torch.", "")
        )
    if z.dim() != 4 or int(z.shape[0]) != 1:
        return "batch:%s" % "x".join(map(str, z.shape))
    for k in FEATS:
        if k not in batch:
            return "feat:missing:%s" % k
    pe = mod.template_pair_embedder
    dg = batch["template_distogram"]
    rt = batch["template_restype"]
    uv = batch["template_unit_vector"]
    if (
        tuple(pe.dgram_linear.weight.shape) != (K.C_T, K.C_DG)
        or int(dg.shape[-1]) != K.C_DG
        or int(rt.shape[-1]) != K.C_AA
        or tuple(pe.aatype_linear_1.weight.shape) != (K.C_T, K.C_AA)
        or int(mod.linear_t.weight.shape[1]) != K.C_T
        or int(mod.linear_t.weight.shape[0]) not in K.SERVED_CZ
        or int(pe.linear_z.weight.shape[0]) != K.C_T
    ):
        return "dims:ct%d_dg%d_aa%d_cz%d" % (
            pe.dgram_linear.weight.shape[0],
            dg.shape[-1],
            rt.shape[-1],
            mod.linear_t.weight.shape[0],
        )
    N = int(z.shape[-2])
    if (
        dg.dim() != 5
        or int(dg.shape[0]) != 1
        or int(dg.shape[-2]) != N
        or int(dg.shape[-3]) != N
        or uv.dim() != 5
        or int(uv.shape[-1]) != 3
        or rt.dim() != 4
        or int(rt.shape[-2]) != N
        or int(dg.shape[1]) < 1
    ):
        return "feat:%s" % "x".join(map(str, dg.shape))
    if not (dg.dtype.is_floating_point and uv.dtype.is_floating_point):
        return "feat:dtype:%s" % str(dg.dtype).replace("torch.", "")
    return None


def embed(mod, batch, z):
    """Compute template_embeds [1, T, N, N, 64] bf16 with the fused kernel."""
    K = _K["mod"]
    P = _pack(mod)
    pe = mod.template_pair_embedder
    dg = batch["template_distogram"][0]  # [T, N, N, 39]
    uv = batch["template_unit_vector"][0]
    if dg.stride(-1) != 1:
        dg = dg.contiguous()
    if uv.stride(-1) != 1:
        uv = uv.contiguous()
    pbm = batch["template_pseudo_beta_mask"][0].to(dtype=uv.dtype).contiguous()
    bbm = batch["template_backbone_frame_mask"][0].to(dtype=uv.dtype).contiguous()
    asym = batch["asym_id"][0].contiguous()
    # [T, N, 32], cast to the unit vector's dtype as upstream does.
    rt = batch["template_restype"][0].to(dtype=uv.dtype)
    ri = pe.aatype_linear_1(rt).contiguous()
    rj = pe.aatype_linear_2(rt).contiguous()
    zp = pe.linear_z(pe.layer_norm_z(z))[0]
    if zp.stride(-1) != 1:
        zp = zp.contiguous()
    return K.embed(dg, uv, pbm, bbm, asym, ri, rj, zp, P)[None]


def tail(mod, t):
    """Compute linear_t(relu(mean over T)) as [1, N, N, c_z] bf16.

    Accepts any stride along the template dimension, including 0.
    """
    K = _K["mod"]
    ts = t[0]
    if ts.stride(-1) != 1:
        ts = ts.contiguous()
    return K.tail(ts, _pack(mod)["wt"])[None]


def _count_fallback(reason: str) -> None:
    with _LOCK:
        STATE["fallback"][reason] = STATE["fallback"].get(reason, 0) + 1
    _log("falling back to the original code for this pass (fallback:%s)" % reason, once_key=("fb", reason))


def _make_forward(orig):
    """Wrap TemplateEmbedderAllAtom.forward with the fused embedding and tail."""

    def forward(
        self,
        batch,
        z,
        pair_mask,
        chunk_size=None,
        _mask_trans=True,
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
        inplace_safe=False,
    ):
        stock = lambda: orig(
            self,
            batch,
            z,
            pair_mask,
            chunk_size=chunk_size,
            _mask_trans=_mask_trans,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,  # noqa: E731
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
        )
        if not serving():
            return stock()
        try:
            why = refusal(self, batch, z)
            if why is None:
                _pack(self)
        except _Refuse as e:
            why = str(e)
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            why = "check:%s" % type(e).__name__
        if why is not None:
            _count_fallback(why)
            return stock()
        K = _K["mod"]
        try:
            template_embeds = embed(self, batch, z)
        except K.Unsupported as e:
            _count_fallback("kernel:%s" % e.event)
            return stock()
        n_templ = template_embeds.shape[-4]
        pm = pair_mask[..., None, :, :].to(dtype=z.dtype)
        t = self.template_pair_stack(
            template_embeds,
            pm,
            chunk_size=chunk_size,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
            _mask_trans=_mask_trans,
        )
        why_tail = None if t.shape[-4] == n_templ else "tail:templ_dim:%dvs%d" % (t.shape[-4], n_templ)
        if why_tail is None:
            try:
                out = tail(self, t)
            except K.Unsupported as e:
                why_tail = "tail:%s" % e.event
        if why_tail is not None:  # Repeats upstream's code for the tail.
            _count_fallback(why_tail)
            F = _K["F"]
            out = self.linear_t(F.relu(t.sum(dim=-4) / n_templ))
        with _LOCK:
            STATE["served"] += 1
            if STATE["first"] is None:
                STATE["first"] = "%dx%d" % (int(n_templ), int(z.shape[-2]))
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log(
                        "first optimized template embedder pass: T=%d N=%d c_z=%d"
                        % (n_templ, z.shape[-2], out.shape[-1])
                    )
        return out

    forward._of3opt_templ_embed = True
    forward.__wrapped__ = orig
    return forward


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=templ_embed state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" impl={STATE['impl']} served={STATE['served']} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'}"
        + (f" first={STATE['first']}" if STATE["first"] else "")
    )


def install(environ=None) -> dict:
    """Patch TemplateEmbedderAllAtom.forward if requested. Idempotent."""
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not M_TEMPLATE:
        raise RuntimeError(
            f"{PREFIX} no model module configured: the kit adapter must call configure(M_TEMPLATE=) before install"
        )
    from opt_core.kernels import route

    route(KERNEL)
    import importlib

    K = importlib.import_module(KERNEL)
    if not (hasattr(K, "embed") and hasattr(K, "tail") and hasattr(K, "pack_weights")):
        raise RuntimeError(
            f"{PREFIX} {KERNEL} at {getattr(K, '__file__', None)} is missing embed, tail or pack_weights "
            "(requires opt_core >= 0.5.21.0)"
        )
    _K["mod"] = K
    import torch.nn.functional as F

    _K["F"] = F
    tm = importlib.import_module(M_TEMPLATE)
    cls = tm.TemplateEmbedderAllAtom
    if getattr(cls.forward, "_of3opt_templ_embed", False):  # Another copy of this module already patched the class.
        STATE["installed"] = True
        STATE["state"] = "off"
        STATE["reason"] = "patched_elsewhere"
        _log(
            f"{M_TEMPLATE}.TemplateEmbedderAllAtom.forward is already patched by another copy of templ_embed, skipping"
        )
        return STATE
    cls.forward = _make_forward(cls.forward)
    STATE["patched"].append(f"{M_TEMPLATE}.TemplateEmbedderAllAtom.forward")
    STATE["state"] = "on"
    STATE["impl"] = getattr(K, "__file__", None)
    STATE["installed"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: {STATE['patched'][0]} uses {KERNEL} from {STATE['impl']} (requires bf16 autocast and batch "
            "1, other calls run the original forward)"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
