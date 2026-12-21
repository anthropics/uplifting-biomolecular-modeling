"""Keep the pair representation `z` in bf16 for the confidence head to save GPU memory.

Mode `conf` replaces the cast at the confidence call. Mode `full` also removes the earlier cast in
`_forward_rows` (`esmfold2_opt/rowpair.py`), but can fail on long inputs. Both modes change
numerics. Requires `confrows`, since otherwise the confidence head normalizes all of `z` in fp32.
The bf16 `z` never reaches `FoldingTrunk.forward` (modeling_esmfold2_common.py:2709), which would
skip its casts.
"""

import inspect

STATS = {
    "calls": 0, "bf16": 0, "stock": 0, "N": None, "R": None, "C": None,
    "coda_dtype_in": None, "z_dtype_out": None, "plane_gib_fp32": None, "gib_avoided": None, "mode": None,
    "conf_calls": 0, "conf_blocks": 0, "conf_dtype": None,
    "floor_skips": 0,
}
_CFG = {"min_N": 1024, "mode": "conf", "mb": 1024.0}  # MiB per chunk when copying `z` to bf16.
_ORIG = {}

ANCHOR_FLOAT = "            z = z.float()\n"
REPL_FLOAT = "            z = _RC_Z_KEEP(z)\n"
ANCHOR_CONF = "s_inputs=x_inputs.detach(), z=z.detach().float(), x_pred=sample_coords.detach(),"
REPL_CONF = "s_inputs=x_inputs.detach(), z=_RC_Z_CONF(z), x_pred=sample_coords.detach(),"

# Rebind `z` before the confidence call so the fp32 tensor can be freed. Nothing later reads `z`.
ANCHOR_CONFCALL = "        confidence_output = self.confidence_head(" + ANCHOR_CONF
REPL_CONFCALL = """        z = _RC_Z_CONF(z)
        confidence_output = self.confidence_head(
            s_inputs=x_inputs.detach(), z=z, x_pred=sample_coords.detach(),"""


class ZBf16Refused(RuntimeError):
    pass


def _on_device(t) -> bool:
    return bool(getattr(t, "is_cuda", False))


def z_keep(z):
    """Cast `z` to fp32, unless it is a bf16 CUDA tensor for a long input."""
    STATS["calls"] += 1
    R, N, C = int(z.shape[-3]), int(z.shape[-2]), int(z.shape[-1])
    STATS.update(R=R, N=N, C=C, coda_dtype_in=str(z.dtype).replace("torch.", ""))
    STATS["plane_gib_fp32"] = round(R * N * C * 4 / 2**30, 3)
    if N < _CFG["min_N"] or not z.is_cuda or z.dtype not in (__import__("torch").bfloat16,):
        STATS["stock"] += 1
        STATS["gib_avoided"] = 0.0
        out = z.float()
    else:
        STATS["bf16"] += 1
        STATS["gib_avoided"] = round(R * N * C * 2 / 2**30, 3)
        out = z
    STATS["z_dtype_out"] = str(out.dtype).replace("torch.", "")
    return out


def z_conf(z):
    """Return `z` for the confidence head, in bf16 for long inputs on the GPU."""
    import torch

    if _CFG["mode"] != "full" and (int(z.shape[-2]) < int(_CFG["min_N"]) or not _on_device(z)):
        STATS["floor_skips"] += 1
        return z.detach().float()
    STATS["conf_calls"] += 1
    if _CFG["mode"] == "full" or z.dtype == torch.bfloat16:
        STATS["conf_dtype"] = str(z.dtype).replace("torch.", "")
        return z.detach()
    R, N, C = int(z.shape[-3]), int(z.shape[-2]), int(z.shape[-1])
    rows = max(1, min(R, int(_CFG["mb"] * (1 << 20)) // max(1, N * C * 4)))
    out = torch.empty(z.shape, dtype=torch.bfloat16, device=z.device)
    for s0 in range(0, R, rows):
        e = min(s0 + rows, R)
        out[..., s0:e, :, :].copy_(z[..., s0:e, :, :])
        STATS["conf_blocks"] += 1
    STATS["conf_dtype"] = "bfloat16"
    STATS["gib_avoided"] = round(R * N * C * 2 / 2**30, 3)
    return out.detach()


def apply(model=None, min_N=None, mode=None, mb=None):
    import sys
    import esmfold2_opt.rowpair as RP

    for k, v in (("min_N", min_N), ("mode", mode), ("mb", mb)):
        if v is not None:
            _CFG[k] = v
    if "fn" in _ORIG:
        return {"already": True}
    from . import confrows as cr

    if not getattr(cr, "_ORIG", None):
        raise ZBf16Refused("zbf16rows: zbf16 requires confrows, which is not enabled")
    fn = RP._forward_rows
    src = cr.plain(inspect.getsource(fn))
    for name, anc in (
        (("z.float()", ANCHOR_FLOAT), ("confidence_head(z=...)", ANCHOR_CONF)) if _CFG["mode"] == "full" else ()
    ):
        if src.count(anc) != 1:
            raise ZBf16Refused(
                "zbf16rows: expected exactly one %s anchor in _forward_rows, found %d" % (name, src.count(anc))
            )
    if _CFG["mode"] not in ("full", "conf"):
        raise ZBf16Refused("zbf16rows: mode=%r; expected 'full' or 'conf'" % _CFG["mode"])
    if _CFG["mode"] == "full":
        new_src = src.replace(ANCHOR_FLOAT, REPL_FLOAT).replace(ANCHOR_CONF, REPL_CONF)
    else:
        if src.count(ANCHOR_CONFCALL) != 1:
            raise ZBf16Refused(
                "zbf16rows: expected 1 matching confidence_head call in _forward_rows, found %d"
                % src.count(ANCHOR_CONFCALL)
            )
        new_src = src.replace(ANCHOR_CONFCALL, REPL_CONFCALL)
    STATS["mode"] = _CFG["mode"]
    g = RP.__dict__
    g["_RC_Z_KEEP"] = z_keep
    g["_RC_Z_CONF"] = z_conf
    ns = {}
    exec(compile(new_src, "<zbf16rows:%s>" % RP.__file__, "exec"), g, ns)
    new_fn = ns["_forward_rows"]
    new_fn.__zbf16rows__ = True
    _ORIG["fn"] = fn
    RP._forward_rows = new_fn
    inst = bind_instance(model) if model is not None else "not_requested"
    return {
        "version": "1.0",
        "rebound": "esmfold2_opt.rowpair._forward_rows",
        "instance": inst,
        "src_lines": src.count("\n"),
        "min_N": _CFG["min_N"],
        "mode": _CFG["mode"],
    }


def bind_instance(model):
    """Rebind the model's instance-level `forward` to the patched function.

    Patching the module attribute does not affect a `forward` already stored on the instance.
    """
    import types
    import esmfold2_opt.rowpair as RP

    cur = vars(model).get("forward")
    if cur is None:
        return "not_installed_yet:module_attr_only"
    if getattr(getattr(cur, "__func__", None), "__zbf16rows__", False):
        return "already"
    if getattr(cur, "__func__", None) is not _ORIG.get("fn"):
        raise ZBf16Refused(
            "zbf16rows: expected model.forward to be rowpair._forward_rows, got %r" % (getattr(cur, "__func__", cur),)
        )
    model.__dict__["forward"] = types.MethodType(RP._forward_rows, model)
    _ORIG["model"] = model
    return "rebound:model.forward"


def unapply():
    import types
    import esmfold2_opt.rowpair as RP

    m = _ORIG.pop("model", None)
    if "fn" in _ORIG:
        fn = _ORIG.pop("fn")
        RP._forward_rows = fn
        if m is not None:
            m.__dict__["forward"] = types.MethodType(fn, m)


def stats():
    return dict(STATS)
