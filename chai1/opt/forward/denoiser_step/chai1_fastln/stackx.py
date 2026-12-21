"""Build Chai-1 denoiser variants with optimizations applied to a private copy of the diffusion module."""

import torch.nn.functional as F

SURFACE = (
    "ALL_LEVERS",
    "HOIST_LEVERS",
    "COMPILE_LEVERS",
    "ATTN_LEVERS",
    "build_lever_parts",
    "apply_levers",
    "new_flat",
)

HOIST_LEVERS = {"hoist2": "hoist2"}
COMPILE_LEVERS = {"compiled": "default"}  # The compiled per-step function is not bit-identical to upstream.
ATTN_LEVERS = {"dit_attn": "tier"}
ALL_LEVERS = tuple(HOIST_LEVERS) + tuple(COMPILE_LEVERS) + tuple(ATTN_LEVERS)
TIER_WORD = {"fast": "fast", "big": "big", "exact": "exact"}


def new_flat(comps, tag):
    from chai1_eager import ts2eager as T

    sdk = {k: v.detach() for k, v in comps.stock("diffusion_module.pt").jit_module.state_dict().items()}
    return T.load_eager_component(f"{comps.downloads}/models_v2/diffusion_module.pt", device=None,
                                  code_dir=f"{comps.code_root}/diffusion_module.pt.{tag}.code", state_dict=sdk)


def _linear(x, w, b=None):
    """Apply F.linear, but project 3D atom coordinates elementwise to avoid TF32 rounding."""
    return (x[..., None] * w.T).sum(-2) if w.shape[1] == 3 and b is None else F.linear(x, w, b)


def apply_levers(flat, levers, mode="fast"):
    if mode != "exact":
        flat._rt.globals["torch"].linear = _linear
    pols = {}
    for lv in levers:
        if lv in HOIST_LEVERS:
            pols["hoister"] = HOIST_LEVERS[lv]
        elif lv in COMPILE_LEVERS:
            pols["compile"] = COMPILE_LEVERS[lv]
        elif lv in ATTN_LEVERS:
            from . import dit_attn as DA

            pols["dit_attn"] = DA.patch_flat(flat, word=TIER_WORD.get(mode, "fast"))
        else:
            raise ValueError(lv)
    return pols


def build_lever_parts(comps, base_parts, line, levers, *, sink=None, graphed=True, mode="fast"):
    """Return model parts that reuse the base trunk with an optimized copy of the denoiser."""
    import chai1_eager.stack as S

    flat = new_flat(comps, f"{line}_{'_'.join(levers)}")
    pols = apply_levers(flat, levers, mode=mode)
    dw = S.HoistedDiffusionWrapper(flat, graphed=graphed, sink=sink, hoister=pols.get("hoister", "base"))
    dw.compile = pols.get("compile")
    if dw.compile:
        from . import aoti

        dw.aoti = aoti
    dw.dit_attn = pols.get("dit_attn")
    return dict(trunk=base_parts[line]["trunk"], diffusion=dw, flat_rest=True)
