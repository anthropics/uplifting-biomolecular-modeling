"""Thin launchers for the ESM C eager path.

Written for TE 2.15, flash-attn 2.7.4.post1 and Triton 3.6. These launchers run the SAME kernels
with the SAME arguments, launched through the C++ bindings (transformer_engine_torch.layernorm_fwd /
generic_gemm / swiglu, flash_attn_2_cuda.varlen_fwd) and the cached Triton CudaLauncher directly,
with the stock Python wrappers skipped.

esmc_opt.kits.fused.apply(model) installs them into esmc_opt.kits.fused._patch._OPS.
"""

from . import thin_launch
from .thin_launch import TESTED_ITEMS, THIN_LAUNCH_VERSION, counters, disengage, engage, ops

KIT = "thin"


def apply(model):
    rec = engage(model)
    print(
        f"[{KIT}] fast kernel launches: "
        + ", ".join(f"{k}={'ERROR ' + v['error'] if 'error' in v else 'ok'}" for k, v in rec["items"].items())
    )
    return rec


def remove(model):
    return disengage(model)
