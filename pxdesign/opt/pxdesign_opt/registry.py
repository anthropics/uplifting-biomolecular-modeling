"""Registry of this kit's optimizations.

Those in hoist.py cache step-invariant tensors and reuse them at every denoiser step.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

KIT_RELPATH = "opt/forward/hoist"  # Directory containing the `pxd_hoisting` package.
CARRIED_KITS = (KIT_RELPATH,)
LEVER_MODULE = "pxd_hoisting.hoist"
LEVER_FILE = "pxd_hoisting/hoist.py"
KIT_VERSION_LINE = "[pxd_hoist v1.2.2]"  # Version string that hoist.py prints.
KIT_MODULE_PREFIXES = ("pxd_hoisting",)  # Kit package prefixes, never imported in `off` mode.


def list_kit_files(root: str) -> List[str]:
    """Return paths of all files under `root`, relative to it, except bytecode and `.pyd` files."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for f in filenames:
            if not f.endswith((".pyc", ".pyo", ".pyd")):
                out.append(os.path.relpath(os.path.join(dirpath, f), root))
    return out


# Kit environment variables: name -> (default, where read, effect).
KIT_SWITCHES: Dict[str, Tuple[str, str, str]] = {
    "PXD_HOIST": ("1", "hoist.py:586", "install() returns without patching when 0|false|off"),
    "PXD_HOIST_MODE": ("shape", "hoist.py:551", "shape computes cached tensors per sample like the original code (aims for identical output), while rows computes them once (output may differ)"),
    "PXD_HOIST_MASK": ("1", "hoist.py:605", "0|off leaves the padding-mask bias (H5) uncached"),
}


@dataclass(frozen=True)
class Lever:
    name: str
    what: str
    cls: str
    tier: str  # "1" is bit-identical to upstream under deterministic settings, "2" is within tolerance.
    switch: str  # Environment variable or ModeSpec field that enables the optimization.
    code: str  # Where the optimization is implemented.
    prepare: str = "hoist.py:47-227 prepare_cache"  # Where the cached tensors are computed.
    hit: Optional[str] = None  # Counter name in `hoist.stats()["hits"]`.


LEVERS: Dict[str, Lever] = {
    "h1": Lever(
        "h1",
        "Computes the diffusion conditioning's pair representation and single base once per sampling call "
        "instead of at every step.",
        "forward",
        "1",
        "PXD_HOIST",
        "hoist.py:230-324 _f_forward_hoisted (DiffusionModule.f_forward)",
        hit="f_forward",
    ),
    "h2": Lever(
        "h2",
        "Computes the token pair bias of each DiffusionTransformer block once per sampling call "
        "instead of at every step.",
        "forward",
        "1",
        "PXD_HOIST",
        "hoist.py _apb_forward_hoisted (AttentionPairBias.forward, token blocks)",
        hit="apb_tok",
    ),
    "h3": Lever(
        "h3",
        "Computes the step-invariant inputs of the AtomAttentionEncoder once per sampling call "
        "instead of at every step.",
        "forward",
        "1",
        "PXD_HOIST",
        "hoist.py _f_forward_hoisted (AtomAttentionEncoder inputs read from the cache)",
    ),
    "h4": Lever(
        "h4",
        "Computes the local pair bias and AdaLN terms of each AtomTransformer block once per sampling call "
        "instead of at every step.",
        "forward",
        "1",
        "PXD_HOIST",
        "hoist.py _apb_forward_hoisted (atom blocks), hoist.py _ctb_forward_hoisted",
        hit="apb_atom",
    ),
    "h5": Lever(
        "h5",
        "Computes the padding-mask bias of local atom attention once per shape and reuses it.",
        "forward",
        "1",
        "PXD_HOIST_MASK",
        "hoist.py:328-411 _local_attention_hoisted (protenix.model.modules.primitives._local_attention)",
        prepare="hoist.py _MASK_CACHE (per shape, per process)",
        hit="local_attn_mask",
    ),
}

# Optimizations implemented in this package, enabled through `ModeSpec.package_levers`.
PACKAGE_LEVERS: Dict[str, Lever] = {
    "featdiet": Lever(
        "featdiet",
        "Drops the bond_mask feature, which only training uses, before the inputs are copied to the GPU.",
        "host",
        "1",
        "package_levers",
        "sizeceil.py apply_featdiet (pxdesign.runner.inference.InferenceRunner.predict)",
        prepare="none (one dictionary removal per input)",
    ),
    "padmask": Lever(
        "padmask",
        "Builds the atom attention's padding mask and bias from indices instead of a dense "
        "tensor, with identical values.",
        "forward",
        "1",
        "package_levers",
        "sizeceil.py apply_padmask (protenix.model.modules.primitives; pxd_hoisting.hoist._MASK_CACHE)",
        prepare="none (index arithmetic per distinct N_atom)",
    ),
    "rowpipe": Lever(
        "rowpipe",
        "Computes the pair conditioning and pair biases in row chunks to reduce memory use, which may change "
        "results within tolerance.",
        "forward",
        "2",
        "package_levers",
        "rowpipe.py apply_rowpipe (pxd_hoisting.hoist.prepare_cache)",
        prepare="rowpipe.py prepare_cache (once per sample_diffusion call, in row chunks)",
    ),
    "tf32": Lever(
        "tf32",
        "Runs every float32 matrix product in the process in TF32 with float32 accumulation, which changes "
        "results within tolerance.",
        "precision",
        "2",
        "package_levers",
        "precision.py apply_tf32 (opt_core.precision.policy.apply; torch.backends.cuda.matmul.allow_tf32, "
        "torch.backends.cudnn.allow_tf32)",
        prepare="none (two process switches)",
    ),
    "sdedup": Lever(
        "sdedup",
        "Computes the single conditioning and derived values once per step instead of per sample, which changes "
        "results within tolerance.",
        "dedup",
        "2",
        "package_levers",
        "sdedup.py apply (opt_core.capture.hoist.RowDedup through the pxd_hoisting.fuse hook)",
        prepare="none (one uniformity read of t_hat [N_sample] per denoiser call)",
        hit="sdedup",
    ),
}
ALL_LEVERS: Dict[str, Lever] = {**LEVERS, **PACKAGE_LEVERS}
