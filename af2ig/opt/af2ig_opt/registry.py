"""Registry of AF2 initial guess optimizations, keyed by id."""

from dataclasses import dataclass
from typing import Dict

L1, L6, L7, L8, L9, L10, L11, L12, L15, L16, L18, L19, U1 = (
    "L1", "L6", "L7", "L8", "L9", "L10", "L11", "L12", "L15", "L16", "L18", "L19", "U1",
)
L19_ENV, L19_WORD = "AF2IG_OPT_TRIATTN_CORE_DTYPE", "bf16"  # Makes fused triangle attention use bf16 operands.
OPM = L12
CCACHE = "ccache"  # JAX persistent compilation cache, enabled in every mode except `off`.
LEVERS_OFF_ENV = "MODEL_OPT_LEVERS_OFF"
COMPILE_WORD = "compile"  # Accepted in MODEL_OPT_LEVERS_OFF, but disables nothing in this kit.
COMPILE_STATE = "stock_jit"
TRIMUL, MEMF = "trimul_chunk", "mem_fraction"  # Memory optimizations available in `big`.
DRIVER = "patches/patched_files/af2_initial_guess/predict_pdb.py"  # Kit's patched copy of the predict_pdb.py driver.
PUBLIC_INPUTS = "tests/inputs/pdbs"
PRESET_FLAG = "-fast"  # Driver preset for -host_outputs, -device_params and -sort_by_length.


@dataclass(frozen=True)
class Lever:
    name: str
    flag: str  # Driver flag or environment variable.
    in_preset: bool = False  # Enabled by the driver's -fast preset.
    strategy: str = ""  # Strategy id from opt_core/STRATEGIES.json, or LOCAL.af2ig.<name>.
    switch: str = ""  # Flag or environment variable name, without its value.


LEVERS: Dict[str, Lever] = {
    L6: Lever(L6, "-host_outputs", in_preset=True, strategy="F6.host_sync_elimination", switch="-host_outputs"),
    L1: Lever(L1, "-device_params", in_preset=True, strategy="F6.weights_residency_init", switch="-device_params"),
    U1: Lever(U1, "-sort_by_length", in_preset=True, strategy="F6.item_ordering_prefetch", switch="-sort_by_length"),
    L7: Lever(L7, "-precompile N", strategy="LOCAL.af2ig.precompile", switch="-precompile"),
    L8: Lever(L8, "-flash_attn", strategy="F1.flash_triatt", switch="-flash_attn"),
    L9: Lever(L9, "-subbatch N", strategy="F7.chunked_eval", switch="-subbatch"),
    L18: Lever(L18, "-tmpl_pointwise_sub N", strategy="F7.chunked_eval", switch="-tmpl_pointwise_sub"),
    L19: Lever(
        L19,
        "env AF2IG_OPT_TRIATTN_CORE_DTYPE=bf16",
        strategy="LOCAL.af2ig.triattn_core_bf16",
        switch="AF2IG_OPT_TRIATTN_CORE_DTYPE",
    ),
    L10: Lever(L10, "-fused_triattn", strategy="F1.flash_triatt", switch="-fused_triattn"),
    L11: Lever(L11, "-fused_trimul", strategy="F2.fpf_trimul_fast", switch="-fused_trimul"),
    L12: Lever(L12, "-opm_reassoc", strategy="LOCAL.af2ig.opm_reassoc", switch="-opm_reassoc"),
    TRIMUL: Lever(TRIMUL, "-trimul_chunk <rows>:<min residues>", strategy="F7.chunked_eval", switch="-trimul_chunk"),
    MEMF: Lever(
        MEMF,
        "env XLA_PYTHON_CLIENT_MEM_FRACTION=0.95",
        strategy="F7.jax_memory_flags",
        switch="XLA_PYTHON_CLIENT_MEM_FRACTION",
    ),
    "L13": Lever("L13", "-program_cache", strategy="F3.jit_cache_keyed", switch="-program_cache"),
    L15: Lever(L15, "-prefetch N", strategy="F6.item_ordering_prefetch", switch="-prefetch"),
    L16: Lever(L16, "-overlap_output N", strategy="F6.item_ordering_prefetch", switch="-overlap_output"),
    CCACHE: Lever(
        CCACHE,
        "env JAX_COMPILATION_CACHE_DIR=<root>/<stack key>/jax",
        strategy="F3.jit_cache_keyed",
        switch="JAX_COMPILATION_CACHE_DIR",
    ),
}
MEMORY_LEVERS = (TRIMUL, MEMF)
MEMORY_DEFAULT = (MEMF,)  # Enabled by default in `big`.
MEMORY_OPT_IN = (TRIMUL,)  # Enabled only when AF2IG_OPT_TRIMUL_CHUNK is set.
PROGRAM_LEVERS = ("L7", "L13")  # Compile on background threads (L7) and cache compiled models across processes (L13).
PIPELINE_LEVERS = (L15, L16)  # Prefetch inputs and write outputs on background threads.
DEPLOYMENT_LEVERS = (CCACHE,)


def _check_switches() -> None:
    """Check that each optimization has a nonempty `switch` without whitespace."""
    missing = [k for k, lv in LEVERS.items() if not lv.switch or any(c.isspace() for c in lv.switch)]
    if missing:
        raise RuntimeError(f"registry: lever(s) without a one-token switch: {missing}")


_check_switches()
