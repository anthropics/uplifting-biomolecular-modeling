"""Define the modes and the optimizations that each one enables.

Mode `off` runs the upstream cookbook in a subprocess with no kit environment variables, modules or
directories. Mode `exact` enables optimizations such as pair trunk checkpointing, CUDA graphs, a
featurization cache and the cuEquivariance tile table. Its outputs are bit-identical to upstream's
when both run with deterministic settings, an unchunked pair stack and the cuEquivariance backend.
Mode `fast` adds custom kernels and is never bit-identical to upstream. Mode `big` builds on `fast`,
but checkpoints every pair block and turns off the CUDA graphs and other optimizations that keep
memory resident.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_MODE = "fast"
ENV_MODE = "EF2INV_OPT"  # Environment variable that selects the mode.
KIT_SWITCH = "EF2_FAST_KIT"  # Environment variable that the launcher sets to the mode's `kit_switch`.
DESIGN_KIT_DIRNAME = "design_speedups"  # Bundled design kit directory under opt/forward/.
KIT_MODULE_PREFIXES = ("ef2_",)
KIT_PATH_MARKER = "ef2_autograd_kernels.py"  # A sys.path entry containing this file is the kit's k/ directory.
STUBS_MARKER = os.path.join("modal", "__init__.py")  # Detects a `modal` package, which must not be on `sys.path`.
# No-op stub for the cookbook's `import modal`, since that SDK is not installed.
SDK_STANDIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_absent_sdk_stub.py")


@dataclass(frozen=True)
class Mode:
    name: str
    kit_switch: Optional[str]  # Value of EF2_FAST_KIT, or None to run upstream.
    levers: List[str]
    numerics_class: str
    tier: str
    what: str
    chunk_size: object = "shipped"  # Chunk size set on all models after load. "shipped" leaves it unchanged.
    kernel_backend: object = "shipped"  # Kernel backend set on all models after load. "shipped" leaves it unchanged.
    critic_chunk_size: object = "shipped"  # Critic models only. Ignored if a chunk size is given for all models.
    # Critic models only. Ignored if a kernel backend is given for all models.
    critic_kernel_backend: object = "shipped"

    @property
    def is_kit(self) -> bool:
        """Whether this mode installs the design kit."""
        return self.kit_switch is not None

    def critic_switches(self, chunk_size: object = "shipped", kernel_backend: object = "shipped") -> Dict[str, object]:
        """Return the chunk size and kernel backend for the critic models, and the source of each.

        A value set for all models wins over the mode's critic-only value.
        """
        out: Dict[str, object] = {}
        scope: Dict[str, str] = {}
        for key, every, critic in (
            ("chunk_size", chunk_size, self.critic_chunk_size),
            ("kernel_backend", kernel_backend, self.critic_kernel_backend),
        ):
            if every != "shipped":
                out[key], scope[key] = every, "all"
            elif critic != "shipped":
                out[key], scope[key] = critic, "critics"
            else:
                out[key], scope[key] = "shipped", "shipped"
        out["scope"] = scope
        return out


# Upstream's documented speed settings: unchunked pair stack and cuEquivariance kernels.
STOCK_CHUNK_SIZE = None
STOCK_KERNEL_BACKEND = "cuequivariance"
CRITIC_MODELS_ATTR = "hf_critic_models"  # Cookbook app attribute holding the critic models.
CRITIC_SWITCH_WORDS = (
    'critic models use no chunking and the cuequivariance backend, unless --chunk-size or --kernel-backend is given'
)

# Kernel optimizations shared by `fast` and `big`.
TIER2_KERNEL_LEVERS: List[str] = [
    'fused triangle multiplication, forward and backward (ef2_trimul fused)',
    "fused pair transition, forward and backward (agk transition=refround_lean)",
    'transition forward as a single CUDA kernel, on supported GPUs (ef2_t16_transition)',
    (
        'W12 projection and SwiGLU as one Triton kernel, when the single-kernel transition is not in use '
        '(ef2_kd3_gemmswiglu; sm_80)'
    ),
    "row-major frozen-LayerNorm backward (ef2_fused_ln)",
    'a faster first pass through checkpointed pair blocks (ef2_trimul_nosave; sm_90)',
    "bf16 confidence head on confidence steps (ef2_bf16_confidence)",
    'chunk size 64 on the inversion models, which only affects the confidence head',
    CRITIC_SWITCH_WORDS,
]
TIER2_NUMERICS = (
    'tier 2: not bit-identical to the original, because of bf16 products, a different summation order, a bf16 '
    'confidence head and, by default, a fix to the language model gradient'
)

MODES: Dict[str, Mode] = {
    "off": Mode("off", None, [], "stock (reference)", "stock", "the original script, without the kit's optimizations"),
    "exact": Mode(
        "exact",
        "exact",
        [
            'activation checkpointing based on free GPU memory (ef2_bwd_ckpt)',
            "tuned tile sizes for cuEquivariance's triangle multiplication (cueq_tiles; sm_80 and sm_90)",
            "skip-unused-confidence (agk.enable_skip_unused_confidence)",
            "deferred structure sample (ef2_lazy_structure)",
            (
                'diffusion sampler: pair bias computed once, and each denoising step run as a CUDA graph '
                '(ef2_pairbias_attn, ef2_sampler_graph)'
            ),
            'fused rotary embedding for ESMC (ef2_esmc_rope)',
            "faster preparation of each fold's inputs (ef2_loop_prep)",
            'pseudo-perplexity loss without waits for the GPU (ef2_loop_pppl)',
            'pseudo-perplexity loss run alongside the fold (ef2_esmc_overlap)',
            "ESMC-6B forward CUDA graph (ef2_esmc_graph)",
            "ESMC hidden states reused for the target, so only the binder's are recomputed (ef2_esmc_hoist)",
            'CUDA graph for the pseudo-perplexity loss, forward and backward (ef2_pppl_graph)',
            'CUDA graphs for the trunk, forward and backward, for small complexes (ef2_stepgraph)',
            'cached input features (featurisation_cache)',
        ],
        'exact: bit-identical to the original when both use --det 1 and the same chunk size and backend; otherwise '
        'tier 2 (small numerical differences)',
        "exact / 2",
        "optimizations that keep the original's arithmetic, with no chunking and the cuEquivariance backend",
        STOCK_CHUNK_SIZE,
        STOCK_KERNEL_BACKEND,
    ),
    "fast": Mode(
        "fast",
        "agk3",
        [
            *TIER2_KERNEL_LEVERS,
            "activation checkpointing only for the pair blocks that don't fit in GPU memory (ef2_bwd_ckpt)",
            'CUDA graphs for the trunk, forward and backward, for small complexes (ef2_stepgraph)',
            'the optimizations of mode exact (cueq_tiles then only affects the critics)',
        ],
        TIER2_NUMERICS,
        "2",
        "the fastest mode, with fused kernels that round differently from the original's, and by default a fix to "
        "the language model gradient",
        critic_chunk_size=STOCK_CHUNK_SIZE,
        critic_kernel_backend=STOCK_KERNEL_BACKEND,
    ),
    "big": Mode(
        "big",
        "big",
        [
            *TIER2_KERNEL_LEVERS,
            'activation checkpointing for every pair block (ef2_bwd_ckpt, memory_floor)',
            'no CUDA graphs for the trunk, since they hold on to memory (ef2_stepgraph is off)',
            (
                'turned off to save memory: ef2_pppl_graph, ef2_esmc_graph, ef2_esmc_hoist, ef2_sampler_graph, '
                'ef2_pairbias_attn and ef2_esmc_overlap'
            ),
            'the other optimizations of mode exact (cueq_tiles then only affects the critics)',
        ],
        TIER2_NUMERICS + '; the same kernels as mode fast',
        "2",
        'the kernels of mode fast with the least GPU memory: every pair block is checkpointed, '
        'and no CUDA graphs are used',
        critic_chunk_size=STOCK_CHUNK_SIZE,
        critic_kernel_backend=STOCK_KERNEL_BACKEND,
    ),
}
ALIASES: Dict[str, str] = {}
MODES.update({alias: MODES[target] for alias, target in ALIASES.items()})
# Mode names in order, without aliases.
MODE_NAMES: List[str] = sorted({m.name for m in MODES.values()}, key=["off", "exact", "fast", "big"].index)


def mode_word(name: Optional[str]) -> str:
    """Return `name`, falling back to EF2INV_OPT and then the default mode."""
    return name or os.environ.get(ENV_MODE) or DEFAULT_MODE


def alias_word(name: Optional[str]) -> Optional[str]:
    """Return the mode name if it is an alias, else None."""
    w = mode_word(name)
    return w if w in ALIASES else None


def resolve(name: Optional[str]) -> Mode:
    """Return the mode for a name, resolving aliases. Raise on unknown names."""
    n = mode_word(name)
    if n in MODES:
        return MODES[n]
    raise ValueError(f'unknown mode {n!r}. Choose from {sorted(MODES)}')


def kit_root(model_opt: Optional[str] = None) -> str:
    """Return the kit's opt/forward/ directory."""
    root = (
        model_opt or os.environ.get("MODEL_OPT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )
    return os.path.join(root, "opt", "forward")


def kit_paths(model_opt: Optional[str] = None) -> Dict[str, str]:
    fwd = kit_root(model_opt)
    return {
        "forward": fwd,
        "design_kit": os.path.join(fwd, DESIGN_KIT_DIRNAME),
        "k_dir": os.path.join(fwd, DESIGN_KIT_DIRNAME, "k"),
    }


def kit_presence(model_opt: Optional[str] = None) -> Dict[str, object]:
    """Report whether the design kit directory and its entry module exist."""
    kp = kit_paths(model_opt)
    root, entry = kp["design_kit"], os.path.join(kp["k_dir"], KIT_PATH_MARKER)
    return {"root": root, "root_present": os.path.isdir(root), "entry": entry, "entry_present": os.path.isfile(entry)}


JIT_CACHE_VAR = "EF2INV_JIT_CACHE"
JIT_LOCAL_ROOT_VAR = "EF2INV_JIT_LOCAL_ROOT"  # Root of the `per-box` JIT cache, by default a new temp directory.
JIT_CACHE_FORMS = ("shared", "per-box")
JIT_SHARED_ROOT_VAR = "MODEL_OPT_JIT_ROOT"
JIT_DIR_VARS = ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")


def jit_cache_form(value: Optional[str]) -> str:
    """Validate a JIT cache type, defaulting to `shared`."""
    v = (value or "shared").strip()
    if v not in JIT_CACHE_FORMS:
        raise ValueError(f"{JIT_CACHE_VAR} must be {' or '.join(JIT_CACHE_FORMS)}, got {v!r}")
    return v


def jit_cache_dirs(
    form: str, *, key: Optional[str] = None, local_root: Optional[str] = None, shared_root: Optional[str] = None
) -> Dict[str, str]:
    """Return the Triton and Inductor cache directories for a cache type."""
    form = jit_cache_form(form)
    if form == "shared":
        if not key:
            raise ValueError('a shared compile cache requires a key (see modes.jit_cache_key)')
        if not shared_root:
            raise ValueError(f'{JIT_SHARED_ROOT_VAR} is not set. Set it to a private directory for the compile cache')
        root = f"{shared_root.rstrip('/')}/{key}"
    else:
        import tempfile

        root = local_root or tempfile.mkdtemp(prefix="ef2inv-jitcache-")
    return {"TRITON_CACHE_DIR": f"{root}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{root}/inductor"}


def jit_cache_state(environ) -> Dict[str, object]:
    """Return an environment's JIT cache settings and the cache type they imply."""
    dirs = {v: environ.get(v) for v in JIT_DIR_VARS if environ.get(v)}
    shared_root = (environ.get(JIT_SHARED_ROOT_VAR) or "").rstrip("/") or None
    under = [d for d in dirs.values() if shared_root and (d.rstrip("/") + "/").startswith(shared_root + "/")]
    implied = "unset" if not dirs else ("shared" if under else "per-box")
    return {"switch": environ.get(JIT_CACHE_VAR), "shared_root": shared_root, "dirs": dirs, "form": implied}


def jit_cache_key() -> str:
    """Return the JIT cache key for the installed torch, CUDA and GPU."""
    from opt_core import jit_cache

    return jit_cache.key()
