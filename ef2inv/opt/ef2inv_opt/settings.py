"""Upstream binder-design cookbook defaults and the deviations that a run records."""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# Cookbook module constants as shipped in stock/src/cookbook/tutorials/binder_design.py.
SHIPPED_CONSTANTS: Dict[str, object] = {
    "LOSS_WEIGHTS": {"intra_contact": 0.5, "inter_contact": 0.5, "glob": 0.2, "epitope": 0.5},
    "STEPS": 150,
    "LOG_INTERVAL": 5,
    "LEARNING_RATE": 0.1,
    "TEMPERATURE_MIN": 1e-2,
    "ESMC_MASK_FRACTION": 0.15,
    "LM_LOSS_BATCH_SIZE": 128,
    "LM_MASK_PASSES": 4,
    "COMPILE": True,
    "REUSE_ESMC": True,
}
SHIPPED_CALLS = {
    "inversion_lm_dropout": 0.5,
    "critic_lm_dropout": 0.25,
    "design_step_num_loops": 1,
    "design_step_num_sampling_steps": "50 if calculate_confidence else 1",
    "design_step_calculate_confidence": "temperature < 0.05",
    "critic_num_loops": 3,
    "critic_num_sampling_steps": 200,
    "critic_calculate_confidence": True,
    "esmc_lm_dtype": "float32",
    "replicate_choice": "random.seed(seed + step); random.randint over the 2 inversion models",
    "plm_grad_weight": "0.15 (0.05 for antibodies)",
    "kernel_backend": 'fused if available, then cuequivariance, then None',
    "chunk_size": "64, the model's default",
}

# Sentinel for an absent `--chunk-size`.
CHUNK_SHIPPED = "shipped"

# Upstream's keyword and default (or example value) for each flag, following binder_design.py
# `main`, l.1443-1453 = `design`, l.1325-1335.
STOCK_KNOBS = {
    "--batch-size": ("batch_size", 1),
    "--is-antibody": ("is_antibody", None),
    "--epitope-contact-distance": ("epitope_contact_distance", 12.0),
    "--binder-sequence": ("binder_sequence", None),
    "--use-scaling-critics": ("use_scaling_critics", True),
    "--binder-name": ("binder_name", "minibinder"),
}
STOCK_BINDER_NAME = "minibinder"  # Binder factory used in upstream's example.
USE_SCALING_CRITICS_BASE = False

# Kernel backends that upstream accepts, as in modeling_esmfold2_common.py:80-82.
KERNEL_BACKEND_SHIPPED = "shipped"  # Sentinel for an absent `--kernel-backend`.
KERNEL_BACKENDS = ("fused", "cuequivariance", None)
KERNEL_BACKEND_WORDS = ("fused", "cuequivariance", "None", "none")
KERNEL_BACKEND_NOTES = {
    "fused": (
        'this only affects folds without gradients (critics, confidence and first folds). Design steps need '
        'gradients, so this backend falls back to the reference PyTorch code for them'
    ),
    "cuequivariance": (
        'cuEquivariance runs the triangle updates in every fold, including design steps, and the pair-bias attention '
        'above 750 tokens. Design steps differ numerically from the reference PyTorch code'
    ),
    None: (
        'folds without gradients use the reference PyTorch code instead of the fused kernels. Design steps are the '
        'same as with the fused backend'
    ),
}  # Needs an entry for every value that `parse_kernel_backend` can return.


# Upstream's fused pair-bias kernel uses int32 offsets into z [B, L, L, 256].
PAIR_BIAS_DIM_Z = 256
PAIR_BIAS_HEADS = 16
PAIR_BIAS_OFFSET_MAX = 2**31 - 1
PAIR_BIAS_GUARDED_MODES = ("big", "fast")
PAIR_BIAS_WORD = "pair_bias_int32_bound"


def pair_bias_max_batch(n_tokens: int) -> int:
    """Return the largest batch size within the pair-bias int32 bound, or 0 if none fits."""
    L = int(n_tokens)
    return PAIR_BIAS_OFFSET_MAX // (max(PAIR_BIAS_DIM_Z, PAIR_BIAS_HEADS) * L * L)


def pair_bias_max_tokens(batch_size: int) -> int:
    """Return the largest token count within the pair-bias int32 bound at `batch_size`."""
    import math

    return math.isqrt(PAIR_BIAS_OFFSET_MAX // (max(PAIR_BIAS_DIM_Z, PAIR_BIAS_HEADS) * int(batch_size)))


def pair_bias_int32_problem(mode_name: str, kernel_backend, batch_size: int, n_tokens: int) -> Optional[str]:
    """Return a rejection message if a `fast` or `big` run would overflow the pair-bias kernel."""
    if mode_name not in PAIR_BIAS_GUARDED_MODES or kernel_backend not in (KERNEL_BACKEND_SHIPPED, "fused"):
        return None
    B, L = int(batch_size), int(n_tokens)
    offsets = B * L * L * max(PAIR_BIAS_DIM_Z, PAIR_BIAS_HEADS)
    if offsets <= PAIR_BIAS_OFFSET_MAX:
        return None
    fits = pair_bias_max_batch(L)
    remedy = (
        f"Lower --batch-size to <= {fits}"
        if fits >= 1
        else f'No batch size fits at {L} tokens (the limit at batch size 1 is {pair_bias_max_tokens(1)} tokens)'
    )
    return (
        f"{PAIR_BIAS_WORD}: batch {B} x {L}^2 tokens x {PAIR_BIAS_DIM_Z} = {offsets:,} elements, which overflows the "
        f"32-bit offsets of the original's fused pair-bias kernel. {remedy}"
    )


def parse_kernel_backend(value) -> object:
    """Parse `--kernel-backend` into a value for upstream's `set_kernel_backend`."""
    v = str(value).strip()
    if v not in KERNEL_BACKEND_WORDS:
        raise ValueError(f'--kernel-backend must be fused, cuequivariance or None, got {value!r}')
    return None if v in ("None", "none") else v


def as_argparse_type(fn):
    import argparse

    def conv(value):
        try:
            return fn(value)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e))

    conv.__name__ = fn.__name__
    return conv


def kernel_backend_word(value) -> str:
    return "None" if value is None else str(value)


def kernel_backend_note(value) -> tuple:
    return (f"--kernel-backend {kernel_backend_word(value)}", KERNEL_BACKEND_NOTES[value])


def parse_chunk_size(value) -> object:
    v = str(value).strip().lower()
    if v == "none":
        return None
    if v.isdigit() and int(v) > 0:
        return int(v)
    raise ValueError(f'--chunk-size must be none or a positive integer, got {value!r}')


def chunk_size_word(value) -> str:
    return "none" if value is None else str(value)


def user_switch_word(key: str, value) -> str:
    return chunk_size_word(value) if key == "chunk_size" else kernel_backend_word(value)


CANNOT_START = 5  # Exit code that asks the launcher to fall back to mode `off`.


def user_switches(mode, chunk_size=CHUNK_SHIPPED, kernel_backend=KERNEL_BACKEND_SHIPPED) -> Dict[str, object]:
    """Return the user's overrides of the mode's chunk size and kernel backend.

    Returns an empty dict for `off`.
    """
    if not getattr(mode, "is_kit", False):
        return {}
    out: Dict[str, object] = {}
    for key, val, mine in (
        ("chunk_size", chunk_size, getattr(mode, "chunk_size", CHUNK_SHIPPED)),
        ("kernel_backend", kernel_backend, getattr(mode, "kernel_backend", KERNEL_BACKEND_SHIPPED)),
    ):
        if isinstance(val, str) and val == CHUNK_SHIPPED:
            continue
        if val != mine or type(val) is not type(mine):
            out[key] = val
    return out


# In the optimized modes, memory plans and CUDA graph pools are sized for one trajectory.
BATCH_GT1_SENTENCE = '--batch-size >1 is supported only with --mode off'


def batch_size_problem(mode, batch_size) -> Optional[str]:
    return BATCH_GT1_SENTENCE if getattr(mode, "is_kit", False) and int(batch_size or 1) > 1 else None


EXACT_SWITCH_NOTES = {
    "kernel_backend": (
        'every model uses the {word} backend, as in --mode off with this flag. The cueq_tiles optimization needs '
        'cuEquivariance, so it is skipped. The other optimizations are unchanged'
    ),
    "chunk_size": (
        'every model uses chunk size {word}, as in --mode off with this flag. The optimizations are unchanged, '
        'and match the original bit for bit at that setting. Memory use is estimated without chunking, so the '
        'estimate is an upper bound'
    ),
}


def exact_switch_note(key: str, value) -> tuple:
    flag = "--chunk-size" if key == "chunk_size" else "--kernel-backend"
    word = user_switch_word(key, value)
    return (f"--mode exact with {flag} {word}", EXACT_SWITCH_NOTES[key].format(word=word))


@dataclass(frozen=True)
class Settings:
    binder_len: Optional[int]
    use_scaling_critics: bool = False
    batch_size: int = 1
    is_antibody: Optional[bool] = False
    epitope_contact_distance: float = 12.0
    deviations: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    def design_kwargs(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "is_antibody": self.is_antibody,
            "epitope_contact_distance": self.epitope_contact_distance,
        }


def _deviations(binder_len, use_scaling_critics: bool = False, binder_name: Optional[str] = None) -> List[str]:
    scaling = (
        []
        if use_scaling_critics
        else [
            (
                "use_scaling_critics: False (the original script defaults to True, but the kit doesn't "
                "download the 15 scaling critics)"
            )
        ]
    )
    if binder_name is not None:
        length = [
            f'binder: the preset {binder_name!r} (its length depends on the seed'
            + (f": {binder_len} for this seed)" if binder_len is not None else ")")
        ]
    else:
        length = [
            (
                f"binder_len: fixed {binder_len} (the original's default is the 'minibinder' preset, with a "
                "random length of 60-200)"
            )
        ]
    return [
        *length,
        *scaling,
        'target: a preset, or the sequence given with --target-sequence; hotspots only if given',
    ]


def binder_word(binder_len, binder_name=None, binder_sequence=None) -> str:
    if binder_len is not None:
        return str(int(binder_len))
    if binder_sequence is not None:
        return str(len(binder_sequence))
    return str(binder_name or STOCK_BINDER_NAME)


def for_run(
    binder_len,
    *,
    binder_name: Optional[str] = None,
    batch_size: int = 1,
    is_antibody: Optional[int] = None,
    epitope_contact_distance: float = 12.0,
    use_scaling_critics: int = 0,
    binder_sequence: Optional[str] = None,
) -> Settings:
    if binder_len is None and binder_sequence is not None:
        binder_len = len(binder_sequence)
    if binder_len is None:
        if int(batch_size) < 1:
            raise ValueError(f'--batch-size must be a positive integer, got {batch_size!r}')
        name = binder_name or STOCK_BINDER_NAME
        return Settings(
            binder_len=None,
            use_scaling_critics=bool(int(use_scaling_critics)),
            batch_size=int(batch_size),
            is_antibody=(None if is_antibody is None else bool(int(is_antibody))),
            epitope_contact_distance=float(epitope_contact_distance),
            deviations=_deviations(None, bool(int(use_scaling_critics)), name),
        )
    L = int(binder_len)
    if L <= 0:
        raise ValueError(f'--binder-len must be a positive integer, got {binder_len!r}')
    if int(batch_size) < 1:
        raise ValueError(f'--batch-size must be a positive integer, got {batch_size!r}')
    if binder_sequence is not None and len(binder_sequence) != L:
        raise ValueError(
            f'--binder-sequence has {len(binder_sequence)} residues but --binder-len is {L}. They must match'
        )
    if is_antibody and binder_name is None and binder_sequence is None:
        raise ValueError(
            "--binder-len makes a plain binder, even with --is-antibody 1. Use --binder-name or "
            "--binder-sequence instead"
        )
    critics = bool(int(use_scaling_critics))
    dev = _deviations(L, critics, binder_name)
    if binder_sequence is not None:
        dev[0] = (
            f"binder_len: fixed {L}, the length of --binder-sequence (the original's default is the 'minibinder' "
            "preset, with a random length of 60-200)"
        )
    ab: Optional[bool] = (
        bool(int(is_antibody))
        if is_antibody is not None
        else (None if (binder_sequence is not None or binder_name is not None) else False)
    )
    if is_antibody is not None:
        dev.append(
            f'is_antibody: {ab} (from --is-antibody; by default it is taken from the preset, or detected '
            'from the binder sequence)'
        )
    if float(epitope_contact_distance) != 12.0:
        dev.append(
            f"epitope_contact_distance: {float(epitope_contact_distance)} (--epitope-contact-distance; "
            "design() default 12.0, l.1335)"
        )
    return Settings(
        binder_len=L,
        use_scaling_critics=critics,
        batch_size=int(batch_size),
        is_antibody=ab,
        epitope_contact_distance=float(epitope_contact_distance),
        deviations=dev,
    )


def check_shipped(module) -> List[str]:
    """Return one line per cookbook constant that differs from SHIPPED_CONSTANTS."""
    bad = []
    for name, want in SHIPPED_CONSTANTS.items():
        got = getattr(module, name, "<absent>")
        if got != want:
            bad.append(f'{name}: got {got!r}, expected {want!r}')
    return bad
