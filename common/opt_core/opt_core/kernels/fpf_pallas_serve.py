"""Dispatch fused Pallas kernels for pair-stack blocks of pairformer and Evoformer models.

`glu_transposed_masked` matches the transposed, masked output of tokamax.gated_linear_unit bit for
bit (same tile policy, same rounding points).
"""

import importlib
import re
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

NAME = "fpf_pallas"  # Bundled kernel package name.
GLUT_NAME = "pallas_glut"  # Bundled GLU kernel module name.
TRIMUL_FILE, TRIATTN_FILE = "trimul_pallas", "triattn_pallas"

# Tile configurations per CUDA compute capability.
TILE_TABLES: Dict[str, Dict[str, Any]] = {
    "8.0": dict(  # A100 (sm_80).
        trimul=dict(t1=64, w1=4, s1=2, t2=64, w2=4, s2=2, ein="xla"),
        trimul_by_n={},
        attn_default=dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=32, wa=4, sa=3),
        attn_by_n={768: dict(bq=128), 1024: dict(t2=128, w2=8, bk=64), 1536: dict(bq=128), 2048: dict(t1=128, bk=64)},
        # Float32 tiles, with separate triangle multiplication tiles for jax 0.5.
        attn_f32_default=dict(t1=64, w1=4, hc1=64, t2=32, w2=4, hc2=32, bq=64, bk=64, wa=4, sa=2, vt=1),
        attn_f32_by_n={},
        trimul_f32=dict(t1=32, w1=4, hc1=64, t2=64, w2=4, hc2=32, ein="xla"),
        trimul_f32_by_n={},
        f32_by_jax_line={
            "0.5": dict(trimul_f32=dict(t1=64, w1=4, hc1=32, t2=64, w2=4, hc2=16, ein="xla"), trimul_f32_by_n={})
        },
    ),
    "9.0": dict(  # H100 (sm_90).
        trimul=dict(t1=64, w1=8, s1=2, t2=64, w2=8, s2=2, ein="xla"),
        trimul_by_n={},
        attn_default=dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=64, wa=4, sa=3),
        attn_by_n={1024: dict(bq=128, bk=32, wa=4, sa=3)},
        attn_f32_default=dict(t1=64, w1=4, hc1=128, t2=64, w2=4, hc2=64, bq=64, bk=64, wa=4, sa=2, vt=1),
        attn_f32_by_n={1408: dict(bq=128, bk=32, sa=2)},
        trimul_f32=dict(t1=64, w1=4, hc1=32, t2=64, w2=4, hc2=32, ein="xla"),
        trimul_f32_by_n={},
    ),
    "10.0": dict(  # B200 (sm_100a).
        trimul=dict(t1=128, w1=8, s1=2, t2=64, w2=4, s2=3, ein="xla"),
        trimul_by_n={256: dict(t2=128, w2=8, s2=2), 768: dict(t2=128, w2=8, s2=2)},
        attn_default=dict(t1=128, w1=4, t2=128, w2=4, bq=128, bk=32, wa=4, sa=2),
        attn_by_n={256: dict(sa=3)},
    ),
    "10.3": dict(  # B300 (sm_103a): B200 tiles, except H100 tiles at N=256.
        trimul=dict(t1=128, w1=8, s1=2, t2=64, w2=4, s2=3, ein="xla"),
        trimul_by_n={256: dict(t1=64, w1=8, s1=2, t2=64, w2=8, s2=2), 768: dict(t2=128, w2=8, s2=2)},
        attn_default=dict(t1=128, w1=4, t2=128, w2=4, bq=128, bk=32, wa=4, sa=2),
        attn_by_n={256: dict(t1=64, w1=4, t2=64, w2=4, bq=64, bk=64, wa=4, sa=3)},
    ),
}
TILE_TABLES_SOURCE = {"8.0": "A100 sweeps", "9.0": "H100 sweeps", "10.0": "B200 sweeps", "10.3": "B300 sweeps"}
FALLBACK_CC = "9.0"
# Set to 1 to use the FALLBACK_CC table on unrecognized GPU generations.
FALLBACK_ENV = "OPT_CORE_PALLAS_ALLOW_FALLBACK_CC"

# Smallest tiles, for GPUs of a known generation without their own tuned table.
SAFE_TABLE: Dict[str, Any] = dict(
    trimul=dict(t1=32, w1=4, s1=1, t2=32, w2=4, s2=1, ein="xla"),
    trimul_by_n={},
    attn_default=dict(t1=32, w1=4, t2=32, w2=4, bq=32, bk=32, wa=4, sa=1),
    attn_by_n={},
    trimul_f32=dict(t1=32, w1=4, hc1=32, t2=32, w2=4, hc2=16, ein="xla"),
    trimul_f32_by_n={},
    attn_f32_default=dict(t1=32, w1=4, hc1=32, t2=32, w2=4, hc2=32, bq=32, bk=32, wa=4, sa=1, vt=1),
    attn_f32_by_n={},
)
GENERATION_SAFE_TABLES: Dict[str, Dict[str, Any]] = {"8.x": SAFE_TABLE, "9.x": SAFE_TABLE, "10.x": SAFE_TABLE}
SAFE_SHAPE_WORD = "tile_table"  # Label reported when the SAFE_TABLE tiles are used.
_SAFE_ANNOUNCED: Dict[str, str] = {}  # Maps compute capability to the generation whose safe tiles were used.

EQUATIONS = {
    "outgoing": "ikc,jkc->ijc",
    "incoming": "kjc,kic->ijc",
    "ikc,jkc->ijc": "ikc,jkc->ijc",
    "kjc,kic->ijc": "kjc,kic->ijc",
}
# Maps each orientation to the kernels' `transpose` flag.
ORIENTATIONS = {"starting": False, "ending": True, "per_row": False, "per_column": True}
HEAD_DIMS = (16, 32, 64)  # Head dims the attention kernels support.
MAX_HD = 256  # Upper bound on num_head * head_dim.
N_MULTIPLE = 64  # The H100 tiles need N divisible by this.
C_RANGE = (16, 256)  # pair channels: C % 16 == 0 within this range
SERVED_DTYPES = {"trimul": ("bfloat16", "float32"), "triattn": ("bfloat16", "float32")}
SERVED_DTYPE = "bfloat16"
F32_DTYPE = "float32"

# Rejection reasons, reported as `Refusal.kind`.
NO_TILES = "no_tiles"
RANK_NOT_3, NOT_SQUARE = "rank_not_3", "not_square"
DTYPE_NOT_SERVED = "dtype_not_served"
DTYPE_NOT_BF16 = DTYPE_NOT_SERVED  # Deprecated alias for DTYPE_NOT_SERVED.
UNKNOWN_PRECISION = "unknown_precision"
PRECISION_REQUIRED = "precision_required"
PRECISION_UNLAUNCHABLE = "precision_unlaunchable"

# Accuracy and limitations of the float32 kernels, by jax minor version.
F32_LINES: Dict[str, Dict[str, Any]] = {
    "0.5": {
        "tf32_class": "bf16op",  # Pallas-Triton truncates f32 operands to tf32 on this version.
        "cause": (
            "at default precision, Pallas-Triton truncates f32 operands to tf32, so over a block the error is close "
            "to that of bf16 operands"
        ),
        # Maximum relative RMS error of `tf32` against a full-precision reference.
        "ceiling": {"triattn": 6.0e-3, "trimul": 1.5e-3},
        "unlaunchable": {
            (
                "triattn",
                "ieee",
            ): (
                "the f32 attention kernel at this precision needs 98304 bytes of shared memory per program and fails "
                "to launch with CUDA_ERROR_OUT_OF_MEMORY on this jax version ('tf32x3' works)"
            )
        },
        "evidence": "jax 0.5.3 / jaxlib 0.5.3 on H100 80GB HBM3",
    },
    "0.10": {
        "tf32_class": "body",
        "ratio": 1.25,
        "ceiling": {},
        "unlaunchable": {},
        "cause": (
            "at default precision, Pallas-Triton rounds f32 operands to the nearest tf32, like XLA's default f32 GEMM"
        ),
        "evidence": "jax 0.10.2 on H100",
    },
}
F32_LINE_DEFAULT_AT_OR_ABOVE = "0.10"  # Newer jax versions without their own entry use this version's entry.
N_NOT_MULTIPLE, C_NOT_MULTIPLE, C_OUT_OF_RANGE = "n_not_tile_multiple", "c_not_multiple_of_16", "c_out_of_range"
MASK_SHAPE, HEAD_DIM_UNSUPPORTED, HD_TOO_LARGE = "mask_shape", "head_dim_unsupported", "heads_x_dim_gt_256"
BACKEND_NOT_GPU, KERNEL_IMPORT_FAILED = "backend_not_gpu", "kernel_import_failed"
BIAS_KEYS_INCOMPLETE, UNKNOWN_KEY_MASK = "bias_keys_incomplete", "unknown_key_mask"
KEY_MASKS = ("by_column", "by_line")


class Refusal(RuntimeError):
    """Error for an unsupported call, with the reason in `kind`."""

    def __init__(self, kind: str, detail: str = ""):
        self.kind = kind
        self.detail = detail
        super().__init__(f"{NAME}: {kind}" + (f" — {detail}" if detail else ""))


F32_BY_JAX_LINE = "f32_by_jax_line"
_LINE_TABLES: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _line_table(cc: str) -> Dict[str, Any]:
    """Return TILE_TABLES[cc], with any f32 tile overrides listed for the installed jax version."""
    t = TILE_TABLES[cc]
    by_line = t.get(F32_BY_JAX_LINE)
    if not by_line:
        return t
    line = jax_line()
    if line not in by_line:
        return t
    key = (cc, line)
    if key not in _LINE_TABLES:
        merged = {k: v for k, v in t.items() if k != F32_BY_JAX_LINE}
        merged.update(by_line[line])
        _LINE_TABLES[key] = merged
    return _LINE_TABLES[key]


def generation(cc: Optional[str]) -> Optional[str]:
    """Return the generation key of `cc`, e.g. "8.x" for "8.6", or None if unsupported."""
    m = re.match(r"^\s*(\d+)\.(\d+)\s*$", cc or "")
    if not m:
        return None
    gen = f"{int(m.group(1))}.x"
    return gen if gen in GENERATION_SAFE_TABLES else None


def safe_row(cc: Optional[str], family: str, dtype: Any = SERVED_DTYPE) -> Dict[str, Any]:
    """Return the SAFE_TABLE tiles for `family` and `dtype` on `cc`'s GPU generation."""
    gen = generation(cc)
    if gen is None:
        raise Refusal(
            NO_TILES,
            f"no-tiles:{cc or '?'} (no default tile configuration for this compute capability; supported generations: "
            f"{sorted(GENERATION_SAFE_TABLES)})",
        )
    base = {"trimul": "trimul", "attn": "attn", "triattn": "attn"}[family]
    row, _ = _rows(GENERATION_SAFE_TABLES[gen], base, dtype, cc)
    return row


_SAFE_NET = None


def safe_net():
    """Return the process-wide `SafeNet` for this kernel."""
    global _SAFE_NET
    if _SAFE_NET is None:
        from . import safe_settings as _helper  # noqa: WPS433

        _SAFE_NET = _helper.SafeNet(NAME, refused=lambda msg: Refusal(NO_TILES, msg))
    return _SAFE_NET


def _serve_safe(cc: str, gen: str) -> Dict[str, Any]:
    """Return the safe tile table for generation `gen`, logging its first use."""
    from . import safe_settings as _helper  # noqa: WPS433

    _SAFE_ANNOUNCED.setdefault(cc, gen)
    return safe_net().no_cell(
        SAFE_SHAPE_WORD, lambda rows: rows, GENERATION_SAFE_TABLES[gen], where=_helper.where_word(cc, None)
    )


def tables_for(cc: Optional[str] = None) -> Tuple[str, Dict[str, Any], bool]:
    """Return `(cc, table, own)`, where `own` is True if `cc` has its own tuned table."""
    import os  # noqa: WPS433

    cc = cc if cc is not None else compute_capability()
    if cc in TILE_TABLES:
        return cc, _line_table(cc), True
    gen = generation(cc)
    if gen is not None:
        return cc, _serve_safe(cc, gen), False
    if os.environ.get(FALLBACK_ENV, "").strip() == "1":
        return cc, TILE_TABLES[FALLBACK_CC], False
    raise Refusal(
        NO_TILES,
        f"no-tiles:{cc or '?'} (no tile table for this GPU, only for {sorted(TILE_TABLES)} and generations "
        f"{sorted(GENERATION_SAFE_TABLES)}. Set {FALLBACK_ENV}=1 to use the {FALLBACK_CC} table, recorded as "
        f"tiles={tiles_label(cc, own=False)}, or run the original code with --mode off)",
    )


def tiles_label(cc: Optional[str] = None, own: Optional[bool] = None) -> str:
    if own is None:
        cc, _, own = tables_for(cc)
    if own:
        return f"own:{cc}"
    gen = generation(cc)
    return f"safe:{gen}" if gen is not None else f"fallback:{cc or '?'}->{FALLBACK_CC}"


def compute_capability() -> str:
    try:
        import jax  # noqa: WPS433

        return str(getattr(jax.devices()[0], "compute_capability", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _rows(t: Dict[str, Any], base: str, dtype: Any, cc_: Optional[str]):
    """Return the default and per-N tile configs for `base` at `dtype`."""
    f32 = _dtype_name(dtype) == F32_DTYPE
    key = {
        "trimul": ("trimul_f32", "trimul_f32_by_n") if f32 else ("trimul", "trimul_by_n"),
        "attn": ("attn_f32_default", "attn_f32_by_n") if f32 else ("attn_default", "attn_by_n"),
    }[base]
    if key[0] not in t:
        raise Refusal(
            NO_TILES,
            f"no-f32-tiles:{cc_ or '?'} (no float32 tile configuration for {base}; available for: "
            f"{sorted(c for c, tb in TILE_TABLES.items() if key[0] in tb)})",
        )
    return dict(t[key[0]]), dict(t.get(key[1], {}))


def trimul_cfg(
    n: int, cc: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None, dtype: Any = SERVED_DTYPE
) -> Dict[str, Any]:
    """Return the triangle multiplication tile config for pair size `n`."""
    cc_, t, _ = tables_for(cc)
    out, by_n = _rows(t, "trimul", dtype, cc_)
    out.update({k: v for k, v in by_n.get(int(n), {}).items()})
    out.update(overrides or {})
    return out


def attn_cfg(
    n: int, cc: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None, dtype: Any = SERVED_DTYPE
) -> Dict[str, Any]:
    cc_, t, _ = tables_for(cc)
    out, by_n = _rows(t, "attn", dtype, cc_)
    out.update({k: v for k, v in by_n.get(int(n), {}).items()})
    out.update(overrides or {})
    return out


def required_multiple(kind: str, n: Optional[int] = None, cc: Optional[str] = None, dtype: Any = SERVED_DTYPE) -> int:
    """Return the LCM of the tile sizes for `kind`, which must divide N."""
    import math  # noqa: WPS433

    if kind == "trimul":
        c = trimul_cfg(int(n) if n is not None else -1, cc, dtype=dtype)
        tiles = [c["t1"], c["t2"]] + ([c["tm"], c["tn"], c["tk"]] if c.get("ein") == "pallas" else [])
    else:
        c = attn_cfg(int(n) if n is not None else -1, cc, dtype=dtype)
        tiles = [c["t1"], c["t2"], c["bq"], c["bk"]]
    out = 1
    for t in tiles:
        out = out * int(t) // math.gcd(out, int(t))
    return out


def kernel_n(kind: str, n: int, cc: Optional[str] = None, dtype: Any = SERVED_DTYPE) -> int:
    """Return `n` rounded up to the pair size the kernels run at."""
    m = required_multiple(kind, None, cc, dtype)
    nk = -(-int(n) // m) * m
    m2 = required_multiple(kind, nk, cc, dtype)  # The tile config for the padded size may need a larger multiple.
    return nk if nk % m2 == 0 else -(-int(n) // m2) * m2


def _dtype_name(dtype: Any) -> str:
    return str(getattr(dtype, "name", dtype))


def head_dim(c: int, num_head: int) -> int:
    return max(int(c) // int(num_head), 16)


def served_reason(
    kind: str,
    act_shape: Sequence[int],
    act_dtype: Any,
    mask_shape: Optional[Sequence[int]],
    num_head: Optional[int] = None,
    cc: Optional[str] = None,
    pad: bool = True,
) -> Optional[str]:
    """Return None if a `kind` block handles this call, else the rejection reason."""
    shape = tuple(int(s) for s in act_shape)
    if len(shape) != 3:
        return RANK_NOT_3
    if _dtype_name(act_dtype) not in SERVED_DTYPES.get(kind, (SERVED_DTYPE,)):
        return DTYPE_NOT_SERVED
    n, n2, c = shape
    if n != n2:
        return NOT_SQUARE
    if not pad and n % (required_multiple(kind, n, cc, act_dtype) if cc is not None else N_MULTIPLE) != 0:
        return N_NOT_MULTIPLE
    if c % 16 != 0:
        return C_NOT_MULTIPLE
    if not (C_RANGE[0] <= c <= C_RANGE[1]):
        return C_OUT_OF_RANGE
    if mask_shape is None or tuple(int(s) for s in mask_shape) != (n, n):
        return MASK_SHAPE
    if kind == "triattn":
        if num_head is None:
            return HEAD_DIM_UNSUPPORTED
        d = head_dim(c, num_head)
        if d not in HEAD_DIMS:
            return HEAD_DIM_UNSUPPORTED
        if int(num_head) * d > MAX_HD:
            return HD_TOO_LARGE
    return None


_MODS: Dict[str, Any] = {}


def _routed_names():
    from . import routed  # noqa: WPS433

    return routed()


def _load(file: str):
    if file in _MODS:
        return _MODS[file]
    import sys

    pkg_name = NAME if (NAME in sys.modules or NAME in _routed_names()) else __package__ + "." + NAME
    try:
        mod = importlib.import_module(pkg_name + "." + file)
    except ImportError as e:
        kind = "jax_missing" if getattr(e, "name", "") in ("jax", "jaxlib") else KERNEL_IMPORT_FAILED
        raise Refusal(kind, repr(e)[:300]) from e
    _MODS[file] = mod
    return mod


def kernels():
    return _load(TRIMUL_FILE), _load(TRIATTN_FILE)


def glut_module():
    if GLUT_NAME in _MODS:
        return _MODS[GLUT_NAME]
    import sys

    name = GLUT_NAME if (GLUT_NAME in sys.modules or GLUT_NAME in _routed_names()) else __package__ + "." + GLUT_NAME
    try:
        mod = importlib.import_module(name)
    except ImportError as e:
        raise Refusal("tokamax_missing" if "tokamax" in repr(e) else KERNEL_IMPORT_FAILED, repr(e)[:300]) from e
    _MODS[GLUT_NAME] = mod
    return mod


def probe(require_gpu: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ok": False,
        "kind": None,
        "detail": "",
        "jax": None,
        "backend": None,
        "cc": "",
        "own_table": False,
    }
    try:
        import jax  # noqa: WPS433

        out["jax"] = getattr(jax, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        out.update(kind="jax_missing", detail=repr(e)[:200])
        return out
    try:
        from jax.experimental.pallas import triton as _plgpu  # noqa: F401, WPS433
    except Exception as e:  # noqa: BLE001
        out.update(kind="pallas_missing", detail=repr(e)[:200])
        return out
    try:
        out["backend"] = jax.default_backend()
    except Exception as e:  # noqa: BLE001
        out["backend"] = f"unknown:{e!r}"[:60]
    if require_gpu and out["backend"] != "gpu":
        out.update(
            kind=BACKEND_NOT_GPU,
            detail=f"jax.default_backend() is {out['backend']!r}; the Pallas kernels run on GPU only",
        )
        return out
    try:
        kernels()
    except Refusal as r:
        out.update(kind=r.kind, detail=r.detail)
        return out
    try:
        cc, _, own = tables_for()
    except Refusal as r:
        out.update(kind=r.kind, detail=r.detail, cc=compute_capability())
        return out
    out.update(ok=True, cc=cc, own_table=own, tiles=tiles_label(cc, own))
    return out


def require(require_gpu: bool = True) -> Dict[str, Any]:
    p = probe(require_gpu=require_gpu)
    if not p["ok"]:
        raise Refusal(p["kind"] or KERNEL_IMPORT_FAILED, p["detail"])
    return p


def attn_params_from_tree(tree: Dict[str, Any]) -> Dict[str, Any]:
    return kernels()[1].attn_params_from_haiku(tree)


def attn_params(
    *, ln_scale, ln_offset, q_w, k_w, v_w, bias_w, gate_w, out_w, gate_b=None, out_b=None, weights_dtype=None
) -> Dict[str, Any]:
    """Build the parameters for `tri_attn_block`.

    For float32 activations, pass `weights_dtype=jnp.float32`, or the weights are rounded to bf16.
    """
    import jax.numpy as jnp  # noqa: WPS433

    f32 = jnp.float32
    bf16 = jnp.bfloat16 if weights_dtype is None else weights_dtype
    C, H, D = (int(s) for s in q_w.shape)
    HD = H * D
    wb16 = jnp.zeros((C, 16), bias_w.dtype).at[:, :H].set(bias_w)
    out = dict(
        ln_scale=ln_scale.astype(f32),
        ln_offset=ln_offset.astype(f32),
        wq_t=q_w.reshape(C, HD).astype(bf16),
        wk_t=k_w.reshape(C, HD).astype(bf16),
        wv2=v_w.reshape(C, HD).astype(bf16),
        wb16=wb16.astype(bf16),
        wg_t=gate_w.reshape(C, HD).astype(bf16),
        wo=out_w.reshape(HD, C).astype(bf16),
        H=H,
        D=D,
    )
    if (gate_b is None) != (out_b is None):
        raise Refusal(BIAS_KEYS_INCOMPLETE, "attn_params: gate_b and out_b must be given together")
    if gate_b is not None:
        out.update(bg=gate_b.reshape(HD).astype(f32), bo=out_b.reshape(C).astype(f32))
    return out


def trimul_params(
    *,
    ln_in_scale,
    ln_in_offset,
    left_w,
    right_w,
    left_gate_w,
    right_gate_w,
    ln_c_scale,
    ln_c_offset,
    out_w,
    gate_w,
    left_b=None,
    right_b=None,
    left_gate_b=None,
    right_gate_b=None,
    out_b=None,
    gate_b=None,
) -> Dict[str, Any]:
    import jax.numpy as jnp  # noqa: WPS433

    C = int(left_w.shape[0])

    def interleave(a, b):
        return jnp.stack([a, b], axis=-1).reshape(a.shape[:-1] + (2 * C,))

    out = dict(
        ln_in_scale=ln_in_scale,
        ln_in_offset=ln_in_offset,
        w_proj=interleave(left_w, right_w),
        w_gate=interleave(left_gate_w, right_gate_w),
        ln_c_scale=ln_c_scale,
        ln_c_offset=ln_c_offset,
        w_out=out_w,
        w_gl=gate_w,
    )
    biases = [left_b, right_b, left_gate_b, right_gate_b, out_b, gate_b]
    if any(b is not None for b in biases):
        if any(b is None for b in biases):
            raise Refusal(BIAS_KEYS_INCOMPLETE, "trimul_params: give all six biases or none")
        out.update(
            b_proj=interleave(left_b, right_b), b_gate=interleave(left_gate_b, right_gate_b), b_out=out_b, b_gl=gate_b
        )
    return out


def _refuse_unserved(
    kind: str, act, mask, num_head: Optional[int] = None, cc: Optional[str] = None, pad: bool = True
) -> str:
    cc = tables_for(cc)[0]
    r = served_reason(
        kind, act.shape, act.dtype, None if mask is None else mask.shape, num_head=num_head, cc=cc, pad=pad
    )
    if r is not None:
        raise Refusal(
            r,
            f"{kind}: act {tuple(act.shape)} {_dtype_name(act.dtype)}, mask "
            f"{None if mask is None else tuple(mask.shape)}, pair-size multiple "
            f"{required_multiple(kind, int(act.shape[0]) if len(act.shape) == 3 else None, cc, act.dtype)} on cc {cc}",
        )
    return cc


def _padded(act, mask, nk: int):
    import jax.numpy as jnp  # noqa: WPS433

    n = int(act.shape[0])
    if nk == n:
        return act, mask
    p = nk - n
    return jnp.pad(act, ((0, p), (0, p), (0, 0))), jnp.pad(mask, ((0, p), (0, p)))


def trimul_block(
    act,
    mask,
    params: Dict[str, Any],
    *,
    equation: str,
    cfg: Optional[Dict[str, Any]] = None,
    cc: Optional[str] = None,
    precision: str = "std",
    pad: bool = True,
):
    """Run the fused triangle multiplication on `act` [N, N, C].

    Float32 inputs need an explicit MMA `precision`.
    """
    if equation not in EQUATIONS:
        raise Refusal("unknown_equation", repr(equation))
    cc = _refuse_unserved("trimul", act, mask, cc=cc, pad=pad)
    from . import fpf_pallas_bias as B  # noqa: WPS433

    hb = B.has_bias(params, "trimul")
    if hb is None:
        raise Refusal(BIAS_KEYS_INCOMPLETE, f"trimul: if any bias is given, all of {B.TRIMUL_BIAS_KEYS} must be given")
    f32_route = _dtype_name(act.dtype) == F32_DTYPE
    mma = f32_precision(precision, "trimul") if f32_route else None
    n = int(act.shape[0])
    nk = kernel_n("trimul", n, cc, act.dtype) if pad else n
    a, m = _padded(act, mask, nk)
    c = trimul_cfg(nk, cc, cfg, dtype=act.dtype)
    if f32_route:
        from . import fpf_pallas_f32 as F  # noqa: WPS433

        out = F.triangle_multiplication_fused_f32(a, m, params, equation=EQUATIONS[equation], cfg=c, precision=mma)
        return (out if nk == n else out[:n, :n]).astype(act.dtype)
    c["f32_tri"] = precision == "hi"
    if hb:
        out = B.triangle_multiplication_fused_bias(a, m, params, equation=EQUATIONS[equation], cfg=c)
    else:
        out = kernels()[0].triangle_multiplication_fused(a, m, params, equation=EQUATIONS[equation], cfg=c)
    return (out if nk == n else out[:n, :n]).astype(act.dtype)


def _kernel_pair_mask(pair_mask, orientation: str, key_mask: str):
    """Return `pair_mask` in the [key, batch] layout that the kernels expect."""
    if key_mask not in KEY_MASKS:
        raise Refusal(UNKNOWN_KEY_MASK, repr(key_mask))
    if key_mask == "by_line" and not ORIENTATIONS[orientation]:
        import jax.numpy as jnp  # noqa: WPS433

        return jnp.swapaxes(pair_mask, -1, -2)
    return pair_mask


def _f32_module():
    return importlib.import_module(__name__.rsplit(".", 1)[0] + ".fpf_pallas_f32")


def __getattr__(name):
    if name == "F32_PRECISIONS":
        return _f32_module().PRECISIONS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def f32_precision(precision: Optional[str], kind: Optional[str] = None) -> str:
    """Validate and return the MMA `precision` required for float32 inputs."""
    F = _f32_module()
    if precision in ("std", None):
        raise Refusal(PRECISION_REQUIRED, "float32 inputs: precision= must be one of " + F.PRECISION_WORDS_HELP)
    if precision not in F.PRECISIONS:
        raise Refusal(
            UNKNOWN_PRECISION,
            f"float32 inputs: precision {precision!r} not supported, expected one of {F.PRECISIONS}. "
            + F.PRECISION_WORDS_HELP,
        )
    if kind is not None:
        row = f32_line_row()
        why = (row or {}).get("unlaunchable", {}).get((kind, precision))
        if why:
            raise Refusal(
                PRECISION_UNLAUNCHABLE,
                f"float32 inputs: precision {precision!r} not supported for {kind} on jax {jax_line()}: {why}",
            )
    return precision


def jax_line(version: Optional[str] = None) -> str:
    v = version
    if v is None:
        j = sys.modules.get("jax")
        if j is None:
            try:
                j = importlib.import_module("jax")
            except Exception:  # noqa: BLE001
                return "none"
        v = getattr(j, "__version__", "") or ""
    parts = re.match(r"^(\d+)\.(\d+)", str(v))
    return f"{int(parts.group(1))}.{int(parts.group(2))}" if parts else "none"


def f32_line_row(version: Optional[str] = None) -> Optional[Dict[str, Any]]:
    line = jax_line(version)
    if line in F32_LINES:
        return F32_LINES[line]

    def _t(s):
        return tuple(int(x) for x in s.split("."))

    try:
        if _t(line) >= _t(F32_LINE_DEFAULT_AT_OR_ABOVE):
            return F32_LINES[F32_LINE_DEFAULT_AT_OR_ABOVE]
    except ValueError:
        pass
    return None


def f32_class(precision: str, version: Optional[str] = None) -> str:
    if precision in ("tf32x3", "ieee"):
        return "f32"
    row = f32_line_row(version)
    if row is None:
        return "unlisted:" + jax_line(version)
    return str(row["tf32_class"])


def tri_attn_block(
    act,
    pair_mask,
    params: Dict[str, Any],
    *,
    orientation: str,
    ending_bias_transposed: bool = True,
    key_mask: str = "by_column",
    cfg: Optional[Dict[str, Any]] = None,
    cc: Optional[str] = None,
    precision: str = "std",
    pad: bool = True,
):
    """Run fused triangle self-attention on `act` [N, N, C]."""
    if orientation not in ORIENTATIONS:
        raise Refusal("unknown_orientation", repr(orientation))
    cc = _refuse_unserved("triattn", act, pair_mask, num_head=params["H"], cc=cc, pad=pad)
    from . import fpf_pallas_bias as B  # noqa: WPS433

    hb = B.has_bias(params, "triattn")
    if hb is None:
        raise Refusal(BIAS_KEYS_INCOMPLETE, f"attention: if any bias is given, all of {B.ATTN_BIAS_KEYS} must be given")
    f32_route = _dtype_name(act.dtype) == F32_DTYPE
    mma = f32_precision(precision, "triattn") if f32_route else None
    n = int(act.shape[0])
    nk = kernel_n("triattn", n, cc, act.dtype) if pad else n
    a, pm = _padded(act, _kernel_pair_mask(pair_mask, orientation, key_mask), nk)
    c = attn_cfg(nk, cc, cfg, dtype=act.dtype)
    if f32_route:
        from . import fpf_pallas_f32 as F  # noqa: WPS433

        out = F.grid_self_attention_fused_f32(
            a,
            pm,
            params,
            transpose=ORIENTATIONS[orientation],
            ending_bias_transposed=bool(ending_bias_transposed),
            cfg=c,
            precision=mma,
        )
        return (out if nk == n else out[:n, :n]).astype(act.dtype)
    c["f32_o"] = precision == "hi"
    if hb:
        out = B.grid_self_attention_fused_bias(
            a,
            pm,
            params,
            transpose=ORIENTATIONS[orientation],
            ending_bias_transposed=bool(ending_bias_transposed),
            cfg=c,
        )
    else:
        out = kernels()[1].grid_self_attention_fused(
            a,
            pm,
            params,
            transpose=ORIENTATIONS[orientation],
            ending_bias_transposed=bool(ending_bias_transposed),
            cfg=c,
        )
    return (out if nk == n else out[:n, :n]).astype(act.dtype)


def attention_core(
    q, k, v, bias, key_mask, *, cfg: Optional[Dict[str, Any]] = None, cc: Optional[str] = None, out_dtype=None
):
    """Run flash attention on [B, S, H, D] inputs, applying the 1/sqrt(D) scale internally.

    S must be divisible by the `bq` and `bk` tile sizes.
    """
    A = kernels()[1]
    S = int(q.shape[1])
    c = attn_cfg(S, cc, cfg)
    b = bias if bias.ndim == 4 else bias[None]
    return A.flash_attention_bshd(
        q, k, v, b, key_mask, bq=c["bq"], bk=c["bk"], num_warps=c["wa"], num_stages=c["sa"], out_dtype=out_dtype
    )


def glu_transposed_masked(x, weights, mask2d, *, activation, config=None):
    return glut_module().glu_transposed_masked(x, weights, mask2d, activation=activation, config=config)


def trimul_reference(act, mask, params: Dict[str, Any], *, equation: str, compute_dtype=None, precision=None):
    """Compute a pure-jnp reference for `trimul_block`, rounding each op to `compute_dtype`.

    Weights are first rounded to `act.dtype` on purpose, to match the model.
    """
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    f32 = jnp.float32
    cd = compute_dtype if compute_dtype is not None else f32
    hi = dict(precision=precision, preferred_element_type=f32)
    r = lambda x: x.astype(cd).astype(f32)  # noqa: E731
    rw = lambda w: w.astype(act.dtype).astype(f32)  # noqa: E731
    C = int(act.shape[-1])
    zeros_c, zeros_2c = jnp.zeros((C,), f32), jnp.zeros((2 * C,), f32)
    b_proj = params.get("b_proj", zeros_2c).astype(f32)
    b_gate = params.get("b_gate", zeros_2c).astype(f32)
    b_out = params.get("b_out", zeros_c).astype(f32)
    b_gl = params.get("b_gl", zeros_c).astype(f32)

    def ln(x, scale, offset):
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(x), axis=-1, keepdims=True) - jnp.square(mean)
        return (x - mean) * jax.lax.rsqrt(var + 1e-5) * scale.astype(f32) + offset.astype(f32)

    x = r(ln(act.astype(f32), params["ln_in_scale"], params["ln_in_offset"]))
    proj = r(jnp.einsum("ijc,cd->ijd", x, rw(params["w_proj"]), **hi) + b_proj)
    gate = r(jax.nn.sigmoid(r(jnp.einsum("ijc,cd->ijd", x, rw(params["w_gate"]), **hi) + b_gate)))
    prj = r(r(proj * mask.astype(f32)[:, :, None]) * gate)
    left, right = prj[:, :, 0::2], prj[:, :, 1::2]
    tri = r(jnp.einsum(EQUATIONS[equation], r(left), r(right), **hi))
    y = r(ln(tri, params["ln_c_scale"], params["ln_c_offset"]))
    out = r(jnp.einsum("ijc,cd->ijd", y, rw(params["w_out"]), **hi) + b_out)
    g = r(jax.nn.sigmoid(r(jnp.einsum("ijc,cd->ijd", x, rw(params["w_gl"]), **hi) + b_gl)))
    return r(out * g).astype(act.dtype)


def tri_attn_reference(
    act,
    pair_mask,
    *,
    ln_scale,
    ln_offset,
    q_w,
    k_w,
    v_w,
    bias_w,
    gate_w,
    out_w,
    orientation: str,
    ending_bias_transposed: bool = True,
    key_mask: str = "by_column",
    gate_b=None,
    out_b=None,
    precision=None,
    row_chunk: Optional[int] = None,
):
    """Compute a pure-jnp float32 reference for `tri_attn_block`.

    Weights are first rounded to `act.dtype` on purpose, to match the model.
    """
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    f32 = jnp.float32
    T = ORIENTATIONS[orientation]
    C, H, D = (int(s) for s in q_w.shape)
    hi = dict(precision=precision, preferred_element_type=f32)
    rw = lambda w: w.astype(act.dtype).astype(f32)  # noqa: E731
    x = act.astype(f32)
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x), axis=-1, keepdims=True) - jnp.square(mean)
    xln = (x - mean) * jax.lax.rsqrt(var + 1e-5) * ln_scale.astype(f32) + ln_offset.astype(f32)
    bias = jnp.einsum("qkc,ch->hqk", xln, rw(bias_w), **hi)
    if T and ending_bias_transposed:
        bias = jnp.swapaxes(bias, -1, -2)
    a = jnp.swapaxes(xln, 0, 1) if T else xln
    kmask = jnp.swapaxes(_kernel_pair_mask(pair_mask, orientation, key_mask), 0, 1) > 0
    q = jnp.einsum("bsc,chd->bshd", a, rw(q_w), **hi) * (1.0 / (D**0.5))
    k = jnp.einsum("bsc,chd->bshd", a, rw(k_w), **hi)
    v = jnp.einsum("bsc,chd->bshd", a, rw(v_w), **hi)

    def attend(qc, kc, vc, kmc):
        logits = jnp.einsum("bqhd,bkhd->bhqk", qc, kc, **hi) + bias[None]
        logits = jnp.where(kmc[:, None, None, :], logits, -1e9)
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), vc, **hi)

    B = int(q.shape[0])
    if row_chunk and B % int(row_chunk) == 0 and B // int(row_chunk) > 1:
        nb = B // int(row_chunk)
        rs = lambda x: x.reshape((nb, B // nb) + x.shape[1:])  # noqa: E731
        o = jax.lax.map(lambda t: attend(*t), (rs(q), rs(k), rs(v), rs(kmask))).reshape(q.shape)
    else:
        o = attend(q, k, v, kmask)
    g = jnp.einsum("bsc,chd->bshd", a, rw(gate_w), **hi) + (0.0 if gate_b is None else gate_b.astype(f32)[None, None])
    o = o * jax.nn.sigmoid(g)
    out = jnp.einsum("bshd,hdc->bsc", o, rw(out_w), **hi) + (0.0 if out_b is None else out_b.astype(f32)[None, None])
    if T:
        out = jnp.swapaxes(out, 0, 1)
    return out.astype(act.dtype)
