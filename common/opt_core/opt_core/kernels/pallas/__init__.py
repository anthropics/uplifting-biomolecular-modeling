"""Select a Pallas or XLA implementation for pair-stack and MSA-stack ops.

Each op in `OPS` has several implementations, called rows. PALLAS_CELLS.json holds their timings,
keyed by jax version, compute capability, dtype, op, shape family, token bucket and direction.

Pallas attention can give wrong results unless a head_dim below 16 is zero-padded to 16.

The bundled sub-packages (provenance in each NOTICE file) include cd_trimul/, cd_layers/,
mlp_transition/ and opm_pallas/, plus rowshared_flash_pallas.py.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ... import cell_census as _CENSUS

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_FILE = os.path.join(HERE, "PALLAS_CELLS.json")

with open(CELLS_FILE, encoding="utf-8") as _f:
    TABLE: Dict[str, Any] = json.load(_f)

CELLS: Dict[str, Dict[str, Any]] = TABLE["cells"]
ROWS: Dict[str, Dict[str, Any]] = TABLE["rows"]
BRIDGE: Dict[str, Any] = TABLE["bridge"]
TUNED: Dict[str, Any] = TABLE.get("tuned", {})
OPS = ("attn", "triattn", "trimul", "glut", "transition", "ln", "opm")
CORE_ROWS = ("pallas_attn", "cd_triatt", "rowshared", "fpf_core", "triattn_xla", "cudnn", "tokamax", "xla_sdpa", "xla")
ROW_NAMES = tuple(r for r in ROWS if r != "proj+<core>") + tuple(
    "proj+" + r for r in CORE_ROWS if r not in ("xla", "xla_sdpa", "rowshared")
)
STOCK_ROWS = (
    "xla", "xla_subbatch4", "xla_sdpa", "cudnn", "tokamax", "tokamax_glu", "tokamax_glu_T",
    "proj+cudnn", "proj+tokamax",
)
NOT_SERVED = tuple(r for r, d in ROWS.items() if d.get("served") is False)  # Rows that are timed but never selected.
FORWARD_ONLY = tuple(r for r, d in ROWS.items() if d.get("backward") is False) + ("proj+fpf_core", "proj+triattn_xla")
TIER_WORDS = ("fast", "exact", "big")
F32_WORDS = ("tf32", "tf32x3", "ieee")
# Rows whose f32 matmuls use the library default precision (TF32).
DEFAULT_PRECISION_ROWS = ("cd_trimul", "cd_triatt", "cd_transition", "cd_ln", "cd_opm")
SETTING_WORDS = tuple(TABLE["words"]["settings"])
DIRECTIONS = ("fwd", "fwdbwd")
DTYPES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "f32": "f32",
    "fp32": "f32",
    "float32": "f32",
    "fp16": "fp16",
    "float16": "fp16",
    "f16": "fp16",
}
LINES = tuple(k for k in TABLE["lines"] if k != "rule")
PAD_HEAD_DIM_TO = 16
LEVERS_OFF_ENV = "MODEL_OPT_LEVERS_OFF"
LEVERS_OFF_ALL = "pallas"
CC_ENV = "OPT_CORE_PALLAS_CC"

# Values of `Refusal.kind`.
UNKNOWN_WORD = "unknown_word"
UNKNOWN_OP = "unknown_op"
NO_BACKWARD = "no_backward"
CUDNN_SHARED_BIAS_GRAD = "cudnn_shared_bias_grad"
F32_ON_SM80 = "f32_on_sm80"
LAUNCH_FAILS_SM80 = "launch_fails_sm80"
LAUNCH_FAILS = "launch_fails"
COMPILE_HANG = "compile_hang"
HEAD_DIM_NOT_POW2 = "head_dim_not_pow2"
HEAD_DIM_LT_16 = "head_dim_lt_16"
BIAS_PER_WINDOW = "bias_per_window"
WRONG_GRADIENT = "wrong_gradient"
C_NOT_SERVED = "c_not_served"
CHANNELS_NOT_POW2 = "channels_not_pow2"
N_NOT_TILE_MULTIPLE = "n_not_tile_multiple"
NEEDS_TOKAMAX = "needs_tokamax"
NEEDS_JAX_FFI = "needs_jax_ffi"
NEEDS_HAIKU = "needs_haiku"
NOT_SERVED_BY_FACE = "not_served_by_face"
LEVERS_OFF = "levers_off"
PRECISION_REQUIRED = "precision_required"
DTYPE_NOT_SERVED = "dtype_not_served"
ROW_ERROR = "row_error"
REFUSAL_KINDS = (
    UNKNOWN_WORD, UNKNOWN_OP, NO_BACKWARD, CUDNN_SHARED_BIAS_GRAD, F32_ON_SM80, LAUNCH_FAILS_SM80, LAUNCH_FAILS,
    COMPILE_HANG, HEAD_DIM_NOT_POW2, HEAD_DIM_LT_16, BIAS_PER_WINDOW, C_NOT_SERVED, CHANNELS_NOT_POW2,
    N_NOT_TILE_MULTIPLE, NEEDS_TOKAMAX, NEEDS_JAX_FFI, NEEDS_HAIKU, NOT_SERVED_BY_FACE, LEVERS_OFF, PRECISION_REQUIRED,
    DTYPE_NOT_SERVED, ROW_ERROR,
)


class Refusal(RuntimeError):
    """Raised when a row cannot handle a call.

    `fallback` names the row to use instead.
    """

    def __init__(self, message: str, *, kind: str, row: Optional[str] = None, fallback: Optional[str] = None):
        super().__init__(message)
        self.kind, self.row, self.fallback = kind, row, fallback


class Selection(object):
    """Result of `select()`: the chosen row, its launch config and fallback candidates."""

    __slots__ = (
        "row", "arm", "config", "input_precision", "candidates", "cell_key", "cell", "cls", "x_stock", "word", "note",
        "pad_head_dim_to", "op", "family", "direction", "jax_line", "cc", "dtype",
    )

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))
        if self.config is None:
            self.config = {}
        if self.candidates is None:
            self.candidates = [self.arm or self.row]

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__ if k != "cell"}

    def __repr__(self):
        return "Selection(%s)" % ", ".join(
            "%s=%r" % (k, getattr(self, k))
            for k in ("row", "arm", "config", "input_precision", "cell_key", "cls", "x_stock", "word", "note")
            if getattr(self, k) not in (None, {}, "")
        )


def levers_off(env: Optional[Dict[str, str]] = None) -> List[str]:
    """Return the rows disabled by MODEL_OPT_LEVERS_OFF ('pallas' or 'pallas:<row>')."""
    env = os.environ if env is None else env
    words = [w.strip() for w in re.split(r"[,\s;]+", env.get(LEVERS_OFF_ENV, "") or "") if w.strip()]
    off: List[str] = []
    for w in words:
        if w == LEVERS_OFF_ALL:
            off.extend(r for r in ROW_NAMES if r not in STOCK_ROWS)
        elif w.startswith(LEVERS_OFF_ALL + ":"):
            off.append(w.split(":", 1)[1])
    return sorted(set(off))


def jax_line_of(version: Optional[str]) -> Optional[str]:
    """Return 'major.minor' from a jax version string."""
    if version is None:
        return None
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version))
    if not m:
        raise ValueError("invalid jax version %r, expected 'major.minor[.patch]'" % (version,))
    return "%s.%s" % (m.group(1), m.group(2))


def cc_of(cc: Any) -> str:
    """Normalize a compute capability such as (9, 0) or 'sm_90' to '9.0'."""
    if isinstance(cc, (tuple, list)):
        return "%d.%d" % (int(cc[0]), int(cc[1]))
    s = str(cc).strip()
    m = re.match(r"^sm_?(\d+)(\d)$", s)
    if m:
        return "%s.%s" % (m.group(1), m.group(2))
    m = re.match(r"^(\d+)\.(\d+)$", s) or re.match(r"^(\d+)(?:\.(\d+))?$", s)
    if not m:
        raise ValueError("invalid compute capability %r, expected '9.0', (9, 0) or 'sm_90'" % (cc,))
    return "%s.%s" % (m.group(1), m.group(2) or "0")


def dtype_word(dtype: Any) -> str:
    s = getattr(dtype, "name", None) or str(dtype)
    s = s.replace("jnp.", "").replace("<class '", "").replace("'>", "").split(".")[-1].strip().lower()
    if s not in DTYPES:
        raise Refusal(
            "dtype %r not supported: expected bf16 or f32 (fp16 only with pallas_attn or the original XLA kernels)"
            % (dtype,),
            kind=DTYPE_NOT_SERVED,
            row=None,
            fallback="xla",
        )
    return DTYPES[s]


def parse_arm(arm: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Parse a variant name of the form '<row>[:<precision>][@<setting>]'."""
    m = re.match(r"^([A-Za-z0-9_+<>]+)(?::([a-z0-9]+))?(?:@([a-z0-9_]+))?$", arm)
    if not m:
        raise Refusal(
            "invalid kernel option %r, expected '<kernel>[:<precision>][@<setting>]'" % (arm,), kind=UNKNOWN_WORD
        )
    row, ip, st = m.group(1), m.group(2), m.group(3)
    base = row.split("+", 1)[1] if row.startswith("proj+") else row
    setting = None
    if st is not None:
        setting = "%s@%s" % (base, st)
        if setting not in SETTING_WORDS:
            raise Refusal(
                "unknown setting %r, expected one of: %s" % (setting, ", ".join(SETTING_WORDS)),
                kind=UNKNOWN_WORD,
                row=row,
            )
    if ip is not None and ip not in F32_WORDS:
        raise Refusal(
            "invalid operand precision %r, expected one of %s" % (ip, ", ".join(F32_WORDS)), kind=UNKNOWN_WORD, row=row
        )
    return row, ip, setting


def setting_config(setting: Optional[str]) -> Dict[str, Any]:
    return dict(TABLE["words"]["settings"][setting]["config"]) if setting else {}


def row_info(row: str) -> Dict[str, Any]:
    if row.startswith("proj+"):
        core = row.split("+", 1)[1]
        d = dict(ROWS["proj+<core>"])
        d.update(
            core=core,
            backward=ROWS[core].get("backward") if core in ROWS else None,
            backward_setting=ROWS[core].get("backward_setting") if core in ROWS else None,
        )
        return d
    if row not in ROWS:
        raise Refusal("unknown kernel %r, expected one of %s" % (row, ", ".join(ROW_NAMES)), kind=UNKNOWN_WORD, row=row)
    return ROWS[row]


def has_backward(row: str, setting: Optional[str] = None) -> bool:
    """Return whether the row supports differentiation at this setting."""
    info = row_info(row) if (row in ROWS or row.startswith("proj+")) else {}
    bs = info.get("backward_setting")
    if bs and setting == bs:
        return True
    if row in FORWARD_ONLY:
        return False
    return info.get("backward") is not False


def families(op: str) -> List[str]:
    if op not in OPS:
        raise Refusal("unknown op %r, expected one of %s" % (op, ", ".join(OPS)), kind=UNKNOWN_OP)
    return list(TABLE["families"].get(op, []))


def attn_family_facts(fam: str) -> Dict[str, Any]:
    """Parse an attention family name such as 'msarow_s512_h8_d32'."""
    m = re.match(r"^(.*)_h(\d+)_d(\d+)$", fam)
    if not m:
        raise Refusal(
            "invalid attention family %r, expected '<kind>[_s<n_seq>]_h<heads>_d<head_dim>'" % (fam,), kind=UNKNOWN_WORD
        )
    kind, h, d = m.group(1), int(m.group(2)), int(m.group(3))
    n_seq = None
    ms = re.match(r"^(.*)_s(\d+)(slab\d+)?$", kind)
    if ms:
        kind, n_seq = ms.group(1) + (("_" + ms.group(3)) if ms.group(3) else ""), int(ms.group(2))
    return {"kind": kind, "n_seq": n_seq, "heads": h, "head_dim": d}


def family(op: str, fam: Optional[str] = None, **shape) -> str:
    """Build a shape family name for `op` from shape parameters."""
    fams = families(op)
    if fam is not None and not shape:
        if fam in fams:
            return fam
        if op != "attn":
            return fam
        shape = attn_family_facts(fam)
    if op == "attn":
        kind, h, d, s = shape.get("kind"), int(shape["heads"]), int(shape["head_dim"]), shape.get("n_seq")
        if s is None:
            return "%s_h%d_d%d" % (kind, h, d)
        cands = []
        for f in fams:
            fx = attn_family_facts(f)
            if fx["kind"] == kind and fx["heads"] == h and fx["head_dim"] == d and fx["n_seq"] is not None:
                cands.append(fx["n_seq"])
        if not cands:
            return "%s_s%d_h%d_d%d" % (kind, int(s), h, d)
        at_or_above = sorted(x for x in cands if x >= int(s))
        pick = at_or_above[0] if at_or_above else max(cands)
        base, slab = (kind.split("_slab")[0], kind.split("_slab")[1]) if "_slab" in kind else (kind, None)
        return "%s_s%d%s_h%d_d%d" % (base, pick, ("slab" + slab) if slab else "", h, d)
    if op == "triattn":
        return "%s_%s_c%d_h%d_d%d_%s" % (
            shape["form"],
            shape["unit"],
            int(shape["c"]),
            int(shape["heads"]),
            int(shape["head_dim"]),
            shape["orientation"],
        )
    if op == "trimul":
        eq = {"ikc,jkc->ijc": "outgoing", "kjc,kic->ijc": "incoming"}.get(shape["equation"], shape["equation"])
        return "%s_%s_c%d_ch%d_%s" % (shape["form"], shape["unit"], int(shape["c"]), int(shape["c_hidden"]), eq)
    if op == "transition":
        return "%s_%s_c%d_x%d" % (shape["form"], shape["activation"], int(shape["c"]), int(shape["factor"]))
    if op == "ln":
        w = "%s_c%d" % (shape["unit"], int(shape["c"]))
        if shape.get("n_seq"):
            w += "_s%d" % int(shape["n_seq"])
        if shape.get("t"):
            w += "_t%d" % int(shape["t"])
        return w
    if op == "opm":
        return "%s_opm_cm%d_c%d_f%d_S%d" % (
            shape["form"],
            int(shape["c_m"]),
            int(shape["c"]),
            int(shape["f"]),
            int(shape["n_seq"]),
        )
    if op == "glut":
        return "%s_trimul_glu_c%d_out%d" % (shape.get("form", "af3"), int(shape["c"]), int(shape["out"]))
    raise Refusal("op %r" % (op,), kind=UNKNOWN_OP)


def sizes(
    jax_line: str, cc: str, dtype: str, op: str, fam: str, direction: str = "fwd", measured_only: bool = False
) -> List[int]:
    pre = "%s|%s|%s|%s|%s|N<=" % (jax_line, cc, dtype, op, fam)
    out = []
    for k, c in CELLS.items():
        if k.startswith(pre) and k.endswith("|" + direction) and (c.get("measured") or not measured_only):
            out.append(int(k[len(pre) :].split("|")[0]))
    return sorted(out)


def cell_for(
    jax_line: Any, cc: Any, dtype: Any, op: str, fam: str, n_tokens: int, direction: str = "fwd"
) -> Tuple[Optional[str], Optional[Dict[str, Any]], str]:
    """Return (key, entry, note) for the smallest timed size >= n_tokens, else the largest."""
    line = (
        jax_line_of(jax_line)
        if jax_line is not None and re.match(r"^\d+\.\d+\.", str(jax_line))
        else (str(jax_line) if jax_line is not None else None)
    )
    ccw, dt = cc_of(cc), dtype_word(dtype)
    if op not in OPS:
        raise Refusal("unknown op %r, expected one of %s" % (op, ", ".join(OPS)), kind=UNKNOWN_OP)
    if direction not in DIRECTIONS:
        raise ValueError("invalid direction %r, expected one of %s" % (direction, DIRECTIONS))
    if line not in LINES:
        return None, None, "jax line %r has no tuned configuration (tuned versions: %s)" % (line, ", ".join(LINES))
    ns = sizes(line, ccw, dt, op, fam, direction, measured_only=True)
    if not ns:
        alln = sizes(line, ccw, dt, op, fam, direction)
        why = "no tuned configuration for %s|%s|%s|%s|%s|%s" % (line, ccw, dt, op, fam, direction)
        if alln:
            k = "%s|%s|%s|%s|%s|N<=%d|%s" % (line, ccw, dt, op, fam, alln[-1], direction)
            um = CELLS[k].get("unmeasured") or {}
            why += " (not measured: %s)" % ("; ".join(sorted(set(um.values()))) or "no reason recorded")
        return None, None, why
    at_or_above = [n for n in ns if n >= int(n_tokens)]
    n = at_or_above[0] if at_or_above else ns[-1]
    note = (
        "" if at_or_above else "above the largest tuned size (%d), using the configuration for N<=%d" % (ns[-1], ns[-1])
    )
    key = "%s|%s|%s|%s|%s|N<=%d|%s" % (line, ccw, dt, op, fam, n, direction)
    return key, CELLS[key], note


def bridge_cell(jax_line: str, cc: str, dtype: str, fam: str) -> Optional[Dict[str, Any]]:
    """Return this family's timings for the XLA-FFI bridge (the `triattn_xla` row), or None."""
    try:
        fx = attn_family_facts(fam)
    except Refusal:
        return None
    if fx["kind"] not in ("tri", "tmpl"):
        return None
    return BRIDGE["cells"].get("%s|%s|%s|D%d|H%d" % (jax_line, cc, dtype, fx["head_dim"], fx["heads"]))


def _family_head_dim(op: str, fam: str) -> Optional[int]:
    m = re.search(r"_d(\d+)(?:_|$)", fam)
    return int(m.group(1)) if (m and op in ("attn", "triattn")) else None


def _family_c(fam: str) -> Optional[int]:
    m = re.search(r"(?:^|_)c(\d+)(?:_|$)", fam)
    return int(m.group(1)) if m else None


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


PALLAS_ATTENTION_ROWS = ("pallas_attn", "cd_triatt", "rowshared", "fpf_core", "fpf_block", "triattn_xla")


def static_refusal(
    row: str,
    *,
    op: str,
    fam: str,
    cc: str,
    dtype: str,
    direction: str,
    jax_line: Optional[str],
    cell: Optional[Dict[str, Any]],
    arm: str,
    key_masked: bool = True,
) -> Optional[Refusal]:
    base = row.split("+", 1)[1] if row.startswith("proj+") else row
    if row in levers_off() or base in levers_off():
        return Refusal(
            "%s: disabled by %s" % (row, LEVERS_OFF_ENV), kind=LEVERS_OFF, row=row, fallback=_fallback(row, direction)
        )
    if base in NOT_SERVED:
        return Refusal("%s: not supported by this dispatcher" % row, kind=NOT_SERVED_BY_FACE, row=row, fallback="xla")
    if direction == "fwdbwd" and not has_backward(row, parse_arm(arm)[2] if arm else None):
        return Refusal(
            "%s: forward only, cannot be differentiated. Kernels with a backward pass for this op: %s"
            % (row, ", ".join(r for r in _rows_for(op) if has_backward(r))),
            kind=NO_BACKWARD,
            row=row,
            fallback=_fallback(row, direction),
        )
    if (
        direction == "fwdbwd"
        and base == "mlp_transition"
        and dtype == "bf16"
        and "bwd_reference" in str(parse_arm(arm)[2] or "")
        and jax_line_of(jax_line) == "0.6"
    ):
        return Refusal(
            "mlp_transition@bwd_reference: the bf16 backward pass on jax 0.6 gives inaccurate gradients and is not "
            "supported. Differentiable bf16 kernels on jax 0.6: cd_transition, xla",
            kind=WRONG_GRADIENT,
            row=row,
            fallback="cd_transition" if activation_of(fam) == "relu" else "xla",
        )
    if base == "cd_transition" and dtype != "bf16":
        return Refusal(
            "cd_transition: requires bf16 activations. For f32, use mlp_transition with a precision option or the "
            "original XLA implementation",
            kind=DTYPE_NOT_SERVED,
            row=row,
            fallback="xla",
        )
    if direction == "fwdbwd" and (base == "cudnn" or arm.endswith("@cudnn")) and key_masked:
        return Refusal(
            "%s: differentiated calls with a key mask are not supported" % row,
            kind=CUDNN_SHARED_BIAS_GRAD,
            row=row,
            fallback=_fallback(row, direction),
        )
    hd = _family_head_dim(op, fam)
    if (
        hd is not None
        and base in PALLAS_ATTENTION_ROWS + ("cudnn", "tokamax")
        and "atom_win" in fam
        and base != "tokamax"
    ):
        return Refusal(
            "%s: per-window pair bias ([B,H,Sq,Sk]) is not supported, only a bias shared over the batch" % row,
            kind=BIAS_PER_WINDOW,
            row=row,
            fallback="tokamax" if jax_line == "0.10" else "xla_sdpa",
        )
    if hd is not None and base in PALLAS_ATTENTION_ROWS and not _is_pow2(hd):
        return Refusal(
            "%s: head_dim must be a power of two, got %d. Supported kernels: xla_sdpa, tokamax, xla" % (row, hd),
            kind=HEAD_DIM_NOT_POW2,
            row=row,
            fallback="xla_sdpa",
        )
    if base == "cudnn" and dtype == "f32":
        return Refusal(
            "cudnn: fused attention supports only fp16 and bf16", kind=DTYPE_NOT_SERVED, row=row, fallback="xla_sdpa"
        )
    if base == "fpf_core" and dtype == "f32":
        return Refusal("fpf_core: bf16 only", kind=DTYPE_NOT_SERVED, row=row, fallback="pallas_attn")
    if (
        base == "cd_trimul"
        and dtype == "f32"
        and cc.split(".")[0] == "8"
        and (_family_c_hidden(fam) or 128) >= 128
        and direction == "fwdbwd"
        and jax_line_of(jax_line) == "0.5"
    ):
        return Refusal(
            "cd_trimul: f32 backward pass with c_hidden >= 128 fails to launch on compute capability %s with jax 0.5 "
            "(not enough shared memory)" % cc,
            kind=LAUNCH_FAILS_SM80,
            row=row,
            fallback="fpf_trimul_xlabwd:tf32",
        )
    c = _family_c(fam)
    if (
        op == "transition"
        and base in ("fpf_transition", "mlp_transition", "cd_transition")
        and c is not None
        and (c > 256 or not _is_pow2(c))
    ):
        return Refusal(
            "%s: channel width c must be a power of two <= 256, got %d" % (row, c),
            kind=C_NOT_SERVED,
            row=row,
            fallback="xla",
        )
    if op == "transition" and base == "fpf_transition" and "relu" in fam:
        return Refusal(
            "fpf_transition: supports only swiglu. For relu, use mlp_transition or cd_transition",
            kind=C_NOT_SERVED,
            row=row,
            fallback="mlp_transition",
        )
    if op == "transition" and base == "cd_transition" and "swiglu" in fam:
        return Refusal(
            "cd_transition: supports only relu. For swiglu, use fpf_transition or mlp_transition",
            kind=C_NOT_SERVED,
            row=row,
            fallback="mlp_transition",
        )
    if op == "ln" and base == "cd_ln" and c is not None and not (_is_pow2(c) and 32 <= c <= 1024):
        return Refusal(
            "cd_ln: channels must be a power of two between 32 and 1024, got %d" % c,
            kind=CHANNELS_NOT_POW2,
            row=row,
            fallback="xla",
        )
    if cell is not None:
        why = (cell.get("refused") or {}).get(arm)
        if why:
            kind = why.split(":", 1)[0]
            kind = {"launch_fails": LAUNCH_FAILS, "compile_hang": COMPILE_HANG, "head_dim_lt_16": HEAD_DIM_LT_16}.get(
                kind, kind if kind in REFUSAL_KINDS else ROW_ERROR
            )
            if kind == HEAD_DIM_LT_16 and base in ("rowshared", "pallas_attn", "cd_triatt"):
                return None  # Handled by zero-padding head_dim to 16.
            return Refusal(
                "%s: unavailable ('%s' in tuned configuration %s|...|%s)" % (row, why, cell.get("stack"), fam),
                kind=kind,
                row=row,
                fallback=_fallback(row, direction, cell),
            )
    return None


def _rows_for(op: str) -> List[str]:
    out = []
    for r, d in ROWS.items():
        if r == "proj+<core>":
            continue
        ops = d.get("ops", [])
        if any(o.split(" ")[0] == op for o in ops):
            out.append(r)
    if op == "triattn":
        out += ["proj+" + r for r in CORE_ROWS if r not in ("xla", "xla_sdpa", "rowshared")]
    return out


def _fallback(row: str, direction: str, cell: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Return the fastest usable alternative in `cell`, else the row's declared fallback."""
    if cell is not None:
        for a in cell.get("fast_order", []):
            r = parse_arm(a)[0]
            if r != row and (direction == "fwd" or has_backward(r)) and r not in NOT_SERVED:
                return a
    seen, r = set(), row
    while True:
        fb = row_info(r).get("fallback") if (r in ROWS or r.startswith("proj+")) else None
        if fb is None or fb in seen:
            return "xla"
        if direction == "fwd" or has_backward(fb):
            return fb
        seen.add(fb)
        r = fb


def select(
    jax_line: Any,
    cc: Any,
    dtype: Any,
    op: str,
    fam: str,
    n_tokens: int,
    direction: str = "fwd",
    *,
    word: str,
    prefer: Optional[Sequence[str]] = None,
    key_masked: bool = True,
) -> Selection:
    """Choose the implementation for a call and record the decision in cell_census."""
    try:
        sel = _select(
            jax_line, cc, dtype, op, fam, n_tokens, direction, word=word, prefer=prefer, key_masked=key_masked
        )
    except Refusal as e:
        _census(jax_line, cc, dtype, op, fam, n_tokens, direction, word, None, e)
        raise
    _census(jax_line, cc, dtype, op, fam, n_tokens, direction, word, sel, None)
    return sel


_CENSUS_KEYS: Dict[tuple, Dict[str, Any]] = {}  # Statistics keys recorded by select(), for reuse by census_stepaside().


def _census(jax_line, cc, dtype, op, fam, n_tokens, direction, word, sel, refusal) -> None:
    """Classify a selection result and record it in `cell_census`."""
    try:
        if sel is not None:
            line, ccw, dt, ckey, famw = sel.jax_line, sel.cc, sel.dtype, sel.cell_key, sel.family
        else:
            line = (
                None
                if jax_line is None
                else (jax_line_of(jax_line) if re.match(r"^\d+\.\d+\.", str(jax_line) + ".") else str(jax_line))
            )
            ccw, dt, ckey, famw = cc_of(cc if cc is not None else os.environ.get(CC_ENV, "9.0")), str(dtype), None, fam
        inside = False
        if ckey:
            try:
                inside = int(n_tokens) <= int(str(ckey).split("|")[5][3:])
            except (IndexError, ValueError):
                inside = False
        key = dict(
            cc=ccw,
            stack="jax%s" % (line if line is not None else "-"),
            dtype=dt,
            shape="%s:%s" % (op, famw),
            bucket=_CENSUS.bucket_word(n_tokens, ckey, inside),
            form=direction,
            word=word,
        )
        if refusal is not None:
            _CENSUS.record(
                "pallas",
                key,
                "named_fallback",
                "caller:%s" % (refusal.fallback or "xla"),
                cell_id=ckey,
                refused="%s:%s" % (refusal.row or word, refusal.kind),
                note="raised",
            )
            return
        if len(_CENSUS_KEYS) < 4096:
            _CENSUS_KEYS[(ckey, word, sel.arm)] = key
        if word not in TIER_WORDS and word not in F32_WORDS:
            _CENSUS.record(
                "pallas", key, "opt_in", sel.arm, cell_id=ckey, note="" if ckey else "outside_every_measured_cell"
            )
        elif ckey is None or not (sel.cell or {}).get("measured"):
            if sel.row != "xla" and "bridge cells" in str(sel.note):
                _CENSUS.record(
                    "pallas",
                    key,
                    "cell_hit",
                    sel.arm,
                    cell_id="bridge:%s|%s|%s|%s" % (line, ccw, dt, famw),
                    note="bridge_cells",
                )
            else:
                _CENSUS.record("pallas", key, "inherited", sel.arm, cell_id=None, note="family:none(%s)" % sel.note)
        elif INHERITED_CC_TOKEN in str(sel.note):
            _CENSUS.record(
                "pallas",
                key,
                "inherited",
                sel.arm,
                cell_id=ckey,
                note="%s(from %s)" % (INHERITED_CC_TOKEN, str(ckey).split("|")[1] if ckey else "-"),
            )
        elif not inside:
            _CENSUS.record("pallas", key, "inherited", sel.arm, cell_id=ckey, note="beyond_measured")
        elif sel.row in STOCK_ROWS or sel.arm == "xla":
            _CENSUS.record(
                "pallas", key, "stock", sel.arm, cell_id=ckey, note=sel.note if "prefer=" in str(sel.note) else ""
            )
        else:
            _CENSUS.record("pallas", key, "cell_hit", sel.arm, cell_id=ckey)
    except Exception:  # Errors in recording statistics must never break selection.
        return


def census_stepaside(
    sel: Selection, served_arm: str, refused_row: Optional[str], refused_kind: Optional[str], passed: Sequence[str] = ()
) -> None:
    """Record a fallback to `served_arm` after earlier candidates were rejected."""
    try:
        key = _CENSUS_KEYS.get((sel.cell_key, sel.word, sel.arm))
        if key is None:
            key = dict(
                cc=sel.cc,
                stack="jax%s" % (sel.jax_line if sel.jax_line is not None else "-"),
                dtype=sel.dtype,
                shape="%s:%s" % (sel.op, sel.family),
                bucket=_CENSUS.bucket_word(None, sel.cell_key, True),
                form=sel.direction,
                word=sel.word,
            )
        _CENSUS.record(
            "pallas",
            key,
            "named_fallback",
            served_arm,
            cell_id=sel.cell_key,
            refused="%s:%s" % (refused_row or "-", refused_kind or "-"),
            note="stepaside(%s)" % "+".join(str(a) for a in passed),
        )
    except Exception:  # Errors in recording statistics must never break a call.
        return


def _select(
    jax_line: Any,
    cc: Any,
    dtype: Any,
    op: str,
    fam: str,
    n_tokens: int,
    direction: str = "fwd",
    *,
    word: str,
    prefer: Optional[Sequence[str]] = None,
    key_masked: bool = True,
) -> Selection:
    if op not in OPS:
        raise Refusal("unknown op %r, expected one of %s" % (op, ", ".join(OPS)), kind=UNKNOWN_OP)
    if direction not in DIRECTIONS:
        raise ValueError("invalid direction %r, expected one of %s" % (direction, DIRECTIONS))
    line = (
        None
        if jax_line is None
        else (jax_line_of(jax_line) if re.match(r"^\d+\.\d+\.", str(jax_line) + ".") else str(jax_line))
    )
    line = jax_line_of(line) if line is not None else None
    ccw = cc_of(cc if cc is not None else os.environ.get(CC_ENV, "9.0"))
    dt = dtype_word(dtype)
    fam = family(op, fam)
    # Borrow missing timings from the nearest compatible GPU architecture.
    cc_src = None
    if line is not None:
        key, cell, size_note = cell_for(line, ccw, dt, op, fam, n_tokens, direction)
        if cell is None or not cell.get("measured"):
            for col in inherit_columns(ccw):
                k2, c2, n2 = cell_for(line, col, dt, op, fam, n_tokens, direction)
                if c2 is not None and c2.get("measured"):
                    key, cell, size_note, cc_src = k2, c2, n2, col
                    break
    else:
        key, cell, size_note = None, None, "no jax version given"
    ccl = cc_src or ccw
    if cc_src is not None:
        partial = ccw in measured_ccs()
        size_note = (
            (size_note + "; " if size_note else "")
            + "%s(from %s)%s: no tuned configuration for compute capability %s. Fast and big modes use kernels "
            "tuned for %s, exact mode uses the original XLA implementation"
            % (INHERITED_CC_TOKEN, cc_src, " partial_cc" if partial else "", ccw, cc_src)
        )
    common = dict(
        op=op, family=fam, direction=direction, jax_line=line, cc=ccw, dtype=dt, cell_key=key, cell=cell, word=word
    )
    hd = _family_head_dim(op, fam)

    def finish(arm: str, candidates: List[str], note: str) -> Selection:
        row, ip, setting = parse_arm(arm)
        cfg = setting_config(setting)
        cfg.update(_tuned_config(row, line, ccl, dt, op, fam, arm))
        if setting is None and (word in TIER_WORDS or word in F32_WORDS):
            # When the row is chosen automatically, also pick a tuned launch setting.
            tw = tuned_for(row, line, ccl, op, dt, fam)
            if tw:
                cfg.update(TUNED[tw]["config"])
                note = (note + "; " if note else "") + "tuned: %s (%s)" % (
                    tw,
                    TUNED[tw].get("measured", {}).get("%s|%s" % (line, ccw), ""),
                )
        pad = (
            PAD_HEAD_DIM_TO
            if (hd is not None and hd < PAD_HEAD_DIM_TO and row.split("+")[-1] != "xla" and op in ("attn", "triattn"))
            else None
        )
        x = (cell or {}).get("x_stock", {}).get(arm) if cell else None
        cls = (cell or {}).get("cls", {}).get(arm) if cell else None
        return Selection(
            row=row,
            arm=arm,
            config=cfg,
            input_precision=ip,
            candidates=candidates,
            cls=cls,
            x_stock=x,
            note=note,
            pad_head_dim_to=pad,
            **common,
        )

    if word in TIER_WORDS or word in F32_WORDS:
        if word in F32_WORDS and dt != "f32":
            raise Refusal("precision option %r requires f32 activations, got %s" % (word, dt), kind=UNKNOWN_WORD)
        if cell is None or not cell.get("measured"):
            # The XLA-FFI bridge has its own timings, so check those before falling back to XLA.
            brow = _bridge_arm(op, fam, line, ccw, dt, direction) if cc_src is None else None
            if word in ("fast", "big") and brow and (prefer is None or any("triattn_xla" in p for p in prefer)):
                if (
                    static_refusal(
                        parse_arm(brow)[0],
                        op=op,
                        fam=fam,
                        cc=ccw,
                        dtype=dt,
                        direction=direction,
                        jax_line=line,
                        cell=None,
                        arm=brow,
                    )
                    is None
                ):
                    return finish(
                        brow,
                        [brow, "xla"],
                        "no tuned Pallas configuration (%s), using the faster XLA-FFI kernels (bridge cells)"
                        % size_note,
                    )
            return finish(
                "xla", ["xla"], "no tuned configuration (%s), using the original XLA implementation" % size_note
            )
        fl = cell.get("n_floor")  # Some entries name a variant to use when n_tokens is below a threshold.
        if fl and int(n_tokens) < int(fl["below"]) and (fl["arm"] == "xla" or word != "exact"):
            return finish(
                fl["arm"],
                [fl["arm"]] if fl["arm"] == "xla" else [fl["arm"], "xla"],
                "below %d tokens, using %s (%s)" % (int(fl["below"]), fl["arm"], fl.get("source", "")),
            )
        if word == "exact" and cc_src is not None:
            order = ["xla"]  # Bitwise equality may not carry over from another GPU, so use XLA.
        elif word == "exact":
            order = [cell["exact"]] + (["xla"] if cell["exact"] != "xla" else [])
        elif word == "big":
            # `big` skips variants that use noticeably more memory than upstream.
            order = list(cell["fast_order"])
            costly = memory_cost_arms(cell)
            if costly:
                order = [a for a in order if a not in costly] or ["xla"]
                size_note = (
                    size_note + "; " if size_note else ""
                ) + "big mode skips kernels that use more memory: %s" % ", ".join(
                    "%s (+%.0f MiB over the original)" % (a, costly[a]) for a in order[:0] or costly
                )
        else:
            order = list(cell["fast_order"])
            if word in F32_WORDS:
                # Keep the library ops and the variants that run at the requested precision.
                order = [
                    a
                    for a in order
                    if (
                        parse_arm(a)[1] in (word, None)
                        and (
                            parse_arm(a)[1] == word
                            or parse_arm(a)[0] in STOCK_ROWS
                            or a == "xla"
                            or (word == "tf32" and parse_arm(a)[0] in DEFAULT_PRECISION_ROWS)
                        )
                    )
                ] or ["xla"]
        # Put the XLA-FFI bridge first for triangle attention where it was faster.
        # Bridge kernels are prebuilt per architecture, so skip them when using another GPU's timings.
        brow = _bridge_arm(op, fam, line, ccw, dt, direction) if cc_src is None else None
        # The bridge does not materialize the attention matrix, so `big` uses it too.
        if word in ("fast", "big") and brow:
            order = [brow] + order
        if cc_src is not None and word != "exact":
            order = [a for a in order if portable_arm(a)] or ["xla"]
            # Use cuDNN only when no Pallas kernel remains.
            if any(not _library_arm(a) and a != "xla" and parse_arm(a)[0] not in STOCK_ROWS for a in order):
                order = [a for a in order if not _library_arm(a)] or ["xla"]
        cands = []
        for a in order:
            r = parse_arm(a)[0]
            if prefer is not None and r not in prefer and a != "xla":
                continue
            if (
                static_refusal(
                    r, op=op, fam=fam, cc=ccw, dtype=dt, direction=direction, jax_line=line, cell=cell, arm=a
                )
                is not None
            ):
                continue
            cands.append(a)
        if not cands or cands[-1] != "xla":
            cands.append("xla")
        note = size_note
        if prefer is not None and cands[0] == "xla" and cell["fast"] != "xla":
            note = (
                note + "; " if note else ""
            ) + "none of prefer=%s is faster than the original op here (fastest: %s)" % (list(prefer), cell["fast"])
        return finish(cands[0], cands, note)
    # Explicit row name, optionally with precision and setting.
    row, ip, setting = parse_arm(word)
    if row not in ROW_NAMES and not (row.startswith("proj+") and op == "triattn"):
        raise Refusal(
            "unknown option %r. Kernels: %s. Modes: %s. Precisions: %s. Settings: %s"
            % (word, ", ".join(ROW_NAMES), ", ".join(TIER_WORDS), ", ".join(F32_WORDS), ", ".join(SETTING_WORDS)),
            kind=UNKNOWN_WORD,
            row=row,
        )
    if row not in _rows_for(op) and not row.startswith("proj+"):
        raise Refusal(
            "kernel %r does not support op %r (supported ops: %s)" % (row, op, ", ".join(row_info(row).get("ops", []))),
            kind=UNKNOWN_WORD,
            row=row,
        )
    ref = static_refusal(
        row,
        op=op,
        fam=fam,
        cc=ccw,
        dtype=dt,
        direction=direction,
        jax_line=line,
        cell=cell,
        arm=word,
        key_masked=key_masked,
    )
    if ref is not None:
        raise ref
    note = size_note if cell is not None else "kernel not tuned for this configuration, used as requested"
    return finish(word, [word], note)


def memory_cost_arms(cell: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Return {variant: extra MiB} for variants that use noticeably more memory than upstream."""
    if not cell or not cell.get("measured"):
        return {}
    pk = cell.get("peak_mib") or {}
    ref = pk.get(cell.get("stock_row", "xla"), pk.get("xla"))
    if ref is None:
        return {}
    thr = max(8.0, 0.02 * float(ref))
    return {
        a: float(pk[a]) - float(ref)
        for a in cell.get("fast_order", [])
        if a in pk and pk[a] is not None and float(pk[a]) - float(ref) > thr
    }


INHERITED_CC_TOKEN = "inherited_cc:unmeasured"
NON_PORTABLE_ROWS = ("native_xla", "triattn_xla")  # Rows whose kernels are prebuilt for specific GPU architectures.
LIBRARY_ROW_MARKS = ("cudnn",)


def measured_ccs() -> List[str]:
    """Return the compute capabilities that the timing table covers."""
    cols = {str(v.get("cc")) for v in TABLE.get("stacks", {}).values() if v.get("cc")}
    cols.update(_cell_columns())
    return sorted(cols, key=_cc_num)


_CELL_COLS: Optional[List[str]] = None


def _cell_columns() -> List[str]:
    global _CELL_COLS
    if _CELL_COLS is None or len(TABLE.get("cells", {})) != getattr(_cell_columns, "_n", -1):
        _CELL_COLS = sorted({k.split("|")[1] for k in TABLE.get("cells", {})}, key=_cc_num)
        _cell_columns._n = len(TABLE.get("cells", {}))
    return _CELL_COLS


def _cc_num(ccw: str) -> float:
    try:
        return float(ccw)
    except ValueError:
        return 0.0


def _arch_compatible(ccw: str, col: str) -> bool:
    """Return whether timings from cc `col` may be used on cc `ccw`.

    Only an older or equal cc of the same family (8.x, or 9 and above) qualifies.
    """
    try:
        M, m = (int(v) for v in str(ccw).split("."))
        Mc, mc = (int(v) for v in str(col).split("."))
    except ValueError:
        return False
    if (Mc, mc) > (M, m):
        return False
    if M >= 9:
        return Mc >= 9
    if M == 8:
        return Mc == 8
    return False


def inherit_columns(ccw: str) -> List[str]:
    """Return other timed compute capabilities compatible with `ccw`, nearest first."""
    cands = [c for c in measured_ccs() if c != ccw and _arch_compatible(ccw, c)]
    return sorted(cands, key=lambda c: (abs(_cc_num(ccw) - _cc_num(c)), -_cc_num(c)))


def inherit_cc(ccw: str) -> Optional[str]:
    cols = inherit_columns(ccw)
    return cols[0] if cols else None


def activation_of(fam: str) -> str:
    """Return 'relu' or 'swiglu' from a transition family name, else ''."""
    m = re.search(r"_(relu|swiglu)_", "_" + str(fam) + "_")
    return m.group(1) if m else ""


def portable_arm(arm: str) -> bool:
    """Return False for variants that use prebuilt per-arch kernels."""
    row = parse_arm(arm)[0]
    parts = row.split("+")
    return not any(pt.startswith(NON_PORTABLE_ROWS) for pt in parts)


def _library_arm(arm: str) -> bool:
    """Return whether the variant uses cuDNN."""
    row, _ip, setting = parse_arm(arm)
    return any(m in row or m in str(setting or "") for m in LIBRARY_ROW_MARKS)


def _bridge_arm(op: str, fam: str, line: Optional[str], cc: str, dt: str, direction: str) -> Optional[str]:
    """Return the XLA-FFI bridge variant to try first, or None."""
    if op not in ("attn", "triattn"):
        return None
    bfam = fam if op == "attn" else _triattn_core_family(fam)
    if not bfam or not re.match(r"^(tri|tmpl)_h\d+_d\d+$", bfam):
        return None
    b = bridge_cell(line, cc, dt, bfam)
    if not b:
        return None
    if direction == "fwd":
        return ("triattn_xla" if op == "attn" else "proj+triattn_xla") if b.get("ahead_of_pallas") else None
    fb = b.get("fwdbwd")
    if fb and fb.get("preferred") and bfam.endswith("_d32"):
        return "triattn_xla@vjp" if op == "attn" else "proj+triattn_xla@vjp"
    return None


def _family_c_hidden(fam: str) -> Optional[int]:
    m = re.search(r"_ch(\d+)_", fam)
    return int(m.group(1)) if m else None


def _triattn_core_family(fam: str) -> Optional[str]:
    """Map a triattn family to its core attention family, e.g. 'tri_h4_d32'."""
    m = re.match(r"^[a-z0-9]+_(pair|tmpl)_c\d+_h(\d+)_d(\d+)_(starting|ending)$", fam)
    if not m:
        return None
    return "%s_h%s_d%s" % ("tri" if m.group(1) == "pair" else "tmpl", m.group(2), m.group(3))


def tuned_for(
    row: str, line: Optional[str], cc: str, op: str, dtype: Optional[str] = None, fam: Optional[str] = None
) -> Optional[str]:
    """Return the row's fastest tuned setting if it clearly beats the default, else None."""
    base = row.split("+", 1)[1] if row.startswith("proj+") else row
    best, best_x = None, 1.03
    for w, ent in TUNED.items():
        if parse_arm(w)[0] != base or op not in ent.get("ops", [op]):
            continue
        if ent.get("dtypes") and dtype is not None and dtype not in ent["dtypes"]:
            continue
        if ent.get("min_c_hidden") and fam is not None and (_family_c_hidden(fam) or 0) < ent["min_c_hidden"]:
            continue
        x = (ent.get("measured") or {}).get("%s|%s" % (line, cc))
        if isinstance(x, (int, float)) and x >= best_x:
            best, best_x = w, x
    return best


def _tuned_config(row: str, line: Optional[str], cc: str, dtype: str, op: str, fam: str, arm: str) -> Dict[str, Any]:
    """Return tuned launch settings named by an '@<setting>' suffix."""
    out: Dict[str, Any] = {}
    _, _, setting = parse_arm(arm)
    if setting and setting in TUNED:
        ent = TUNED[setting]
        ok_cc = ent.get("cc") in (None, cc) or cc in (
            ent.get("cc") if isinstance(ent.get("cc"), list) else [ent.get("cc")]
        )
        if ok_cc:
            out.update(ent.get("config", {}))
    return out


def describe(jax_line: Any, cc: Any, dtype: Any, op: str, fam: str, n_tokens: int, direction: str = "fwd") -> str:
    key, cell, note = cell_for(jax_line, cc, dtype, op, family(op, fam), n_tokens, direction)
    if cell is None:
        return "no tuned configuration: " + note
    lines = [
        "configuration %s  (environment %s; original %s ms%s)"
        % (key, cell["stack"], cell.get("stock_ms"), "; " + note if note else "")
    ]
    for a in cell["fast_order"]:
        lines.append(
            "  %-34s x%-6s %8s ms  %-9s %s"
            % (
                a,
                cell["x_stock"].get(a),
                cell["ms"].get(a),
                cell["cls"].get(a),
                (cell.get("numerics") or {}).get(a, ""),
            )
        )
    slower = [a for a in cell["ms"] if a not in cell["fast_order"]]
    for a in sorted(slower, key=lambda a: -(cell["x_stock"].get(a) or 0)):
        lines.append(
            "  %-34s x%-6s %8s ms  %-9s (slower than the original)"
            % (a, cell["x_stock"].get(a), cell["ms"].get(a), cell["cls"].get(a))
        )
    for a, why in sorted((cell.get("refused") or {}).items()):
        lines.append("  %-34s unavailable: %s" % (a, why))
    lines.append(
        "  fast=%s exact=%s big=%s%s"
        % (cell["fast"], cell["exact"], cell["big"], ("  parity: %s" % cell["parity"]) if cell.get("parity") else "")
    )
    return "\n".join(lines)


def coverage() -> Dict[str, Any]:
    """Summarize table coverage and how often each row is fastest."""
    out: Dict[str, Any] = {
        "cells": len(CELLS),
        "measured": 0,
        "by_line_cc_op": {},
        "fast_winners": {},
        "exact_named": 0,
        "bridge_cells": len(BRIDGE.get("cells", {})),
    }
    for k, c in CELLS.items():
        line, cc, dt, op = k.split("|")[:4]
        g = "%s|%s|%s" % (line, cc, op)
        out["by_line_cc_op"][g] = out["by_line_cc_op"].get(g, 0) + 1
        if c.get("measured"):
            out["measured"] += 1
            r = parse_arm(c["fast"])[0]
            out["fast_winners"][r] = out["fast_winners"].get(r, 0) + 1
            if c["exact"] != "xla":
                out["exact_named"] += 1
    return out


def rows_table() -> List[Dict[str, Any]]:
    return [
        dict(row=r, **{k: v for k, v in d.items() if k in ("cls", "backward", "jax_lines", "cc", "dtypes", "fallback")})
        for r, d in ROWS.items()
    ]
