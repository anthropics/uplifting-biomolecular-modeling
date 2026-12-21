"""Triangle multiplication: choose and run one of several implementations ("rows").

The op takes the pre-LayerNorm pair tensor z [B, N, N, c_z] or [N, N, c_z], an optional 0/1 mask and
the ten weights in `WEIGHT_KEYS`, and computes:
    x = LN_in(z)
    a = mask * sigmoid(x W_ag^T) * (x W_ap^T), and b likewise
    X[i,j] = sum_k a[i,k] b[j,k] (outgoing) or sum_k a[k,i] b[k,j] (incoming)
    update = sigmoid(x W_og^T) * (LN_out(X) W_o^T)
It returns `update`, or `z + update` when `residual=True`.

The rows include these, each followed by its numerics class:
    tx_sm90a        a package of prebuilt sm_90a kernels
                    fast class
    tx_sm90a_exact  the same package's exact assembly (stock-order LayerNorms, unpadded planes)
                    EXACT vs the cuequivariance op
    native          a payload of prebuilt sm_90a and sm_80 CUDA kernels
                    fast class (A: the cuequivariance-rounding class)
    native_exact    the same payload's EXACT variant (reference-order LayerNorms / contraction:
                    bit-identical to the cuequivariance op, bf16 z)
                    EXACT vs the cuequivariance op (vouched per stack)

The of3_form row restates the OpenFold-family module's inference code, with its dtype rules, gate
order and 256-column contraction blocks. af3t_form restates the AF3-family (xfold) module's code,
and torch_math restates upstream's module in torch ops.
"""

import json
import os
import re
import warnings
import weakref
from collections import namedtuple

from ... import cell_census as _CENSUS  # Records row selections for coverage statistics.
from ...gates import on_another_gpu

V4_C64_H128 = (64, 128)  # The only c_hidden != c_z shape that v4 supports.
ROW_NAMES = (
    "v4", "tx_sm90a", "tx_sm90a_exact", "ef2_fused", "esm_v5_fwd",
    "esm_v61", "native", "native_exact", "native:f32in", "esm_v5_fwd:f32in", "esm_shapes", "esm_shapes:f32in",
    "esm_k1ptr", "esm_k1ptr:f32in", "of3_form", "af3t_form", "cueq", "torch_math",
)
TIER_WORDS = ("fast", "exact", "big")
EF2_FUSED_WIDTHS = (128, 256)
V4_C64_TRITON_MIN = (3, 5)  # Minimum Triton for v4 at c_z=64, c_hidden=128.
V4_DESC_TRITON_MIN = (3, 5)  # Minimum Triton for v4's tensor-descriptor launch configs.
V4_DESC_IMPLS = ("tma", "tma2", "desc", "descriptor")  # `impl` values treated as tensor-descriptor kernels.
STOCK_ROWS = ("cueq", "torch_math")
EXACT_ROWS = ("tx_sm90a_exact", "native_exact", "of3_form", "af3t_form")
# Rows that implement a specific model's module, used by `exact` only when `form` is given.
MODULE_EXACT_ROWS = ("of3_form", "af3t_form")
FORMS = {"of3_module": "of3_form", "af3t_module": "af3t_form"}
FORM_OF_ROW = {v: k for k, v in FORMS.items()}
PROVE_SUFFIX = ":prove"


def vouched(n_tokens, rec):
    """Return the record's verified entry that covers `n_tokens`, or None.

    Nothing else is admitted: a proof at one shape never licenses another (cuBLAS / the
    LayerNorm kernels choose code paths per problem shape).
    """
    v = (rec or {}).get("vouched") or {}
    n = int(n_tokens)
    if n in set(int(x) for x in v.get("N", ())):
        return {"N": n, "config": v.get("N_config")}
    cs = v.get("N_class") or []
    if isinstance(cs, dict):
        cs = [cs]
    for c in cs:
        if (
            int(c.get("min", 0)) <= n <= int(c.get("max", -1))
            and n % int(c.get("mod", 1)) == int(c.get("rem", 0))
            and n not in set(int(x) for x in c.get("except", ()))
        ):
            return c
    return None


def _vouch_refusal(form, frow, stock_row, ccw, prec, c_z, c_hidden, n_tokens, dirw, stack, why):
    return Refusal(
        "form_vouch_not_recorded(shape=%s|%s|C%d|H%d|N=%d|%s,stack=%s%s)"
        % (ccw, prec, int(c_z), int(c_hidden), int(n_tokens), dirw, stack, (";" + why) if why else ""),
        frow,
        stock_row,
    )


def form_vouch(
    form,
    cc,
    dtype,
    c_z,
    c_hidden,
    n_tokens,
    direction,
    *,
    stack,
    residency=None,
    backward=False,
    tf32=None,
    has_cueq=None,
):
    """Return (key, entry, record) for the `form_cells` entry verified for this call.

    Raises `Refusal` with fallback `cueq` or `torch_math` if no entry is verified.
    """
    frow = FORMS[form]
    stock_row = "torch_math" if (has_cueq is False or int(c_hidden) != int(c_z)) else "cueq"
    ccw, prec, dirw = cc_word(cc), precision_word(dtype, residency, tf32), direction_word(direction)
    fam = form_family(ccw, prec, int(c_z), int(c_hidden), dirw, "fwdbwd" if backward else "fwd", form)
    for sz in sorted(sz for sz in fam if sz >= int(n_tokens)):
        fcell = table()["form_cells"][fam[sz]]
        rec = (fcell.get("stacks") or {}).get(stack) if stack else None
        ent = vouched(n_tokens, rec) if rec is not None else None
        if ent is not None:
            rec = dict(rec)
            rec["vouch_entry"] = ent
            return fam[sz], fcell, rec
    if not fam:
        why = "no %s configuration measured for this precision, width and direction" % form
    elif not stack or not any(stack in (table()["form_cells"][k].get("stacks") or {}) for k in fam.values()):
        why = "environment not verified, verified environments: %s" % ",".join(
            sorted({st for k in fam.values() for st in (table()["form_cells"][k].get("stacks") or {})})
        )
    elif int(n_tokens) > max(fam):
        why = "N>%d: larger than the largest verified size in this environment" % max(fam)
    else:
        why = "N not verified in this environment"
    raise _vouch_refusal(form, frow, stock_row, ccw, prec, c_z, c_hidden, n_tokens, dirw, stack, why)


OF3_FORM_DTYPES = ("bf16", "f32z_bf16", "fp32", "tf32")
BACKWARD_ROWS = ("ef2_fused", "cueq", "torch_math")
NEEDS_ESM_IMAGE = ("ef2_fused",)  # Rows that need `transformers.models.esmfold2`.
ESM_V5_C = (64, 128, 256)
ESM_V5_N_MIN = 16  # Minimum token count for esm_v5_fwd.
ESM_V5_TRITON_MIN = (3, 6)  # Needs tl.make_tensor_descriptor and triton.set_allocator.
ESM_V61_C = (256,)
ESM_V61_CC = "9.0"  # esm_v61 uses a prebuilt sm_90a cubin.
NATIVE_ROWS = ("native", "native_exact", "native:f32in")  # Rows implemented by the prebuilt trimul_native package.
NATIVE_WDICT_KEY = "_native_weights"  # Cache key for the weights dict passed to trimul_native.
NATIVE_OUT_CAST = "native_out_cast"
PRECISIONS = ("bf16", "f32z_bf16", "fp32", "tf32")
WEIGHT_KEYS = ("ln_in_w", "ln_in_b", "w_ag", "w_ap", "w_bg", "w_bp", "ln_out_w", "ln_out_b", "w_o", "w_og")
# Optional projection biases, accepted only by v4 and torch_math.
BIAS_KEYS = ("b_ag", "b_ap", "b_bg", "b_bp", "b_o", "b_og")


def _tx_prebuilt_keys():
    """Return the ABI keys that have a prebuilt tx_sm90a binary."""
    try:
        with open(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "tx_sm90a", "prebuilt", "manifest.json")
        ) as fh:
            return tuple(sorted(json.load(fh).get("binaries", {})))
    except (OSError, ValueError):
        return ()


TX_PREBUILT_ABIS = _tx_prebuilt_keys()
CELLS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TRIMUL_CELLS.json")

Selection = namedtuple(
    "Selection", "row word cell size_measured stack cls exact_vs backward capture_safe x_stock fallback reason config"
)


class Refusal(Exception):
    """Raised when a row cannot handle a call.

    `fallback` names an alternative row. The caller decides whether to use it.
    """

    def __init__(self, kind, row=None, fallback=None):
        Exception.__init__(
            self,
            "%s%s%s" % (kind, (" [row %s]" % row) if row else "", (" (fallback: %s)" % fallback) if fallback else ""),
        )
        self.kind, self.row, self.fallback = kind, row, fallback


_TABLE = {}


def table():
    if "t" not in _TABLE:
        with open(CELLS_PATH, encoding="utf-8") as fh:
            _TABLE["t"] = json.load(fh)
    return _TABLE["t"]


def cc_word(cc):
    """Convert a compute capability to its table form, e.g. '9.0'."""
    if isinstance(cc, (tuple, list)):
        return "%d.%d" % (int(cc[0]), int(cc[1]))
    s = str(cc)
    if s.isdigit() and len(s) >= 2:
        return "%s.%s" % (s[:-1], s[-1])
    return "%.1f" % float(s)


def precision_word(dtype, residency=None, tf32=None):
    """Return the table's precision name for a dtype, z's storage dtype and TF32 state."""
    s = str(dtype).replace("torch.", "").lower()
    s = {"bfloat16": "bf16", "half": "fp16", "float16": "fp16", "float32": "fp32", "float": "fp32", "f32": "fp32"}.get(
        s, s
    )
    if s in ("bf16", "fp16"):
        r = str(residency or "").replace("torch.", "").lower()
        if r in ("fp32", "float32", "f32", "float"):
            return "f32z_bf16" if s == "bf16" else "f32z_fp16"
        return s
    if s == "fp32" and tf32:
        return "tf32"
    return s


def direction_word(direction):
    d = str(direction).lower()
    if d in ("outgoing", "out"):
        return "out"
    if d in ("incoming", "in"):
        return "in"
    if d in ("outin", "block", "both"):
        return "outin"
    raise ValueError("direction must be outgoing or incoming, got %r" % (direction,))


_FAMILIES = {}


def cell_family(cc, prec, c_z, c_hidden, dirw, pas):
    fk = (cc, prec, int(c_z), int(c_hidden), dirw, pas)
    out = _FAMILIES.get(fk)
    if out is None:
        pre = "%s|%s|C%d|H%d|" % (cc, prec, int(c_z), int(c_hidden))
        suf = "|%s|%s" % (dirw, pas)
        out = {}
        for k in table()["cells"]:
            if k.startswith(pre) and k.endswith(suf):
                out[int(k.split("|")[4][3:])] = k
        if out:  # Don't cache empty results, since entries may be added later.
            _FAMILIES[fk] = out
    return out


def cell_key(cc, dtype, c_z, c_hidden, n_tokens, direction="outgoing", *, residency=None, backward=False, tf32=None):
    """Return (key, size_measured, note) for the smallest size bucket >= `n_tokens`.

    Uses the 'outin' entries if this direction has none, and the largest bucket if `n_tokens`
    exceeds them all.
    """
    ccw, prec, dirw = cc_word(cc), precision_word(dtype, residency, tf32), direction_word(direction)
    pas = "fwdbwd" if backward else "fwd"
    fam = cell_family(ccw, prec, c_z, c_hidden, dirw, pas)
    note = ""
    if not fam and dirw != "outin":
        fam = cell_family(ccw, prec, c_z, c_hidden, "outin", pas)
        note = "outin_family" if fam else ""
    if not fam:
        return None, False, "no_cell:%s|%s|C%s|H%s|%s|%s" % (ccw, prec, c_z, c_hidden, dirw, pas)
    n = int(n_tokens)
    ge = sorted(s for s in fam if s >= n)
    if ge:
        return fam[ge[0]], (ge[0] == n), note
    big = max(fam)
    return fam[big], False, (note + ";" if note else "") + "beyond_measured(N<=%d)" % big


BIG_EXCLUDED_ROWS = (
    "esm_v5_fwd",
    "esm_v5_fwd:f32in",
    "esm_v61",
    "esm_shapes",
    "esm_shapes:f32in",
    "esm_k1ptr",
    "esm_k1ptr:f32in",
)
# In `big` mode, callers should skip their reference check above this many tokens to save memory.
WITNESS_BIG_MAX_N = 2048
WITNESS_SKIP_TOKEN = "witness:skipped_big_large_n"  # Reason given when `big` skips the reference check.


def witness_policy(word, n_tokens):
    """Decide whether the caller should check a row's first result against a reference."""
    try:
        n = int(n_tokens)
    except (TypeError, ValueError):
        n = 0
    if str(word or "") == "big" and n > WITNESS_BIG_MAX_N:
        return "skip", WITNESS_SKIP_TOKEN
    return "run", ""


INHERIT_PORTABLE_ROWS = ("v4", "native", "native:f32in")


def measured_ccs():
    return tuple(sorted({k.split("|")[0] for k in table()["cells"]}, key=lambda w: float(w)))


def _has_family(ccw, fam):
    prec, C, H, dirw, pas = fam
    return bool(
        cell_family(ccw, prec, C, H, dirw, pas) or (dirw != "outin" and cell_family(ccw, prec, C, H, "outin", pas))
    )


def inherited_cc(cc, family=None):
    """Return the compute capability whose table entries `cc` should borrow, or None."""
    ccw = cc_word(cc)
    try:
        v = float(ccw)
    except ValueError:
        return None
    ms = [m for m in measured_ccs() if m != ccw and (family is None or _has_family(m, family))]
    if family is None and ccw in measured_ccs():
        return None
    same = [m for m in ms if int(float(m)) == int(v) and float(m) <= v]
    if same:
        return max(same, key=float)
    below = [m for m in ms if float(m) < v]
    if below:
        return max(below, key=float)
    above = [m for m in ms if float(m) > v] if any(float(m) <= v for m in measured_ccs()) else []
    return min(above, key=float) if above else None


_FORM_FAMILIES = {}


def form_family(ccw, prec, c_z, c_hidden, dirw, pas, form):
    """Return {size: key} of matching entries in the table's `form_cells`."""
    k = (ccw, prec, int(c_z), int(c_hidden), dirw, pas, form)
    fam = _FORM_FAMILIES.get(k)
    if fam is None:
        pre, suf = "%s|%s|C%d|H%d|N<=" % (ccw, prec, int(c_z), int(c_hidden)), "|%s|%s+%s" % (dirw, pas, form)
        fam = {}
        for key in table().get("form_cells", {}):
            if key.startswith(pre) and key.endswith(suf):
                try:
                    fam[int(key[len(pre) :].split("|", 1)[0])] = key
                except ValueError:
                    continue
        _FORM_FAMILIES[k] = fam
    return fam


V4_N_MIN_DEFAULT = 101


def v4_n_min(cc, prec, c_z, c_hidden):
    """Return v4's minimum token count for this GPU, precision and widths, from the table."""
    adm = (table().get("rows", {}).get("v4", {}) or {}).get("admits", {}) or {}
    cells = adm.get("n_min_cells") or {}
    v = cells.get("%s|%s|C%d|H%d" % (cc_word(cc), prec, int(c_z), int(c_hidden)))
    try:
        return int(v) if v is not None else int(adm.get("n_min", V4_N_MIN_DEFAULT))
    except (TypeError, ValueError):
        return V4_N_MIN_DEFAULT


def admits(
    row,
    cc,
    dtype,
    c_z,
    c_hidden,
    n_tokens,
    *,
    residency=None,
    backward=False,
    residual=None,
    batch=1,
    abi=None,
    has_cueq=None,
    has_esm_kernels=None,
    tf32=None,
    triton=None,
):
    """Raise `Refusal` if `row` cannot handle a call with these properties.

    Rows check again with the actual tensors when they run.
    """
    if row not in ROW_NAMES:
        raise ValueError("unknown kernel %r, expected one of: %s" % (row, ", ".join(ROW_NAMES)))
    ccw = cc_word(cc)
    prec = precision_word(dtype, residency)
    C, H, N = int(c_z), int(c_hidden), int(n_tokens)
    if backward and row not in BACKWARD_ROWS:
        raise Refusal("no_backward", row, "ef2_fused" if prec == "bf16" else "cueq")
    if row == "v4":
        if float(ccw) < 8.0:
            raise Refusal("cc:%s<8.0" % ccw, row, "cueq")
        if (C, H) == V4_C64_H128:
            if prec != "bf16":
                raise Refusal("dtype:%s!=bf16(c_z=64,c_hidden=128 verified in bf16 only)" % prec, row, "torch_math")
            if triton is not None and _ver(triton) < V4_C64_TRITON_MIN:
                raise Refusal(
                    "triton:%s<3.5(c_z=64,c_hidden=128 requires Triton 3.5 or later)" % triton, row, "torch_math"
                )
        elif C not in (128, 256):
            raise Refusal("c_z:%d" % C, row, "cueq")
        elif H not in (128, 256):
            raise Refusal("d_hidden:%d" % H, row, "cueq")
        elif H != C:
            raise Refusal(
                "c_hidden=%d!=c_z=%d(the only supported shape with c_hidden != c_z is c_z=64, c_hidden=128)" % (H, C),
                row,
                "torch_math",
            )
        floor = v4_n_min(ccw, prec, C, H)
        if N < floor:
            raise Refusal("n<%d:below_n_min" % floor, row, "cueq")
        if prec not in PRECISIONS:
            raise Refusal("dtype:%s" % prec, row, "cueq")
    elif row in ("tx_sm90a", "tx_sm90a_exact"):
        fb = "v4" if row == "tx_sm90a" else "cueq"
        if ccw != "9.0":
            raise Refusal("cc:%s!=9.0(sm_90a binary)" % ccw, row, fb)
        if abi is not None and abi not in TX_PREBUILT_ABIS:
            raise Refusal("no_prebuilt:%s" % abi, row, fb)
        if C != 256 or H != 256:
            raise Refusal("c_z=%d,c_hidden=%d!=256" % (C, H), row, fb)
        if prec != "bf16":
            raise Refusal("dtype:%s!=bf16" % prec, row, fb)
        if N < 101:
            raise Refusal("n<101", row, "cueq")
        if int(batch) != 1:
            raise Refusal("batch>1", row, fb)
    elif row == "ef2_fused":
        if residual is False:
            raise Refusal("needs_residual", row, "cueq")
        if prec != "bf16":
            raise Refusal("dtype:%s!=bf16" % prec, row, "cueq")
        if C % 64 or H != C:
            raise Refusal("c:%d/%d" % (C, H), row, "cueq")
        if C not in EF2_FUSED_WIDTHS:
            raise Refusal("c_z:%d(only 128 and 256 are supported)" % C, row, "cueq")
        if has_esm_kernels is False:
            raise Refusal("import:transformers.models.esmfold2", row, "cueq")
    elif row == "esm_v5_fwd":
        if float(ccw) < 8.0:
            raise Refusal("cc:%s<8.0" % ccw, row, "cueq")
        if prec not in ("bf16", "f32z_bf16"):
            raise Refusal("dtype:%s!=bf16" % prec, row, "v4")
        if H != C:
            raise Refusal(
                "c_hidden=%d!=c_z=%d(the bundled kernels require c_hidden == c_z)" % (H, C), row, "torch_math"
            )
        if C not in ESM_V5_C:
            raise Refusal(
                "c_z:%d(not %s)" % (C, "|".join(str(c) for c in ESM_V5_C)), row, "v4" if C in (128, 256) else "cueq"
            )
        if N < ESM_V5_N_MIN:
            raise Refusal("n<%d" % ESM_V5_N_MIN, row, "cueq")
        if triton is not None and _ver(triton) < ESM_V5_TRITON_MIN:
            raise Refusal("triton:%s<3.6(tl.make_tensor_descriptor)" % triton, row, "v4")
        if int(batch) < 1:
            raise Refusal("batch<1", row, "v4")
    elif row == "esm_v61":
        fb5 = (
            "cueq"
            if float(ccw) < 8.0
            else (
                "esm_v5_fwd"
                if (C in ESM_V5_C and H == C and prec in ("bf16", "f32z_bf16"))
                else ("v4" if C in (128, 256) else "cueq")
            )
        )
        if prec not in ("bf16", "f32z_bf16"):
            raise Refusal("dtype:%s!=bf16" % prec, row, "v4")
        if H != C:
            raise Refusal(
                "c_hidden=%d!=c_z=%d(the bundled kernels require c_hidden == c_z)" % (H, C), row, "torch_math"
            )
        if C not in ESM_V61_C:
            raise Refusal("c_z:%d(not 256)" % C, row, fb5)
        if ccw != ESM_V61_CC:
            raise Refusal("cc:%s!=9.0(sm_90a cubin)" % ccw, row, fb5)
        if N < ESM_V5_N_MIN:
            raise Refusal("n<%d" % ESM_V5_N_MIN, row, "cueq")
        if triton is not None and _ver(triton) < ESM_V5_TRITON_MIN:
            raise Refusal("triton:%s<3.6(tl.make_tensor_descriptor)" % triton, row, "v4")
        if int(batch) < 1:
            raise Refusal("batch<1", row, fb5)
    elif row in NATIVE_ROWS:
        fbn = _native_fallback(row, ccw, prec, C, H)
        if row == "native:f32in":
            if prec not in ("fp32", "tf32"):
                raise Refusal(
                    "dtype:%s(for fp32 or tf32 inputs only, bf16 and autocast inputs use native)" % prec, row, "native"
                )
        elif prec not in ("bf16", "f32z_bf16"):
            raise Refusal(
                "dtype:%s(expected bf16 or f32z_bf16, fp32 and tf32 inputs use native:f32in)" % prec, row, fbn
            )
        from . import native as _NT

        wordn = _NT.admits(
            ccw,
            "bf16",
            C,
            H,
            N,
            "outgoing",
            residency=("fp32" if prec != "bf16" else None),
            residual=bool(residual),
            batch=max(1, int(batch)),
            variant=("exact" if row == "native_exact" else "fast"),
        )
        if wordn is not None:
            raise Refusal(wordn, row, "cueq" if wordn.startswith("shape:n=") else fbn)
    elif row in ("esm_shapes", "esm_shapes:f32in"):
        fbz = "v4" if (C in (128, 256) and H == C) or (C, H) == (64, 128) else "cueq"
        if float(ccw) < 8.0:
            raise Refusal("cc:%s<8.0" % ccw, row, "cueq")
        if row == "esm_shapes" and prec not in ("bf16", "f32z_bf16"):
            raise Refusal(
                "dtype:%s(fp32 | tf32 callers use esm_shapes:f32in)" % prec,
                row,
                "esm_shapes:f32in" if prec in ("fp32", "tf32") else "cueq",
            )
        if row == "esm_shapes:f32in" and prec not in ("fp32", "tf32"):
            raise Refusal(
                "dtype:%s(bf16 callers use esm_shapes)" % prec,
                row,
                "esm_shapes" if prec in ("bf16", "f32z_bf16") else "cueq",
            )
        try:
            S = __import__("opt_core.kernels.trimul_esm_shapes", fromlist=["supported"])
        except ImportError as e:
            raise Refusal(
                "needs:kernels.trimul_esm_shapes(import:%s)" % getattr(e, "name", "?"),
                row,
                fbz if row == "esm_shapes" else "cueq",
            )
        ok, why = S.supported(
            ccw,
            "bf16" if row == "esm_shapes" else "fp32",
            C,
            H,
            N,
            batch=int(batch) if int(batch) >= 1 else 1,
            descriptor_api=(triton is None or _ver(triton) >= ESM_V5_TRITON_MIN),
        )
        if not ok:
            raise Refusal(why, row, fbz if row == "esm_shapes" else "cueq")
    elif row in ("esm_k1ptr", "esm_k1ptr:f32in"):
        from . import esm_k1ptr as _K1P

        r = _K1P.refusal(row, ccw, prec, C, H, N, batch=batch, triton=triton)
        if r is not None:
            raise Refusal(r[0], row, r[1])
    elif row == "esm_v5_fwd:f32in":
        if float(ccw) < 8.0:
            raise Refusal("cc:%s<8.0" % ccw, row, "cueq")
        if prec in ("bf16", "f32z_bf16"):
            raise Refusal(
                "dtype:%s(bf16 inputs use esm_v5_fwd, this kernel is for fp32 inputs)" % prec, row, "esm_v5_fwd"
            )
        if prec not in ("fp32", "tf32"):
            raise Refusal("dtype:%s(not fp32|tf32)" % prec, row, "cueq")
        if H != C:
            raise Refusal(
                "c_hidden=%d!=c_z=%d(the bundled kernels require c_hidden == c_z)" % (H, C), row, "torch_math"
            )
        if C not in ESM_V5_C:
            raise Refusal(
                "c_z:%d(not %s)" % (C, "|".join(str(c) for c in ESM_V5_C)), row, "v4" if C in (128, 256) else "cueq"
            )
        if N < 101:
            raise Refusal("n<101(at 100 tokens or fewer the cueq op is used for fp32)", row, "cueq")
        if triton is not None and _ver(triton) < ESM_V5_TRITON_MIN:
            raise Refusal("triton:%s<3.6(tl.make_tensor_descriptor)" % triton, row, "v4")
        if int(batch) < 1:
            raise Refusal("batch<1", row, "v4")
    elif row in ("of3_form", "af3t_form"):
        if row == "af3t_form" and H != C:
            raise Refusal("c_hidden=%d!=c_z=%d(the module requires c_hidden == c_z)" % (H, C), row, "torch_math")
        if float(ccw) < 8.0 and ccw != "0.0":
            raise Refusal("cc:%s<8.0(unmeasured)" % ccw, row, "torch_math")
        if prec not in OF3_FORM_DTYPES:
            raise Refusal("dtype:%s(bf16|f32z_bf16|fp32|tf32)" % prec, row, "torch_math")
        if N < 1 or int(batch) < 1:
            raise Refusal("empty", row, "torch_math")
    elif row == "cueq":
        if H != C:
            raise Refusal("c_hidden=%d!=c_z=%d(the cueq op requires c_hidden == c_z)" % (H, C), row, "torch_math")
        if has_cueq is False:
            raise Refusal("import:cuequivariance_torch", row, "torch_math")
    return None


def _native_fallback(row, ccw, prec, C, H):
    """Return the fallback row for a native row that cannot handle a call."""
    try:
        ccf = float(ccw)
    except ValueError:
        ccf = 0.0
    if row == "native_exact":
        return "cueq"
    if row == "native:f32in":
        return "v4" if (C in (128, 256) and H == C and ccf >= 8.0) else ("torch_math" if H != C else "cueq")
    return (
        "v4"
        if (C in (128, 256) and H == C and ccf >= 8.0 and prec in PRECISIONS)
        else ("torch_math" if H != C else "cueq")
    )


def _ver(v):
    try:
        p = str(v).split("+")[0].split(".")
        return int(p[0]), int(p[1]) if len(p) > 1 else 0
    except ValueError:
        return 0, 0


def _triton_of(stack):
    """Return the Triton version from a `stack_word()` string, or None."""
    try:
        return str(stack).split("/")[1] if stack and "/" in str(stack) else None
    except IndexError:
        return None


def exact_vouched(cell, row, stack):
    """Return True if the table entry records a bitwise match for `row` on `stack`."""
    if not cell or not stack:
        return False
    c_ = ((cell.get("class") or {}).get(row) or {}).get(stack)
    return (isinstance(c_, str) and c_.startswith("bitwise")) or stack in (
        ((cell.get("vouched_on") or {}).get(row)) or ()
    )


BATCH_VOUCH_KEY = "vouched_on_batched"  # Table entry field: batch sizes > 1 at which a row was verified bitwise.
BATCH_NOTE = "exact_batch_unvouched"  # Reported when `exact` falls back to upstream for an unverified batch size.


def batch_extent(batch):
    """Return `batch` as a positive int, or None if not given."""
    if batch is None or isinstance(batch, bool):
        return None
    try:
        b = int(batch)
    except (TypeError, ValueError):
        return None
    return b if b >= 1 else 1


def exact_batch_vouched(cell, row, stack, batch):
    """Return True if `row` may run batch size `batch` under `exact`.

    A batch size of 1 or unset passes. A larger batch passes only if the cell records that `row` is
    bit-identical to upstream's batched call, for this batch size or for all sizes, with the
    installed library versions.

    cuEquivariance contracts a batch of B > 1 samples in another order, so the result is not
    bit-identical to B single-sample calls. A match at batch size 1 therefore never covers larger
    batches. For unverified batch sizes, `exact` falls back to upstream and reports
    `exact_batch_unvouched`.
    """
    b = batch_extent(batch)
    if b is None or b <= 1:
        return True
    if not cell or not stack:
        return False
    rec = ((cell.get(BATCH_VOUCH_KEY) or {}).get(row) or {}).get(stack)
    if rec is None:
        return False
    if isinstance(rec, str):
        return rec == "any"
    try:
        return b in set(int(x) for x in rec)
    except (TypeError, ValueError):
        return False


def exact_envelope(cc, dtype, c_z, c_hidden, direction, row, stack=None, *, residency=None, backward=False, tf32=None):
    """Return (largest size bucket, largest bucket verified bitwise for `row` on `stack`)."""
    ccw, prec, dirw = cc_word(cc), precision_word(dtype, residency, tf32), direction_word(direction)
    pas = "fwdbwd" if backward else "fwd"
    fam = cell_family(ccw, prec, c_z, c_hidden, dirw, pas) or (
        cell_family(ccw, prec, c_z, c_hidden, "outin", pas) if dirw != "outin" else {}
    )
    if not fam:
        return None, None
    cells = table()["cells"]
    vmax = max((n for n, k in fam.items() if stack and exact_vouched(cells.get(k), row, stack)), default=None)
    return max(fam), vmax


def _stack_parts(st):
    """Parse a stack string such as 'H100:2.12.0+cu130/3.7.0/cueq0.11.1'."""
    try:
        card, rest = str(st).split(":", 1)
        torch_w, trit_w, lib_w = rest.split("/")[:3]
        tv, _, cu = torch_w.partition("+")
        nums = lambda v: tuple(int(x) for x in re.findall(r"\d+", v)[:3])
        lib = ("nocueq", ()) if lib_w.startswith("nocueq") else (re.sub(r"[\d.]+$", "", lib_w), nums(lib_w))
        return card, tv, cu, nums(trit_w), lib
    except (ValueError, AttributeError):
        return None


def _vdist(a, b):
    if not a or not b:
        return 10**6
    a, b = (tuple(a) + (0, 0, 0))[:3], (tuple(b) + (0, 0, 0))[:3]
    return abs(a[0] - b[0]) * 10**4 + abs(a[1] - b[1]) * 10**2 + abs(a[2] - b[2])


_CC_REF = {}


def cc_reference_column(cc):
    """Return the most common `ref_stack` among table entries for this compute capability."""
    ccw = cc_word(cc)
    if ccw not in _CC_REF:
        cnt = {}
        for k, c in table()["cells"].items():
            if k.startswith(ccw + "|") and c.get("ref_stack"):
                cnt[c["ref_stack"]] = cnt.get(c["ref_stack"], 0) + 1
        _CC_REF[ccw] = max(sorted(cnt), key=cnt.get) if cnt else None
    return _CC_REF[ccw]


def _column_rank(cell, st, word):
    """Rank a table entry's rows fastest first, preferring timings from stack `st`."""
    ms = cell.get("ms") or {}
    timed = {r: v[st] for r, v in ms.items() if st in v}
    if sum(1 for r in timed if r not in STOCK_ROWS) < 2:
        src = None
        for blk in ("inherited_3", "inherited_2", "inherited_1"):
            rec = cell.get(blk) or {}
            rec = rec.get("%s|%s" % (st, word)) or rec.get("%s|fast" % st) if isinstance(rec, dict) else None
            if isinstance(rec, dict) and rec.get("measured_on"):
                src = rec["measured_on"]
                break
        src = src or _cell_cc_ref(cell) or cell.get("ref_stack")
        timed = {r: v[src] for r, v in ms.items() if src in v} or timed
    ranked = sorted(timed, key=lambda r: (timed[r], r))
    ref = cell.get("ref_stack")
    rest = [r for r in cell.get("fast_order", []) if r not in ranked and ref in ms.get(r, {})]
    return ranked + rest


def _cell_cc_ref(cell):
    cols = list(cell.get("fast_per_stack") or {})
    for ccw in ("9.0", "8.0"):
        r = cc_reference_column(ccw)
        if r and r in cols:
            card = r.split(":")[0]
            if any(c.split(":")[0] == card for c in cols):
                return r
    return None


def sibling_column(cell, stack):
    """Return the table entry's closest match for `stack` and how it was chosen."""
    ref = (_cell_cc_ref(cell) or cell.get("ref_stack")) if cell else None
    cols = list((cell or {}).get("fast_per_stack", {}))
    if not cell:
        return ref, "reference"
    if not stack:
        return cell.get("ref_stack"), "reference"
    if stack in cols:
        return stack, "listed"
    q = _stack_parts(stack)
    if q is None:
        return ref, "reference"
    qcard, qtv, qcu, qtrit, qlib = q
    parsed = [(c, _stack_parts(c)) for c in cols]
    parsed = [(c, pp) for c, pp in parsed if pp is not None]
    libd = lambda pl: (0 if pl[0] == qlib[0] else 10**5) + (_vdist(pl[1], qlib[1]) if pl[1] and qlib[1] else 0)
    same_torch = [
        (0 if pp[0] == qcard else 1, _vdist(pp[3], qtrit), libd(pp[4]), c)
        for c, pp in parsed
        if pp[1] == qtv and pp[2] == qcu
    ]
    if same_torch:
        return sorted(same_torch)[0][-1], "sibling:torch"
    mm = lambda v: tuple(int(x) for x in re.findall(r"\d+", v)[:2])
    pat = lambda v: (tuple(int(x) for x in re.findall(r"\d+", v)[:3]) + (0, 0, 0))[:3]
    same_minor = [
        (
            0 if pp[0] == qcard else 1,
            0 if pp[2] == qcu else 1,
            _vdist(pat(pp[1]), pat(qtv)),
            _vdist(pp[3], qtrit),
            libd(pp[4]),
            c,
        )
        for c, pp in parsed
        if mm(pp[1]) == mm(qtv)
    ]
    if same_minor:
        return sorted(same_minor)[0][-1], "sibling:minor"
    return ref, "reference"


def _measured_class(cell, row, st, cls):
    m = (cell or {}).get("class", {}).get(row, {}).get(st) if cell else None
    return m or cls


def _row_facts(row):
    r = table()["rows"].get(row, {})
    return (
        r.get("class"),
        r.get("exact_vs"),
        bool(r.get("backward")),
        bool(r.get("capture_safe", True)),
        r.get("fallback"),
    )


def _cell_config(cell, row, st):
    """Return `row`'s launch config from a table entry, preferring the one for stack `st`."""
    if not cell:
        return None
    by = (cell.get("config_by_stack") or {}).get(row) or {}
    if st in by:
        return by[st]
    return (cell.get("config") or {}).get(row)


def v4_desc_cell(cfg):
    """Return True if a v4 launch config uses a tensor-descriptor kernel."""
    if not isinstance(cfg, dict):
        return False
    return any(
        isinstance(cfg.get(k), dict) and str(cfg[k].get("impl", "ptr")).lower() in V4_DESC_IMPLS for k in ("k1", "k3")
    )


def v4_table_cell(cell, st, triton):
    """Look up v4's launch config for stack `st` and return (config, note).

    If `triton` is older than 3.5, a tensor-descriptor config becomes None, meaning v4's own default.
    """
    cfg = _cell_config(cell, "v4", st)
    v = _ver(triton) if triton is not None else (0, 0)
    if v == (0, 0) or v >= V4_DESC_TRITON_MIN or not v4_desc_cell(cfg):
        return cfg, ""
    return None, "v4_cell=package(triton:%s<3.5:tensor_descriptor_cell_of:%s)" % (triton, st)


_SKIP_RE = re.compile(r"skip ([^(;\s]+)\(([^)]*)\)")


def cueq_torch_threshold():
    """Return cuEquivariance's CUEQ_TRIMUL_FALLBACK_THRESHOLD (default 100).

    At or below this token count, its triangle_multiplicative_update runs its own PyTorch code
    instead of its kernel. The value is read as cuEquivariance reads it, so changing it also changes
    when `exact` falls back to upstream.
    """
    try:
        return int(os.environ.get("CUEQ_TRIMUL_FALLBACK_THRESHOLD", "100"))
    except ValueError:
        return 100


def _exact_stock_row(stock_row, stack, has_cueq, c_z, c_hidden):
    """Return the upstream row that `exact` uses in this process: `cueq` or `torch_math`."""
    if int(c_hidden) != int(c_z) or has_cueq is False:
        return "torch_math"
    if has_cueq is None and stack:
        parts = _stack_parts(norm_stack(stack)) if "norm_stack" in globals() else _stack_parts(stack)
        if parts is not None and parts[4] and str(parts[4][0]).startswith("nocueq"):
            return "torch_math"
    return "cueq" if stock_row == "cueq" or has_cueq else stock_row


def select(
    cc,
    dtype,
    c_z,
    c_hidden,
    n_tokens,
    direction="outgoing",
    *,
    word,
    residency=None,
    backward=False,
    prefer=None,
    stack=None,
    tf32=None,
    has_cueq=None,
    config=None,
    abi=None,
    exclude=None,
    form=None,
    batch=None,
):
    """Select a row for this call and record the decision for coverage statistics."""
    kw = dict(
        word=word,
        residency=residency,
        backward=backward,
        prefer=prefer,
        stack=stack,
        tf32=tf32,
        has_cueq=has_cueq,
        config=config,
        abi=abi,
        exclude=exclude,
        form=form,
        batch=batch,
    )
    try:
        sel = _select(cc, dtype, c_z, c_hidden, n_tokens, direction, **kw)
    except Refusal as e:
        if not exclude:
            _census(cc, dtype, c_z, c_hidden, n_tokens, direction, kw, None, e)
        raise
    if not exclude:
        _census(cc, dtype, c_z, c_hidden, n_tokens, direction, kw, sel, None)
    return sel


def _census_key(cc, dtype, c_z, c_hidden, n_tokens, direction, kw, cell):
    """Return (counter key, mode or row name, whether N fits the entry's size bucket)."""
    word, form = kw.get("word"), kw.get("form")
    if "+" in str(word):
        word, _, wform = str(word).partition("+")
        form = form if form is not None else (wform or None)
    prec = precision_word(dtype, kw.get("residency"), kw.get("tf32"))
    inside = False
    if cell:
        try:
            inside = int(n_tokens) <= int(str(cell).split("|")[4].split("+")[0][3:])
        except (IndexError, ValueError):
            inside = False
    # In `exact` mode, batch-size fallbacks get their own counter key, such as `out.fwd.B5`.
    b_ = batch_extent(kw.get("batch")) if (word == "exact" and not form) else None
    btag = (".B%d" % b_) if (b_ is not None and b_ > 1) else ""
    key = dict(
        cc=cc_word(cc),
        stack=kw.get("stack"),
        dtype=prec,
        shape="C%sH%s" % (c_z, c_hidden),
        bucket=_CENSUS.bucket_word(n_tokens, cell, inside),
        form="%s.%s%s%s"
        % (direction_word(direction), "fwdbwd" if kw.get("backward") else "fwd", ("+" + form) if form else "", btag),
        word="%s%s" % (word, ("+" + form) if form else ""),
    )
    return key, word, inside


def _census(cc, dtype, c_z, c_hidden, n_tokens, direction, kw, sel, refusal):
    """Classify a selection or rejection and record it in the coverage counters."""
    try:
        cell = sel.cell if sel is not None else None
        bm = re.search(BATCH_NOTE + r"\([^)]*\)", (sel.reason or "") if sel is not None else "")
        key, word, inside = _census_key(
            cc, dtype, c_z, c_hidden, n_tokens, direction, kw if bm else dict(kw, batch=None), cell
        )
        if refusal is not None:
            _CENSUS.record(
                "trimul",
                key,
                "named_fallback",
                "caller:%s" % (refusal.fallback or "-"),
                cell_id=None,
                refused="%s:%s" % (refusal.row or word, refusal.kind),
                note="raised",
            )
            return
        reason, stack = sel.reason or "", kw.get("stack")
        if word in ROW_NAMES:
            _CENSUS.record(
                "trimul", key, "opt_in", sel.row, cell_id=cell, note=reason if cell is None or not inside else ""
            )
        elif cell is None:
            _CENSUS.record("trimul", key, "inherited", sel.row, cell_id=None, note="family:none(%s)" % reason)
        elif "inherited_cc:unmeasured" in reason:
            m = re.search(r"inherited_cc:unmeasured\(([^)]*)\)(?::([^\s;]+))?", reason)
            _CENSUS.record(
                "trimul",
                key,
                "inherited",
                sel.row,
                cell_id=cell,
                note="inherited_cc:unmeasured(%s) column=%s"
                % (m.group(1) if m else "?", (m.group(2) if m and m.group(2) else sel.stack)),
            )
        elif "skip " in reason:
            skipped = ["%s:%s" % m.groups() for m in _SKIP_RE.finditer(reason)] or ["-:%s" % reason]
            _CENSUS.record(
                "trimul",
                key,
                "named_fallback",
                sel.row,
                cell_id=cell,
                refused=next(filter(_CENSUS.is_failure, skipped[1:]), skipped[0]),
            )
        else:
            sib = _CENSUS.sibling_note(sel.stack) if (stack and sel.stack and sel.stack != stack) else ""
            if not inside or "outin_family" in reason:
                why = "beyond_measured" if not inside else "guard:direction(outin_cell)"
                _CENSUS.record(
                    "trimul", key, "inherited", sel.row, cell_id=cell, note=why + ((";" + sib) if sib else "")
                )
            elif sel.row in STOCK_ROWS:
                _CENSUS.record(
                    "trimul",
                    key,
                    "stock",
                    sel.row,
                    cell_id=cell,
                    note=";".join(x for x in (sib, bm.group(0) if bm else "") if x),
                )
            else:
                _CENSUS.record(
                    "trimul",
                    key,
                    "cell_hit",
                    sel.row,
                    cell_id=cell,
                    note=sib or ("prefer" if "prefer" in reason else ""),
                )
    except Exception:  # Recording statistics must never break a selection.
        return


def _select(
    cc,
    dtype,
    c_z,
    c_hidden,
    n_tokens,
    direction="outgoing",
    *,
    word,
    residency=None,
    backward=False,
    prefer=None,
    stack=None,
    tf32=None,
    has_cueq=None,
    config=None,
    abi=None,
    exclude=None,
    form=None,
    batch=None,
):
    """Choose a row for this call without importing any framework.

    `word` is a row name or a mode. If `stack` is given, `exact` skips rows in `EXACT_ROWS` not
    verified bit-identical for that `stack`.
    """
    if word is None:
        raise ValueError(
            "word is required: a kernel name (%s) or a mode (%s)" % (", ".join(ROW_NAMES), ", ".join(TIER_WORDS))
        )
    prove = False
    if str(word).endswith(PROVE_SUFFIX):
        word, prove = str(word)[: -len(PROVE_SUFFIX)], True
    if "+" in str(word):
        word, _, wform = str(word).partition("+")
        form = form if form is not None else (wform or None)
    if form is not None and str(form).endswith(PROVE_SUFFIX):
        form, prove = str(form)[: -len(PROVE_SUFFIX)], True
    if form is not None and form not in FORMS:
        raise ValueError(
            "unknown form %r, expected one of %s (or no form for the cuEquivariance op)"
            % (form, ", ".join(sorted(FORMS)))
        )
    key, measured, note = cell_key(
        cc, dtype, c_z, c_hidden, n_tokens, direction, residency=residency, backward=backward, tf32=tf32
    )
    inh = None  # If this GPU has no entry for the shape, `fast` and `big` borrow another GPU's entry.
    if key is None and str(note).startswith("no_cell:"):
        fam_ = (
            precision_word(dtype, residency, tf32),
            int(c_z),
            int(c_hidden),
            direction_word(direction),
            "fwdbwd" if backward else "fwd",
        )
        icc = inherited_cc(cc, family=fam_)
        if icc is not None:
            k2, _m2, n2 = cell_key(
                icc, dtype, c_z, c_hidden, n_tokens, direction, residency=residency, backward=backward, tf32=tf32
            )
            if k2:
                inh = (cc_word(cc), icc)
                key, measured, note = (
                    k2,
                    False,
                    "inherited_cc:unmeasured(%s->%s)%s"
                    % (inh[0], inh[1], ",partial_cc" if cc_word(cc) in measured_ccs() else "")
                    + ((";" + n2) if n2 else ""),
                )
    cell = table()["cells"].get(key) if key else None
    trit = _triton_of(stack)
    akw = dict(residency=residency, backward=backward, has_cueq=has_cueq, tf32=tf32, triton=trit, abi=abi)
    # With `form` set, `exact` uses only shapes verified in `form_cells`, unless `:prove` is given.
    if form is not None and word == "exact":
        frow = FORMS[form]
        stock_row = "torch_math" if (has_cueq is False or int(c_hidden) != int(c_z)) else "cueq"
        # Raise rather than fall back, since no other row implements this module.
        if exclude and frow in tuple(exclude):
            raise Refusal(
                "form:%s(%s could not run and no other kernel reproduces this module)" % (form, frow), frow, stock_row
            )
        admits(frow, cc, dtype, c_z, c_hidden, n_tokens, **akw)
        cls, exact_vs, bwd, cap, fb = _row_facts(frow)
        try:
            fkey, fcell, rec = form_vouch(
                form,
                cc,
                dtype,
                c_z,
                c_hidden,
                n_tokens,
                direction,
                stack=stack,
                residency=residency,
                backward=backward,
                tf32=tf32,
                has_cueq=has_cueq,
            )
        except Refusal as e:
            if not prove:
                raise
            # Mark this unverified shape for a later bitwise check against the caller's module.
            ccw, prec, dirw = cc_word(cc), precision_word(dtype, residency, tf32), direction_word(direction)
            pkey = "%s|%s|C%d|H%d|N=%d|%s|%s+%s%s" % (
                ccw, prec, int(c_z), int(c_hidden), int(n_tokens), dirw,
                "fwdbwd" if backward else "fwd", form, PROVE_SUFFIX,
            )
            return Selection(
                frow, "exact", pkey, False, stack, cls, exact_vs, bwd, cap, None, fb,
                "verifying each call shape (%s)" % e.kind, config,
            )
        ent = rec.get("vouch_entry") or {}
        reason = "exact under form %s: verified on %s (%s)" % (
            form,
            stack,
            "N listed"
            if "N" in ent
            else "N class mod %s rem %s%s"
            % (ent.get("mod"), ent.get("rem"), (" with config " + str(ent["config"])) if ent.get("config") else ""),
        )
        cfg = config if config is not None else (ent.get("config") or fcell.get("config"))
        return Selection(
            frow, "exact", fkey, True, stack, rec.get("class") or cls, exact_vs, bwd, cap,
            rec.get("x_module"), fb, reason, cfg,
        )
    if cell and word == "exact" and not (stack and stack in cell.get("fast_per_stack", {})):
        st, col_rule = cell.get("ref_stack"), "reference"
    else:
        st, col_rule = sibling_column(cell, stack) if cell else (None, "reference")
    col_note = (
        ("column=%s:%s" % ("sibling" if col_rule.startswith("sibling") else "reference", st))
        if (cell and stack and col_rule != "listed")
        else ""
    )
    if inh is not None:
        col_note = "column=inherited_cc:unmeasured(%s->%s):%s" % (inh[0], inh[1], st)
    exclude = tuple(exclude or ())
    if word in ROW_NAMES:
        admits(word, cc, dtype, c_z, c_hidden, n_tokens, **akw)
        if word in MODULE_EXACT_ROWS:  # Module-exact rows need a verified `form_cells` entry, or `form_vouch` raises.
            _fk, _fc, _rec = form_vouch(
                FORM_OF_ROW[word],
                cc,
                dtype,
                c_z,
                c_hidden,
                n_tokens,
                direction,
                stack=stack,
                residency=residency,
                backward=backward,
                tf32=tf32,
                has_cueq=has_cueq,
            )
            if config is None:
                config = (_rec.get("vouch_entry") or {}).get("config") or _fc.get("config")
        cls, exact_vs, bwd, cap, fb = _row_facts(word)
        x = (cell or {}).get("x_stock", {}).get(word, {}).get(st) if cell else None
        v4note = ""
        if config is None:  # Without an explicit config, use the table's launch config for this row.
            config, v4note = v4_table_cell(cell, st, trit) if word == "v4" else (_cell_config(cell, word, st), "")
        fb = "torch_math" if int(c_hidden) != int(c_z) else fb
        rnote = (note or ("kernel set explicitly" if cell else "kernel set explicitly; no tuned configuration")) + (
            ("; " + v4note) if v4note else ""
        )
        return Selection(
            word, word, key, measured, st, _measured_class(cell, word, st, cls), exact_vs, bwd, cap, x, fb,
            (col_note + "; " + rnote) if col_note else rnote, config,
        )
    if word not in TIER_WORDS:
        raise ValueError(
            "unknown value %r, expected a kernel (%s) or a mode (%s)"
            % (word, ", ".join(ROW_NAMES), ", ".join(TIER_WORDS))
        )
    # The cuequivariance op requires c_hidden == c_z.
    stock_row = "torch_math" if (has_cueq is False or int(c_hidden) != int(c_z)) else "cueq"
    if cell is None:
        cls, exact_vs, bwd, cap, fb = _row_facts(stock_row)
        return Selection(
            stock_row, word, None, False, None, cls, exact_vs, bwd, cap, None, fb,
            "no tuned configuration, using the original cueq or torch_math op: %s" % note, config,
        )
    per = cell.get("%s_per_stack" % word, {})
    winner = per.get(st) or cell.get(word) or stock_row
    if inh is not None and word == "exact":
        cls, exact_vs, bwd, cap, fb = _row_facts(stock_row)
        return Selection(
            stock_row,
            word,
            key,
            False,
            st,
            cls,
            exact_vs,
            bwd,
            cap,
            None,
            fb,
            "exact mode on an unmeasured GPU, using the original cueq or torch_math op "
            "(exact_vouch_not_recorded_on_cc:%s); %s; %s" % (inh[0], col_note, note),
            config,
        )
    if word == "exact":
        order = [winner] + [r for r in STOCK_ROWS if r != winner and st in cell.get("ms", {}).get(r, {})]
        # torch_math and cuequivariance differ in the last bits, so use whichever one upstream would
        # run in this process.
        this_stock = _exact_stock_row(stock_row, stack, has_cueq, c_z, c_hidden)
        if (stack or has_cueq) and has_cueq is not False and order[0] in STOCK_ROWS and order[0] != this_stock:
            note = (note + "; " if note else "") + "exact_stock_row_of_this_stack(%s->%s)" % (order[0], this_stock)
            order = [this_stock] + [r for r in order if r != this_stock]
            order = [order[0]] + [r for r in order[1:] if r != winner] + ([winner] if winner != this_stock else [])
        # For small inputs cuequivariance runs PyTorch code instead of the kernel that exact rows
        # were verified against, so `exact` calls the library directly.
        if (
            this_stock == "cueq"
            and not (exclude and "cueq" in tuple(exclude))
            and int(n_tokens) <= cueq_torch_threshold()
            and order[0] != "cueq"
        ):
            note = (note + "; " if note else "") + "exact_below_library_threshold(%s->cueq:N<=%d)" % (
                order[0],
                cueq_torch_threshold(),
            )
            order = ["cueq"] + [r for r in order if r in STOCK_ROWS and r != "cueq"]
        # Exact rows were verified at batch 1, and batched library calls may round differently. For
        # B > 1, use the upstream op unless a batched check is recorded.
        b_ = batch_extent(batch)
        if (
            b_ is not None
            and b_ > 1
            and has_cueq is not False
            and order[0] in EXACT_ROWS
            and not exact_batch_vouched(cell, order[0], stack, b_)
            and (not stack or exact_vouched(cell, order[0], stack))
            and "beyond_measured" not in (note or "")
        ):
            note = (note + "; " if note else "") + "%s(%s->%s:B%d)" % (BATCH_NOTE, order[0], this_stock, b_)
            order = [this_stock] + [r for r in order[1:] if r in STOCK_ROWS and r != this_stock]
    else:
        order = [winner] + [r for r in _column_rank(cell, st, word) if r != winner]
    if inh is not None:  # The entry was borrowed from another GPU, so try only the portable rows.
        port = [r for r in order if r in INHERIT_PORTABLE_ROWS]
        port += [r for r in cell.get("fast_order", []) if r in INHERIT_PORTABLE_ROWS and r not in port]
        port += [r for r in INHERIT_PORTABLE_ROWS if r not in port]
        dead = _TABLE.get("dead_rows") or set()  # Don't retry a portable row that already failed on this GPU.
        order = [r for r in port if (r, inh[0]) not in dead] or [stock_row]
    # For some fp32 inputs, skip kernels that round them to bf16, if cuEquivariance can run instead.
    skip = table()["policy"]["fp32_skips"].get(key, {}).get("%s|%s" % (st, word))
    if skip and not prefer and _exact_stock_row(stock_row, stack, has_cueq, c_z, c_hidden) == "cueq":
        order = [r for r in order if r not in skip] or [stock_row]
    if backward:
        order = [r for r in order if r in BACKWARD_ROWS] or [stock_row]
    if word == "big":
        order = [r for r in order if r not in BIG_EXCLUDED_ROWS] or [stock_row]
    if has_cueq is False and word == "exact":  # Without cuequivariance, exact falls back to torch_math.
        order = [
            r for r in order if r not in ("cueq", "tx_sm90a_exact", "native_exact")
        ] or ["torch_math"]
    why = ""
    if exclude:
        why = "stepaside %s" % "+".join(r for r in exclude)
        order = (
            [r for r in order if r not in exclude]
            or [r for r in (stock_row, "torch_math") if r not in exclude][:1]
            or ["torch_math"]
        )
    chosen = None
    if prefer:
        allowed = tuple(prefer) + STOCK_ROWS
        for r in prefer:
            if r in order and (word != "exact" or r in EXACT_ROWS + STOCK_ROWS):
                chosen = r
                break
        if chosen is None:
            for r in order:
                if r in allowed:
                    chosen = r
                    break
        if chosen is None:
            raise Refusal("prefer:%s not measured for configuration %s" % ("+".join(prefer), key), None, stock_row)
        why = "prefer" if chosen == prefer[0] else "prefer(first measured)"
    else:
        chosen = order[0]
    for r in [chosen] + [x for x in order if x != chosen]:
        try:
            admits(r, cc, dtype, c_z, c_hidden, n_tokens, **akw)
        except Refusal as e:
            why = (why + ";" if why else "") + "skip %s(%s)" % (r, e.kind)
            if prefer and r in prefer and r == chosen:
                continue
            continue
        # Skip exact rows for sizes beyond their verified range.
        if word == "exact" and r in EXACT_ROWS and note and "beyond_measured" in note:
            big, vmax = exact_envelope(
                cc, dtype, c_z, c_hidden, direction, r, stack, residency=residency, backward=backward, tf32=tf32
            )
            why = (why + ";" if why else "") + "skip %s(exact_beyond_vouched_envelope:N>%s)" % (
                r,
                vmax if vmax is not None else big,
            )
            continue
        if word == "exact" and r in EXACT_ROWS and stack and not exact_vouched(cell, r, stack):
            # Bitwise checks apply only to the library versions they were recorded with.
            why = (why + ";" if why else "") + "skip %s(exact_vouch_not_recorded_on:%s)" % (r, stack)
            continue
        cls, exact_vs, bwd, cap, fb = _row_facts(r)
        x = cell.get("x_stock", {}).get(r, {}).get(st)
        reason = (
            ("%s winner on %s" % (word, st))
            + ("; " + col_note if col_note else "")
            + ("; " + why if why else "")
            + ("; " + note if note else "")
        )
        if config is None:
            config, v4note = v4_table_cell(cell, st, trit) if r == "v4" else (_cell_config(cell, r, st), "")
            reason += ("; " + v4note) if v4note else ""
        fb = "torch_math" if int(c_hidden) != int(c_z) else fb
        return Selection(
            r, word, key, measured, st, _measured_class(cell, r, st, cls), exact_vs, bwd, cap, x, fb, reason, config
        )
    stock_row = _exact_stock_row(stock_row, stack, has_cueq, c_z, c_hidden)  # `stack` may lack cuEquivariance.
    cls, exact_vs, bwd, cap, fb = _row_facts(stock_row)
    return Selection(
        stock_row, word, key, measured, st, cls, exact_vs, bwd, cap, None, fb,
        "no supported kernel; using the original kernel; " + why + (("; " + col_note) if col_note else ""), config,
    )


def describe(sel):
    return "trimul row=%s word=%s cell=%s%s stack=%s class=%s%s x_stock=%s%s reason=%s" % (
        sel.row, sel.word, sel.cell, "" if sel.size_measured else "(nearest)", sel.stack, sel.cls,
        (" exact_vs=%s" % sel.exact_vs.split(" ")[0]) if sel.exact_vs else "", sel.x_stock,
        " backward" if sel.backward else "", sel.reason,
    )


def coverage(cc, shapes, *, word="fast", stack=None, has_cueq=None):
    """Return the selection for each of a kit's shapes."""
    out = []
    for s in shapes:
        dtype, C, H, N, d = s[:5]
        res = s[5] if len(s) > 5 else None
        bwd = bool(s[6]) if len(s) > 6 else False
        try:
            sel = select(cc, dtype, C, H, N, d, word=word, residency=res, backward=bwd, stack=stack, has_cueq=has_cueq)
            out.append(
                {
                    "shape": s,
                    "row": sel.row,
                    "cell": sel.cell,
                    "measured": sel.size_measured,
                    "x_stock": sel.x_stock,
                    "reason": sel.reason,
                }
            )
        except Refusal as e:
            out.append(
                {
                    "shape": s,
                    "row": None,
                    "cell": None,
                    "measured": False,
                    "x_stock": None,
                    "reason": "refused:%s->%s" % (e.kind, e.fallback),
                }
            )
    return out


def rows_for_kit(carried):
    return tuple(r for r in ROW_NAMES if r in carried or r in STOCK_ROWS)


_MODS = {}


def _imp(name, refusal_row, fallback):
    try:
        return _PS.import_padded(name)
    except ImportError as e:
        raise Refusal(
            "import:%s(%s)"
            % (
                name.split(".")[-1] if name.startswith("opt_core") else name,
                str(e).split("\n")[0][:60].replace(" ", "_"),
            ),
            refusal_row,
            fallback,
        )


from . import _pystack as _PS  # noqa: E402

_RESOLVED = {}


def _by_name_or_core(name, core_name, row, fallback, needs=()):
    m = _RESOLVED.get((name, core_name))
    if m is not None:
        return m
    m = _RESOLVED[(name, core_name)] = _resolve_by_name_or_core(name, core_name, row, fallback, needs)
    return m


def _resolve_by_name_or_core(name, core_name, row, fallback, needs=()):
    """Return module `name` if already loaded from the bundled copy, else import `core_name`."""
    import sys

    m = sys.modules.get(name)
    if m is not None:
        try:
            from opt_core import kernels as _k

            top = name.split(".")[0]
            core_dir = os.path.abspath(_k.carried_path(top))
            where = os.path.abspath(getattr(m, "__file__", "") or "")
            if where.startswith(core_dir + os.sep) and all(hasattr(m, a) for a in needs):
                return m
        except (ImportError, KeyError, OSError):
            pass
    return _imp(core_name, row, fallback)


_CC = {}


def _device_cc(z):
    if not z.is_cuda:
        return (0, 0)
    k = z.device.index
    cc = _CC.get(k)
    if cc is None:
        import torch

        cc = _CC[k] = tuple(torch.cuda.get_device_capability(z.device))
    return cc


def weights_key(w, names=("w_ap", "w_o")):
    """Return a cache key for packed copies of the named weight tensors.

    The key omits the version counter, which inference tensors lack. Callers that update weights in
    place must clear the cache or pass a new one.
    """
    out = []
    for k in names:
        t = w.get(k)
        if t is None:
            out.append((k, None))
        else:
            out.append((k, t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device)))
    return tuple(out)


def _packed(cache, tag, w, build, extra=()):
    """Return packed weights from `cache`, building them if missing."""
    ck = (tag,) + weights_key(w) + tuple(extra)
    hit = cache.get(ck) if cache is not None else None
    if hit is not None:
        return hit[0]
    wp = build()
    from opt_core.kernels.transition import _capturing

    # Weights packed during graph capture belong to that graph, so don't cache them.
    if cache is not None and not _capturing():
        cache[ck] = (wp, w.get("w_ap"), w.get("w_o"))
    return wp


def _autocast_dtype(z):
    import torch

    if torch.is_autocast_enabled():
        return (
            torch.get_autocast_dtype(z.device.type)
            if hasattr(torch, "get_autocast_dtype")
            else torch.get_autocast_gpu_dtype()
        )
    return None


def compute_input(z, cache=None):
    """Prepare `z` for a fused row.

    With `cache`, any cast copy is kept until triangle_multiplication returns.

    The tensor a fused row reads under autocast: `z` cast ONCE to the autocast dtype;
    else `z`.
    """
    dt = _autocast_dtype(z)
    if dt is None or z.dtype == dt:
        return z
    if cache is not None:
        ver = _tensor_version(z)
        hit = cache.get("_z_cast")
        if hit is not None and hit[0] is z and hit[1] == dt and (len(hit) < 4 or hit[3] == ver):
            _CAST_MEMO["hits"] += 1
            return hit[2]
        zc = z.to(dt)
        if "_z_cast" not in cache:
            _CAST_MEMO["live"] += 1
        cache["_z_cast"] = (z, dt, zc, ver)
        _CAST_MEMO["stores"] += 1
        return zc
    return z.to(dt)


def _tensor_version(t):
    try:
        return int(t._version)
    except (RuntimeError, AttributeError):  # Inference tensors have no version counter and raise RuntimeError.
        return None


_CAST_MEMO = {"live": 0, "stores": 0, "hits": 0, "released": 0}


def release_call_scratch(cache):
    if cache is not None and cache.pop("_z_cast", None) is not None:
        _CAST_MEMO["live"] -= 1
        _CAST_MEMO["released"] += 1


def cast_memo_stats():
    return dict(_CAST_MEMO)


def call_precision(z):
    """Return (precision name, compute dtype) for a call on `z`."""
    import torch

    ac = _autocast_dtype(z) if z.is_cuda else None
    if ac is not None and ac != torch.float32:
        w = precision_word(ac, residency=("fp32" if z.dtype == torch.float32 else None))
        return w, ac
    if z.dtype == torch.float32:
        from ...precision.policy import _fp32_state  # Reading allow_tf32 directly can raise once fp32_precision is set.

        word, tf, _ = _fp32_state(torch)
        tf = tf or word != "highest"
        return ("tf32" if tf else "fp32"), torch.float32
    return precision_word(z.dtype), z.dtype


_CUEQ_FACTS = {}


def cueq_present():
    """Return whether cuequivariance_torch is importable, without the slow import."""
    if "present" not in _CUEQ_FACTS:
        import sys

        if "cuequivariance_torch" in sys.modules:
            _CUEQ_FACTS["present"] = True
        else:
            import importlib.util

            try:
                _CUEQ_FACTS["present"] = importlib.util.find_spec("cuequivariance_torch") is not None
            except (ImportError, ValueError):
                _CUEQ_FACTS["present"] = False
    return _CUEQ_FACTS["present"]


def cueq_version():
    if "version" not in _CUEQ_FACTS:
        import sys

        v = getattr(sys.modules.get("cuequivariance_torch"), "__version__", None)
        if v is None:
            try:
                from importlib import metadata
            except ImportError:  # pragma: no cover
                metadata = None
            for dist in ("cuequivariance-torch", "cuequivariance_torch") if metadata is not None else ():
                try:
                    v = metadata.version(dist)
                    break
                except Exception:
                    continue
        _CUEQ_FACTS["version"] = str(v) if v else "?"
    return _CUEQ_FACTS["version"]


def stack_word(z=None):
    """Return a string identifying this process's GPU and library versions."""
    import torch

    try:
        import triton

        tv = triton.__version__
    except ImportError:
        tv = "none"
    cq = "cueq" + cueq_version() if cueq_present() else "nocueq"
    card = "?"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(z.device if z is not None and z.is_cuda else None)
        card = "H100" if "H100" in name else ("A100" if "A100" in name else name.replace(" ", "_"))
    return "%s:%s/%s/%s" % (card, torch.__version__, tv, cq)


def tx_abi_tag():
    ops = _imp("opt_core.kernels.trimul.tx_sm90a.ops", "tx_sm90a", "v4")
    return ops.abi_tag()


def _w10(weights, row):
    missing = [k for k in WEIGHT_KEYS if weights.get(k) is None]
    if missing:
        raise Refusal("weights_missing:%s" % ",".join(missing), row, None)
    unknown = [k for k in weights if k not in WEIGHT_KEYS + BIAS_KEYS]
    if unknown:
        raise Refusal("weights_unknown:%s" % ",".join(sorted(unknown)), row, None)
    if row not in ("v4", "torch_math") and any(weights.get(k) is not None for k in BIAS_KEYS):
        raise Refusal("biases_unsupported", row, "v4")
    return weights


def _cueq_fn(stock):
    if stock is not None:
        return stock
    if "cueq" not in _MODS:
        cqt = _imp("cuequivariance_torch", "cueq", "torch_math")
        fn = getattr(cqt, "triangle_multiplicative_update", None)
        if fn is None:
            fn = _imp("cuequivariance_torch.primitives.triangle", "cueq", "torch_math").triangle_multiplicative_update
        _MODS["cueq"] = fn
    return _MODS["cueq"]


def weights_want_grad(w):
    import torch

    return any(getattr(t, "requires_grad", False) for t in w.values()) and torch.is_grad_enabled()


def _cueq_call(fn, z, mask, direction, w, eps, cache):
    import torch

    if weights_want_grad(w):  # Don't cache packed weights, which may change between calls.
        cache = None
    kw = _packed(
        cache,
        "cueq_w",
        w,
        lambda: dict(
            norm_in_weight=w["ln_in_w"],
            norm_in_bias=w["ln_in_b"],
            p_in_weight=torch.cat([w["w_ap"], w["w_bp"]], 0).contiguous(),
            g_in_weight=torch.cat([w["w_ag"], w["w_bg"]], 0).contiguous(),
            norm_out_weight=w["ln_out_w"],
            norm_out_bias=w["ln_out_b"],
            p_out_weight=w["w_o"],
            g_out_weight=w["w_og"],
        ),
    )
    try:
        return fn(z, direction=direction, mask=mask, eps=eps, **kw)
    except (AssertionError, TypeError, ValueError, NotImplementedError, IndexError) as e:
        # Treat these cuEquivariance errors as an unsupported call.
        raise Refusal(
            "stock_op_raised:%s(%s)" % (type(e).__name__, str(e).split("\n")[0][:60].strip().replace(" ", "_")),
            "cueq",
            "torch_math",
        )


def _serve_v4(z, mask, direction, w, residual, eps, cache, pad, config=None):
    G = _by_name_or_core(
        "fpf_trimul_v4.generic",
        "opt_core.kernels.fpf_trimul_v4.generic",
        "v4",
        "cueq",
        needs=("trimul", "pack_weights", "supported"),
    )
    zin = compute_input(z, cache)
    wp = _packed(
        cache,
        "v4_w",
        w,
        lambda: G.pack_weights(
            cache_owner=None,
            **{k: (v.detach() if hasattr(v, "detach") else v) for k, v in w.items() if k in WEIGHT_KEYS + BIAS_KEYS},
        ),
        extra=(str(zin.dtype),),
    )
    C, D = int(zin.shape[-1]), int(wp["D"])
    if (C, D) == V4_C64_H128:
        return _serve_v4_kernel_face(zin, mask, direction, wp, residual, eps, cache, pad, config, w)
    okk = (
        "v4_ok",
        str(zin.device),
        str(zin.dtype),
        tuple(zin.shape),
        None if mask is None else (tuple(mask.shape), str(mask.dtype), str(mask.device)),
    )
    ok = cache.get(okk)
    n_min = _v4_call_floor(z, zin, C, D, cache)
    if ok is None:
        ok = cache[okk] = tuple(_v4_supported(G, zin, mask, wp, n_min))
    if not ok[0]:
        raise Refusal("v4:%s" % str(ok[1]).replace(" ", "_")[:80], "v4", "cueq")
    zs = zin if zin.dim() == 4 else zin[None]
    if int(zs.shape[0]) != 1:
        try:
            return G.trimul(
                zin,
                mask,
                direction=direction,
                weights=wp,
                residual=residual,
                eps=eps,
                pad=pad,
                **({"n_min": n_min} if n_min != V4_N_MIN_DEFAULT else {}),
            )
        except G.TrimulUnsupported as e:
            raise Refusal("v4:%s" % str(getattr(e, "reason", e)).replace(" ", "_")[:80], "v4", "cueq")
    # For B = 1, call the kernels directly, bypassing the generic interface.
    import torch

    K = _by_name_or_core(
        "fpf_trimul_v4.kernels",
        "opt_core.kernels.fpf_trimul_v4.kernels",
        "v4",
        "cueq",
        needs=("trimul_v4_forward", "resolve_cfg"),
    )
    has_bias, f32 = bool(wp.get("has_bias")), zin.dtype == torch.float32
    pk = ("v4_cfg", str(zin.device), C, D, has_bias, f32)
    cfg = cache.get(pk)
    if cfg is None:
        if hasattr(G, "probe"):
            try:
                G.probe(zin.device, C, D, has_bias, f32)
            except G.TrimulUnsupported as e:
                raise Refusal("v4:%s" % str(getattr(e, "reason", e)).replace(" ", "_")[:80], "v4", "cueq")
            # Check support again, as the probe may have rejected this kernel.
            ok = cache[okk] = tuple(_v4_supported(G, zin, mask, wp, n_min))
            if not ok[0]:
                raise Refusal("v4:%s" % str(ok[1]).replace(" ", "_")[:80], "v4", "cueq")
        CE = _by_name_or_core(
            "fpf_trimul_v4.cells", "opt_core.kernels.fpf_trimul_v4.cells", "v4", "cueq", needs=("cell_for",)
        )
        k1, k3 = K.resolve_cfg(CE.cell_for(zin.device), C, D, has_bias)
        cfg = cache[pk] = {"k1": dict(k1), "k3": dict(k3)}
    if isinstance(config, dict) and "k1" in config and "k3" in config:
        if v4_desc_cell(config) and not getattr(K, "HAS_DESC", True):
            # Tensor-descriptor kernels need a newer Triton, so keep v4's default launch config.
            _say_once(
                cache,
                "v4:tensor_descriptor_cell_unbuildable:%s:%d:%d" % (str(zin.device), C, D),
                "kernels.trimul: kernel v4: the tuned launch configuration %s requires triton 3.5 or later. "
                "Falling back to the default v4 configuration for this GPU: %s"
                % (json.dumps({k: config[k] for k in ("k1", "k3")}, sort_keys=True), json.dumps(cfg, sort_keys=True)),
            )
        else:
            cfg = {"k1": dict(config["k1"]), "k3": dict(config["k3"])}
    sr = getattr(G, "_STOCK_ROUND", True)
    zc = zs if zs.is_contiguous() else zs.contiguous()
    try:
        out = K.trimul_v4_forward(
            zc,
            direction == "outgoing",
            mask,
            wp,
            cfg,
            eps=eps,
            residual=residual,
            stock_round=True if sr is None else bool(sr),
            pad=pad,
        )
    except AttributeError as e:  # Treat an AttributeError from Triton as a missing feature, and re-raise others.
        if "triton" not in str(e):
            raise
        raise Refusal("triton:%s" % str(e).replace(" ", "_")[:80], "v4", "cueq")
    return out if zin.dim() == 4 else out[0]


def _v4_call_floor(z, zin, C, D, cache):
    """Return v4's minimum token count for this GPU, precision and widths."""
    k = ("v4_n_min", str(zin.device), str(z.dtype), C, D)
    v = cache.get(k)
    if v is None:
        try:
            prec = call_precision(z)[0]
            v = v4_n_min(cc_word(_device_cc(zin)), prec, C, D)
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            v = V4_N_MIN_DEFAULT
        cache[k] = v
    return v


def _v4_supported(G, zin, mask, wp, n_min):
    if n_min != V4_N_MIN_DEFAULT:
        try:
            return G.supported(zin, mask, weights=wp, n_min=n_min)
        except TypeError:
            pass
    return G.supported(zin, mask, weights=wp)


_V4_C64_PASSED = {}  # Self-test results of the (64, 128) kernels in this process.


def _passes_self_test(run, pack, n, z, mask, direction, w, residual, eps):
    """Return whether `run(z, mask, packed)` is close to PyTorch's result for a random layer and about `n` tokens."""
    import torch

    from ...trimul_weights import random_weights

    w = random_weights(w, z.device)
    n += z.shape[-2] % 16  # With the same remainder, Triton reuses the real call's compiled kernels.
    random = torch.Generator(z.device).manual_seed(0)
    z = torch.randn(n, n, z.shape[-1], generator=random, device=z.device, dtype=z.dtype) / 16
    mask = None if mask is None else mask.new_ones(n, n)
    update = reference(z, mask, direction=direction, weights=w, dtype=torch.float32, eps=eps)
    added = z.float() * bool(residual)
    error = (run(z, mask, pack(**w)) - added - update).norm()
    rounding = added.norm() / 128  # The sum with z is rounded to bf16.
    return bool(error <= update.norm() / 20 + rounding)


def _serve_v4_kernel_face(zin, mask, direction, wp, residual, eps, cache, pad, config, w):
    """Call the v4 kernels directly for (c_z, c_hidden) = (64, 128).

    Temporarily adds 64 to their `SUPPORTED_C`.
    """
    from opt_core.kernels.transition import _capturing

    K = _by_name_or_core(
        "fpf_trimul_v4.kernels",
        "opt_core.kernels.fpf_trimul_v4.kernels",
        "v4",
        "torch_math",
        needs=("trimul_v4_forward", "resolve_cfg"),
    )
    cfg = config if isinstance(config, dict) and "k1" in config and "k3" in config else cache.get("_v4_c64_cfg")
    if cfg is None:
        CE = _by_name_or_core(
            "fpf_trimul_v4.cells", "opt_core.kernels.fpf_trimul_v4.cells", "v4", "torch_math", needs=("cell_for",)
        )
        k1, k3 = K.resolve_cfg(CE.cell_for(zin.device), 128, 128, False)
        cfg = cache["_v4_c64_cfg"] = {"k1": dict(k1), "k3": dict(k3, BN=min(int(k3.get("BN", 64)), 64))}
    N = int(zin.shape[-2])
    if N < 101:
        raise Refusal("n<101:below_n_min", "v4", "torch_math")
    if not getattr(K, "HAS_DESC", True) and any(
        str((cfg.get(k) or {}).get("impl", "")).lower() in ("tma", "desc", "descriptor") for k in ("k1", "k3")
    ):
        raise Refusal(
            "triton:no_tensor_descriptor(c_z=64,c_hidden=128 kernels require tensor descriptors)", "v4", "torch_math"
        )
    m = mask
    if m is not None and m.dim() == 4:
        m = m.reshape(m.shape[0], N, N)
    z3 = zin if zin.is_contiguous() else zin.contiguous()

    def run(z, m, wp):
        return K.trimul_v4_forward(
            z, direction == "outgoing", m, wp, cfg, eps=eps, residual=residual, stock_round=True, pad=pad
        )

    # With descriptor tiles, other kernels run from a padded length of kdesc.N_MIN_DESC.
    size = 512 if N > 512 - pad and v4_desc_cell(cfg) else 128
    kind = zin.device, zin.dtype, size, direction, m is None, bool(residual)
    gate = K.SUPPORTED_C
    K.SUPPORTED_C = tuple(sorted(set(gate) | {64}))
    try:
        if kind not in _V4_C64_PASSED and not _capturing():
            _V4_C64_PASSED[kind] = _passes_self_test(run, K.pack_generic, size, z3, m, direction, w, residual, eps)
        if not _V4_C64_PASSED.get(kind, True):
            raise Refusal("v4:probe-failed", "v4", "torch_math")
        return run(z3, m, wp)
    except AttributeError as e:
        raise Refusal("triton:%s" % str(e).replace(" ", "_")[:80], "v4", "torch_math")
    finally:
        K.SUPPORTED_C = gate


def _tx_module(w):
    from types import SimpleNamespace as NS

    P = lambda t: NS(weight=t)  # noqa: E731
    return NS(
        layer_norm_in=NS(weight=w["ln_in_w"], bias=w["ln_in_b"]),
        layer_norm_out=NS(weight=w["ln_out_w"], bias=w["ln_out_b"]),
        linear_a_p=P(w["w_ap"]),
        linear_a_g=P(w["w_ag"]),
        linear_b_p=P(w["w_bp"]),
        linear_b_g=P(w["w_bg"]),
        linear_z=P(w["w_o"]),
        linear_g=P(w["w_og"]),
    )


def _serve_tx(row, z, mask, direction, w, residual, eps, cache):
    import torch

    fb = "v4" if row == "tx_sm90a" else "cueq"
    cc = _device_cc(z)
    if cc != (9, 0):
        raise Refusal("cc:%d.%d!=9.0(sm_90a binary)" % cc, row, fb)
    ops = _imp("opt_core.kernels.trimul.tx_sm90a.ops", row, fb)
    if "tx_loaded" not in _MODS:
        try:
            ops.load()
            _MODS["tx_loaded"] = True
        except (ops.TrimulTxUnavailable, ImportError, OSError) as e:
            _MODS["tx_loaded"] = "no_prebuilt:%s(%s:%s)" % (
                ops.abi_tag(),
                type(e).__name__,
                str(getattr(e, "reason", e))[:60].replace(" ", "_"),
            )
    if _MODS["tx_loaded"] is not True:
        raise Refusal(_MODS["tx_loaded"], row, fb)
    zin = compute_input(z, cache)
    zs = zin if zin.dim() == 4 else zin[None]
    B, N, _, C = zs.shape
    if B != 1:
        raise Refusal("batch>1", row, fb)
    if C != 256 or w["w_ap"].shape[0] != 256:
        raise Refusal("c_z=%d,c_hidden=%d!=256" % (C, w["w_ap"].shape[0]), row, fb)
    if zs.dtype != torch.bfloat16:
        raise Refusal("dtype:%s!=bf16" % str(zs.dtype).replace("torch.", ""), row, fb)
    if N < 101:
        raise Refusal("n<101", row, "cueq")
    ck = ("tx_w",) + weights_key(w)
    wp = cache.get(ck)
    if wp is None:
        from opt_core.kernels.transition import _capturing

        wp = ops.pack_weights(_tx_module(w))
        if not _capturing():
            cache[ck] = wp
    m2 = None
    if mask is not None:
        m2 = (mask if mask.dim() == 2 else mask[0]).to(torch.float32).contiguous()
    z2 = zs[0].contiguous()
    fn = ops.trimul if row == "tx_sm90a" else ops.trimul_exact
    out = fn(z2, direction == "outgoing", m2, wp, residual=residual)
    return out if z.dim() == 3 else out[None]


def ef2_weights(w, direction, cache=None):
    """Build the ef2 kernels' weight dict from the ten weight tensors."""
    import torch

    ck = ("ef2_w", direction) + weights_key(w)
    if cache is not None and ck in cache:
        return cache[ck]
    bf = lambda t: t.detach().to(torch.bfloat16).contiguous()  # noqa: E731
    f32 = lambda t: t.detach().float().contiguous()  # noqa: E731
    ent = dict(
        ver=None,
        engine_ref=None,
        w_val=bf(torch.cat([w["w_ap"], w["w_bp"]], 0)),
        w_gate=bf(torch.cat([w["w_ag"], w["w_bg"]], 0)),
        g_in=f32(w["ln_in_w"]),
        b_in=f32(w["ln_in_b"]),
        g_out=f32(w["ln_out_w"]),
        b_out=f32(w["ln_out_b"]),
        w_p=bf(w["w_o"]),
        w_g=bf(w["w_og"]),
        flow=direction,
    )
    ent["w_in"] = torch.cat([ent["w_val"], ent["w_gate"]], dim=0).contiguous()
    if cache is not None:
        cache[ck] = ent
    return ent


def _serve_ef2_fused(z, mask, direction, w, residual, eps, cache):
    import torch

    if weights_want_grad(w):
        raise Refusal("no_weight_grad", "ef2_fused", "cueq")
    if not residual:
        raise Refusal("needs_residual", "ef2_fused", "cueq")
    E = _imp("opt_core.kernels.trimul.ef2.ef2_trimul", "ef2_fused", "cueq")
    zs = z if z.dim() == 4 else z[None]
    if zs.dtype != torch.bfloat16 or not zs.is_cuda:
        raise Refusal("dtype:%s!=bf16" % str(zs.dtype).replace("torch.", ""), "ef2_fused", "cueq")
    C = zs.shape[-1]
    if C % 64 or w["w_ap"].shape[0] != C:
        raise Refusal("c:%d/%d" % (C, w["w_ap"].shape[0]), "ef2_fused", "cueq")
    from ..safe_settings import has_safe_tma

    if tuple(torch.cuda.get_device_capability(zs.device)) == (9, 0) and not has_safe_tma():
        raise Refusal(
            "triton:no_safe_tensor_descriptors(its kernels use tensor descriptors, which require Triton 3.5 or later)",
            "ef2_fused",
            "cueq",
        )
    m = mask
    if m is not None:
        m = m if m.dim() == 3 else m[None]
        if m.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            m = m.to(torch.float32)
    out = E._TriMulResidual.apply(zs, m, ef2_weights(w, direction, cache))
    return out if z.dim() == 4 else out[0]


def esm_v5_pack(w, cache=None):
    ck = ("esm_v5_w",) + weights_key(w)
    if cache is not None and ck in cache:
        return cache[ck]
    R = _imp("opt_core.kernels.trimul.esm_v5.route", "esm_v5_fwd", "v4")
    wp = R.pack({k: w[k] for k in WEIGHT_KEYS})
    if cache is not None:
        cache[ck] = wp
    return wp


def _serve_esm_v5(z, mask, direction, w, residual, eps, cache, config=None):
    R = _imp("opt_core.kernels.trimul.esm_v5.route", "esm_v5_fwd", "v4")
    zin = compute_input(z, cache)
    try:
        R.kernels()
        wp = esm_v5_pack(w, cache)
        R.check(zin if zin.dim() in (3, 4) else zin, wp)
        cfg = None
        lv = None
        if isinstance(config, dict):
            if "k1" in config and "k3" in config:
                cfg = {"k1": dict(config["k1"]), "k3": dict(config["k3"])}
            lv = config.get("levers")
        if cfg is None:
            ck = ("esm_v5_cfg", str(zin.device))
            cfg = cache.get(ck)
            if cfg is None:
                cfg, key, _kind = R.cell(zin.device)
                cache[ck] = cfg
                cache["esm_v5_cell"] = key
        return R.forward(
            zin, direction == "outgoing", mask, wp, residual=residual, cfg=cfg, lever_overrides=lv, eps=eps
        )
    except R.Unavailable as e:
        raise Refusal(e.reason, "esm_v5_fwd", "v4")


def _serve_esm_v5_f32in(z, mask, direction, w, residual, eps, cache, config=None):
    """Run fp32 z through the bf16 esm_v5_fwd kernels and return an fp32 result."""
    import torch

    if z.dtype == torch.bfloat16:
        raise Refusal(
            "dtype:bf16(bf16 inputs use esm_v5_fwd, this kernel is for fp32 inputs)", "esm_v5_fwd:f32in", "esm_v5_fwd"
        )
    if z.dtype != torch.float32:
        raise Refusal("dtype:%s(not fp32)" % str(z.dtype).replace("torch.", ""), "esm_v5_fwd:f32in", "cueq")
    try:
        upd = _serve_esm_v5(z.to(torch.bfloat16), mask, direction, w, False, eps, cache, config)
    except Refusal as e:
        raise Refusal(
            e.kind, "esm_v5_fwd:f32in", "cueq" if e.fallback in NEEDS_ESM_IMAGE or e.fallback == "cueq" else e.fallback
        )
    upd = upd.to(z.dtype)
    return z + upd if residual else upd


def _serve_esm_shapes(row, z, mask, direction, w, residual, eps, cache, config=None):
    import torch

    C = int(z.shape[-1])
    fb = ("v4" if C in (128, 256) else "cueq") if row == "esm_shapes" else "cueq"
    S = _imp("opt_core.kernels.trimul_esm_shapes", row, fb)
    if row == "esm_shapes":
        zin = compute_input(z, cache)
        if zin.dtype != torch.bfloat16:
            raise Refusal(
                "dtype:%s(expected bf16 z or bf16 autocast, fp32 inputs use esm_shapes:f32in)"
                % str(zin.dtype).replace("torch.", ""),
                row,
                "esm_shapes:f32in" if zin.dtype == torch.float32 else fb,
            )
    else:
        if z.dtype == torch.bfloat16:
            raise Refusal("dtype:bf16(bf16 callers use esm_shapes)", row, "esm_shapes")
        if z.dtype != torch.float32:
            raise Refusal("dtype:%s(not fp32)" % str(z.dtype).replace("torch.", ""), row, "cueq")
        zin = z.contiguous()
    m = None if mask is None else (mask[0] if (mask.dim() == 3 and int(mask.shape[0]) == 1) else mask)
    sub = cache.setdefault("esm_shapes", {}) if cache is not None else None
    try:
        out = S.triangle_multiplication(
            zin, m, direction=direction, weights=w, residual=residual, cache=sub, eps=eps, cell=config
        )
    except S.Unsupported as e:
        raise Refusal(e.word, row, fb)
    return out if out.shape == z.shape else out.reshape(z.shape)


def esm_v61_pack(w, cache=None):
    ck = ("esm_v61_w",) + weights_key(w)
    if cache is not None and ck in cache:
        return cache[ck]
    E = _imp("opt_core.kernels.trimul.esm_v61", "esm_v61", "esm_v5_fwd")
    try:
        wp = E.pack({k: w[k] for k in WEIGHT_KEYS})
    except E.Unavailable as e:
        raise Refusal(e.kind, "esm_v61", "esm_v5_fwd")
    if cache is not None:
        cache[ck] = wp
    return wp


def _serve_esm_v61(z, mask, direction, w, residual, eps, cache, config=None):
    E = _imp("opt_core.kernels.trimul.esm_v61", "esm_v61", "esm_v5_fwd")
    cfg = config if isinstance(config, dict) else {}
    zin = compute_input(z, cache)
    try:
        if "esm_v61_report" not in cache:
            cache["esm_v61_report"] = E.install(
                binding=cfg.get("binding"), gate=bool(cfg.get("gate", True)), device=zin.device
            )
        wp = esm_v61_pack(w, cache)
        return E.forward(
            zin,
            direction == "outgoing",
            mask,
            wp,
            residual=bool(residual),
            eps=eps,
            fastsig=bool(cfg.get("fastsig", True)),
        )
    except E.Unavailable as e:
        fb = "esm_v5_fwd"
        if e.kind.startswith(("dtype:", "triton:", "import:triton")):
            fb = "v4"
        elif e.kind.startswith(("n<", "device:")):
            fb = "cueq"
        raise Refusal(e.kind, "esm_v61", fb)


_NATIVE_TOKENS = set()


def _native_token(T, device=None):
    """Record the native kernels' install summary once per process and device, printing it when verbose."""
    import os as _os, sys as _sys

    try:
        idx = device if (device is None or isinstance(device, int)) else getattr(device, "index", None)
        key = (_os.getpid(), idx)
        if key in _NATIVE_TOKENS:
            return
        rep = T.report(idx)
        if not rep:
            return
        _NATIVE_TOKENS.add(key)
        st = str(rep.get("verdict_stamp", "-"))
        ran = "yes" if rep.get("gate_ran", True) else "no"
        line = (
            "[opt_core] NATIVE_STAMP trimul native@%s pkg=%s cc=%s stamp=%s gate_ran=%s "
            "gate_s=%.2f install_s=%.2f dir=%s"
            % (
                str(rep.get("payload_version", "?")).split()[-1],
                rep.get("pkg", "?"),
                rep.get("cc", rep.get("device_class", "?")),
                st,
                ran,
                float(rep.get("gate_s") or 0.0),
                float(rep.get("install_s") or 0.0),
                rep.get("verdict_stamp_dir_kind") or "-",
            )
        )
        _CENSUS.set_context(
            native_stamp=st,
            native_gate_ran=ran,
            native_gate_s="%.2f" % float(rep.get("gate_s") or 0.0),
            native_install_s="%.2f" % float(rep.get("install_s") or 0.0),
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            if _os.environ.get("OPT_CORE_CELL_CENSUS_PRINT", "") != "0":
                _sys.stderr.write(line + "\n")
                _sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def native_install(device=None, gate=True, binding=None):
    """Load and check the native kernels once per process and device.

    Call at startup, outside CUDA graph capture, to avoid loading on first call.
    """
    T = _imp("opt_core.kernels.trimul.native", "native", "v4")
    try:
        rep = T.install(device=device, gate=gate, binding=binding)
    except T.Unavailable as e:
        raise Refusal(e.kind, "native", "v4")
    _native_token(T, device)
    return rep


_NATIVE_FAILED = {}  # Maps a device index to why the native kernels failed to load or pass their self-test there.


def _serve_native(row, z, mask, direction, w, residual, eps, cache, config=None, word=None):
    zs4 = z if z.dim() == 4 else z[None]
    C, H = int(zs4.shape[-1]), int(w["w_ap"].shape[0])
    prec, _cdt = call_precision(zs4)
    fb = _native_fallback(row, cc_word(_device_cc(zs4)), prec, C, H)
    cfg = dict(config) if isinstance(config, dict) else {}
    if row == "native:f32in":
        if prec not in ("fp32", "tf32"):
            raise Refusal(
                "dtype:%s(for fp32 or tf32 inputs only, bf16 and autocast inputs use native)" % prec, row, "native"
            )
        cfg["f32_resident_ok"] = True
    elif prec not in ("bf16", "f32z_bf16"):
        raise Refusal(
            "dtype:%s(expected bf16 z or fp32 z under bf16 autocast, fp32 and tf32 inputs use native:f32in)" % prec,
            row,
            fb,
        )
    if zs4.device.index in _NATIVE_FAILED:
        raise Refusal(_NATIVE_FAILED[zs4.device.index], row, fb)
    T = _imp("opt_core.kernels.trimul.native", row, fb)
    # The native package's fast path keys on id(weights), so reuse one dict per weight set.
    wt = tuple(w[k] for k in WEIGHT_KEYS)
    ent = cache.get(NATIVE_WDICT_KEY)
    if ent is None or len(ent[0]) != len(wt) or any(a is not b for a, b in zip(ent[0], wt)):
        ent = (wt, {k: t for k, t in zip(WEIGHT_KEYS, wt)})
        cache[NATIVE_WDICT_KEY] = ent
        # Native keeps its packed weights outside `cache`, so a new or cleared cache must drop them too.
        seen = cache.setdefault("_native_layers", set())
        layer = tuple(t.data_ptr() for t in wt if t.ndim == 2)  # Some callers rebuild the vectors for each call.
        if seen is None:  # Without a cache, pack again only if the weights may have changed.
            packed, versions = _TABLE.setdefault("repacked_layers", {}), T._versions(ent[1])
            if packed.get(layer) != versions:
                T.forget(ent[1])
                if len(packed) > 2 * T.pack_cache_cap():  # A caller may pass new tensors in every call.
                    packed.clear()
                packed[layer] = versions
        elif layer not in seen:
            T.forget(ent[1])
            seen.add(layer)
    try:
        # With `big`, keep packed weights for at most one layer.
        out = T.forward(
            z,
            mask,
            direction=direction,
            weights=ent[1],
            residual=bool(residual),
            cache=cache,
            eps=eps,
            variant=("exact" if row == "native_exact" else "fast"),
            config=cfg,
            gate=bool(cfg.get("gate", True)),
            binding=cfg.get("binding"),
            pack_policy=("lru1" if str(word or "") == "big" else None),
        )
    except T.Unavailable as e:
        if e.kind.startswith(
            ("digest:", "payload:", "load:", "loadcheck_failed:", "gate_failed:", "driver_unavailable:CUDA_ERROR")
        ):
            import torch

            # Don't mark the device as failed for OOM, busy-device or graph-capture errors.
            if (
                not re.search("OUT_OF_MEMORY|DEVICE_UNAVAILABLE", f"{e.kind} {e.detail}")
                and not torch.cuda.is_current_stream_capturing()
            ):
                _NATIVE_FAILED[zs4.device.index] = e.kind
        raise Refusal(e.kind, row, "cueq" if e.kind.startswith(("shape:n=", "weights:", "no_cell:")) else fb)
    _native_token(T, zs4.device.index)
    if prec != "bf16" and out.dtype != zs4.dtype:
        out = out.to(zs4.dtype)
        cache[("native_out_cast", C, H, bool(residual))] = str(zs4.dtype).replace("torch.", "")
    return out


def _serve_of3_form(z, mask, direction, w, residual, eps, cache, config=None):
    """Run triangle multiplication with the OpenFold-style module's inference ops (forward only)."""
    import torch
    from . import of3_form as OF

    zs4 = z if z.dim() == 4 else z[None]
    m3 = mask if (mask is None or mask.dim() == 3) else mask.reshape(-1, *mask.shape[-2:])
    if m3 is not None and tuple(m3.shape) != tuple(zs4.shape[:3]):
        m3 = torch.broadcast_to(m3, zs4.shape[:3])
    why = OF.supported(zs4, m3, w)
    if why:
        raise Refusal(why.split("(")[0].replace(" ", "_")[:60], "of3_form", "torch_math")
    c = cache.setdefault("of3_form", {})
    if config is not None and str(config) not in OF.CONFIGS:
        raise Refusal("config:%s(not %s)" % (config, "|".join(OF.CONFIGS)), "of3_form", "torch_math")
    out = OF.forward(
        zs4, m3, direction, w, eps=eps, residual=residual, cache=c, config=(str(config) if config is not None else None)
    )
    cache["of3_form.config"] = str(config) if config is not None else OF.DEFAULT_CONFIG
    cache["of3_form.ln"] = c.get("of3_form.ln")
    return out if z.dim() == 4 else out[0]


def _serve_af3t_form(z, mask, direction, w, residual, eps, cache, config=None):
    """Run triangle multiplication with the AF3-style module's ops (forward only)."""
    from . import af3t_form as AF

    m = mask
    if m is not None and m.dim() == z.dim() - 1 and tuple(m.shape) != tuple(z.shape[:-1]):
        import torch

        m = torch.broadcast_to(m, z.shape[:-1])
    why = AF.supported(z, m, w)
    if why:
        raise Refusal(why.split("(")[0].replace(" ", "_")[:60], "af3t_form", "torch_math")
    if config is not None and str(config) not in AF.CONFIGS:
        raise Refusal("config:%s(not %s)" % (config, "|".join(AF.CONFIGS)), "af3t_form", "torch_math")
    c = cache.setdefault("af3t_form", {})
    out = AF.forward(
        z, m, direction, w, eps=eps, residual=residual, cache=c, config=(str(config) if config is not None else None)
    )
    cache["af3t_form.config"] = str(config) if config is not None else AF.DEFAULT_CONFIG
    return out


def torch_math(z, mask=None, *, direction, weights, eps=1e-5, residual=False):
    import torch
    import torch.nn.functional as F

    w = weights
    w = (
        {
            k: (v.to(dtype=z.dtype) if hasattr(v, "dtype") and v.dtype != z.dtype and v.is_floating_point() else v)
            for k, v in w.items()
        }
        if hasattr(z, "dtype")
        else w
    )
    g = w.get
    C = z.shape[-1]
    D = w["w_ap"].shape[0]
    x = F.layer_norm(z, (C,), w["ln_in_w"], w["ln_in_b"], eps)
    m = None if mask is None else mask.unsqueeze(-1).to(x.dtype)

    def proj(wg, bg, wp, bp):
        v = torch.sigmoid(F.linear(x, wg, bg)) * F.linear(x, wp, bp)
        return v if m is None else v * m

    a = proj(w["w_ag"], g("b_ag"), w["w_ap"], g("b_ap"))
    b = proj(w["w_bg"], g("b_bg"), w["w_bp"], g("b_bp"))
    if direction_word(direction) == "out":
        X = torch.einsum("...ikd,...jkd->...ijd", a, b)
    else:
        X = torch.einsum("...kid,...kjd->...ijd", a, b)
    del a, b
    upd = torch.sigmoid(F.linear(x, w["w_og"], g("b_og"))) * F.linear(
        F.layer_norm(X, (D,), w["ln_out_w"], w["ln_out_b"], eps), w["w_o"], g("b_o")
    )
    return z + upd if residual else upd


def reference(z, mask=None, *, direction, weights, dtype=None, eps=1e-5, residual=False):
    """Compute the op in float64 by default, as a numerical reference."""
    import torch

    dtype = torch.float64 if dtype is None else dtype
    w = {
        k: (v.detach().to(dtype) if hasattr(v, "detach") else v)
        for k, v in weights.items()
        if k in WEIGHT_KEYS + BIAS_KEYS and v is not None
    }
    with torch.autocast(device_type=z.device.type, enabled=False):
        return torch_math(
            z.detach().to(dtype),
            None if mask is None else mask.to(dtype),
            direction=direction,
            weights=w,
            eps=eps,
            residual=residual,
        )


_WRITES = weakref.WeakKeyDictionary()


def _written(weights):
    """Return whether weights changed in place since first use.

    The kernels' cached packed copies would still hold the old weights.
    """
    w = weights["w_ap"]
    if not (hasattr(w, "untyped_storage") and w.is_cuda) or weights_want_grad(weights):
        return False
    now = sum(t._version for t in weights.values() if hasattr(t, "is_inference") and not t.is_inference())
    return now != _WRITES.setdefault(w.untyped_storage(), {}).setdefault(w.storage_offset(), now)


def triangle_multiplication(
    z,
    mask=None,
    *,
    direction,
    weights,
    word=None,
    selection=None,
    residual=False,
    prefer=None,
    residency=None,
    stock=None,
    cache=None,
    eps=1e-5,
    config=None,
    pad=16,
    contract="bf16",
    form=None,
    module=None,
):
    """Run triangle multiplication with the kernel chosen by `word` or `selection`.

    `cache` is a dict that keeps packed weights between calls, so clear it after changing the weights.
    """
    import torch

    if cache is None and weights_want_grad(weights):  # These may change without advancing their version counters.
        _TABLE["repacked_layers"] = {}
    cache = {"_native_layers": None} if cache is None else cache  # Without a cache, native keeps its packed weights.
    release_call_scratch(cache)  # Drop cached casts left by other code so this call doesn't read them.
    try:
        zs4 = z if z.dim() == 4 else z[None]
        B, N, N2, C = zs4.shape
        if N != N2:
            raise ValueError("z must be [B,N,N,c] or [N,N,c] (got %s)" % (tuple(z.shape),))
        if weights.get("w_ap") is None:
            raise Refusal("weights_missing:w_ap", None, None)
        D = int(weights["w_ap"].shape[0])
        dirw = direction_word(direction)
        dname = "outgoing" if dirw == "out" else "incoming"
        if dirw == "outin":
            raise ValueError("direction must be outgoing or incoming, one per call")
        if word == "fast" and selection is None and _written(weights):
            word, prefer = "torch_math", None
            warnings.warn(
                "opt_core: a triangle multiplication's weights changed in place, so slower PyTorch code runs it. To "
                "use the kernel, load the weights before the first call."
            )
        if selection is None:
            if word is None:
                raise ValueError("word (a kernel name or mode) or selection is required")
            prec, _cdt = call_precision(zs4)
            bwd = bool(
                torch.is_grad_enabled()
                and (z.requires_grad or any(getattr(t, "requires_grad", False) for t in weights.values()))
            )
            has_cueq = True if stock is not None else None
            st = cache.get("_stack")
            if st is None:
                st = cache["_stack"] = stack_word(zs4)
            skey = (
                "_sel", _device_cc(zs4), prec, C, D, N, dname, word, residency, bwd, tuple(prefer) if prefer else None,
                st, has_cueq, form, int(B),
            )
            selection = cache.get(skey)
            if selection is None:
                abi = cache.get("_abi")
                if abi is None and word in TIER_WORDS and (C, D) == (256, 256):
                    try:
                        abi = cache["_abi"] = tx_abi_tag()
                    except (ImportError, OSError, AttributeError, RuntimeError, ValueError):
                        abi = cache["_abi"] = "unknown"
                sel_kw = dict(
                    word=word,
                    residency=("fp32" if prec.startswith("f32z_") else residency),
                    backward=bwd,
                    prefer=prefer,
                    stack=st,
                    tf32=(prec == "tf32"),
                    has_cueq=has_cueq,
                    config=config,
                    abi=abi,
                    form=form,
                    batch=int(B),
                )
                sdt = prec.replace("f32z_", "") if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
                selection = cache[skey] = select(skey[1], sdt, C, D, N, dname, **sel_kw)
                cache[("_selargs",) + skey[1:]] = (skey[1], sdt, C, D, N, dname, sel_kw)
        else:
            skey = None
            if (
                int(B) > 1
                and selection.word == "exact"
                and selection.row in EXACT_ROWS
                and selection.row not in MODULE_EXACT_ROWS
                and "+" not in str(selection.cell or "")
            ):
                st = cache.get("_stack")
                if st is None:
                    st = cache["_stack"] = stack_word(zs4)
                if not exact_batch_vouched(
                    table()["cells"].get(str(selection.cell or "").split("+")[0]), selection.row, st, int(B)
                ):
                    bkey = (
                        "_selB", _device_cc(zs4), C, D, N, dname, selection.row, selection.stack, st,
                        bool(selection.backward), int(B),
                    )
                    resel = cache.get(bkey)
                    if resel is None:
                        prec, _cdt = call_precision(zs4)
                        sdt = (
                            prec.replace("f32z_", "")
                            if prec.startswith("f32z_")
                            else ("fp32" if prec == "tf32" else prec)
                        )
                        resel = cache[bkey] = select(
                            _device_cc(zs4),
                            sdt,
                            C,
                            D,
                            N,
                            dname,
                            word="exact",
                            residency=("fp32" if prec.startswith("f32z_") else residency),
                            backward=bool(selection.backward),
                            stack=st,
                            tf32=(prec == "tf32"),
                            has_cueq=(True if stock is not None else None),
                            batch=int(B),
                        )
                    selection = resel
        if str(selection.cell or "").endswith(PROVE_SUFFIX):
            cache["_last"] = selection
            return _serve_proven(
                selection, z, zs4, mask, dname, weights, residual, eps, cache, config, pad, contract, stock, module
            )
        if selection.word not in TIER_WORDS or selection.row in STOCK_ROWS and selection.row == "torch_math":
            cache["_last"] = selection
            return _serve_row(
                selection, z, zs4, mask, dname, weights, residual, eps, cache, config, pad, contract, stock
            )
        # In `fast`, `exact` and `big` modes, try the next kernel if one rejects the call.
        tried = []
        while True:
            cache["_last"] = selection
            try:
                dead = _TABLE.get("dead_cells")  # The caller's selection may name a kernel that has since failed.
                if dead and skey is None and not tried:
                    if (selection.row, selection.cell, cc_word(_device_cc(zs4))) in dead:
                        raise Refusal("launch_failed_earlier", selection.row, None)
                return _serve_row(
                    selection, z, zs4, mask, dname, weights, residual, eps, cache, config, pad, contract, stock
                )
            except Exception as e:
                from opt_core.oom import is_oom

                if is_oom(e):
                    raise
                args = cache.get((("_selargs",) + skey[1:])) if skey else None
                if not isinstance(e, Refusal):
                    from opt_core.lost import raise_if_from_a_signal

                    raise_if_from_a_signal(e)
                    _inherited_step_aside(selection, e, tried, cache, args[0] if args is not None else _device_cc(zs4))
                else:
                    if (
                        selection.row == "torch_math"
                        or len(tried) >= len(ROW_NAMES)
                        or "+" in str(selection.cell or "")
                    ):
                        raise  # A "+" marks a model-specific (`form`) kernel, which has no exact fallback.
                    tried.append(selection.row)
                    cache.setdefault("_stepaside", []).append("%s(%s)" % (selection.row, e.kind))
                    _say_once(
                        cache,
                        "stepaside:%s:%s" % (selection.row, e.kind),
                        "kernels.trimul: in %r mode, kernel %s is unavailable (%s). Falling back to the next kernel."
                        % (selection.word, selection.row, e.kind),
                    )
                if args is not None:
                    cc_, sdt, C_, D_, N_, dn_, sel_kw = args
                    selection = select(cc_, sdt, C_, D_, N_, dn_, **dict(sel_kw, exclude=tuple(tried)))
                    cache[skey] = selection
                    _census_stepaside(cc_, sdt, C_, D_, N_, dn_, sel_kw, selection, cache.get("_stepaside") or [])
                else:
                    prec, _cdt = call_precision(zs4)
                    sdt = (
                        prec.replace("f32z_", "") if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
                    )
                    selection = select(
                        _device_cc(zs4),
                        sdt,
                        C,
                        D,
                        N,
                        dname,
                        word=selection.word,
                        residency=("fp32" if prec.startswith("f32z_") else residency),
                        backward=selection.backward,
                        stack=cache.get("_stack") or stack_word(zs4),
                        tf32=(prec == "tf32"),
                        has_cueq=(True if stock is not None else None),
                        exclude=tuple(tried),
                        batch=int(B),
                        form=((selection.cell or "").partition("+")[2] or None),
                    )
                    _census_stepaside(
                        _device_cc(zs4),
                        sdt,
                        C,
                        D,
                        N,
                        dname,
                        dict(
                            word=selection.word,
                            backward=selection.backward,
                            stack=cache.get("_stack"),
                            residency=("fp32" if prec.startswith("f32z_") else residency),
                            tf32=(prec == "tf32"),
                        ),
                        selection,
                        cache.get("_stepaside") or [],
                    )
    finally:  # Never keep a cast copy of the caller's z past this call.
        release_call_scratch(cache)


def _is_oom(exc):
    return (
        type(exc).__name__ in ("OutOfMemoryError",)
        or "out of memory" in str(exc).lower()
        or "CUDA_ERROR_OUT_OF_MEMORY" in str(exc)
    )


def _inherited_step_aside(selection, exc, tried, cache, cc):
    """Disable a failing kernel chosen from another GPU's table entry, or re-raise `exc`."""
    if (
        isinstance(exc, Refusal)
        or "inherited_cc:unmeasured" not in str(getattr(selection, "reason", "") or "")
        or selection.row in STOCK_ROWS
        or _is_oom(exc)
    ):
        try:
            raise exc
        finally:
            exc = None  # Break a cycle that would keep the interrupted call's tensors alive.
    kind = "stepped_aside:error:%s" % type(exc).__name__
    _TABLE.setdefault("dead_rows", set()).add((selection.row, cc_word(cc)))
    from opt_core.kernels.safe_settings import is_build_failure

    if "build_failed" in str(exc) or is_build_failure(exc):  # Other errors may be temporary, like a time limit.
        _TABLE.setdefault("dead_cells", set()).add((selection.row, selection.cell, cc_word(cc)))
    if selection.row not in tried:
        tried.append(selection.row)
    cache.setdefault("_stepaside", []).append("%s(%s)" % (selection.row, kind))
    _say_once(
        cache,
        "stepaside:%s:%s:%s" % (selection.row, cc_word(cc), kind),
        "kernels.trimul: kernel %s failed to launch on compute capability %s (%s: %s). It is disabled for this "
        "process. Falling back to the next portable kernel."
        % (selection.row, cc_word(cc), type(exc).__name__, str(exc).split(chr(10))[0][:120]),
    )
    return True


def _say_once(cache, key, text):
    said = _TABLE.setdefault("said", set())
    if key in said:
        return
    said.add(key)
    print(text, flush=True)


def _census_stepaside(cc, dtype, c_z, c_hidden, n_tokens, direction, kw, selection, stepaside):
    try:
        key, _word, _inside = _census_key(cc, dtype, c_z, c_hidden, n_tokens, direction, kw, selection.cell)
        last = str(stepaside[-1]) if stepaside else "-(-)"
        row, _, kind = last.partition("(")
        # Truncate, since the fallback list can grow on every call.
        _CENSUS.record(
            "trimul",
            key,
            "named_fallback",
            selection.row,
            cell_id=selection.cell,
            refused="%s:%s" % (row, kind[:-1] if kind.endswith(")") else kind),
            note="stepaside(%s)" % "+".join(str(x).split("(")[0] for x in stepaside[:60]),
        )
    except Exception:  # Statistics must never break a call.
        return


def _serve_proven(selection, z, zs4, mask, dname, weights, residual, eps, cache, config, pad, contract, stock, module):
    """Run a `form` kernel, checking it bitwise against `module` once per shape.

    `module(z, mask)` must return the update (plus z if `residual`) without modifying z.
    """
    import torch

    row = selection.row
    if module is None:
        raise Refusal(
            "prove_needs_module(mode exact+form:prove requires module=<the caller's module callable>)",
            row,
            selection.fallback or "torch_math",
        )
    proofs = cache.setdefault("_form_proofs", {})
    m = mask
    from ...precision.policy import _fp32_state

    key = (
        row, selection.config, str(zs4.device), str(zs4.dtype), tuple(zs4.shape[-3:]), int(weights["w_ap"].shape[0]),
        dname, None if m is None else (str(m.dtype), tuple(m.shape)), str(_autocast_dtype(zs4)), tuple(zs4.stride()),
        bool(residual), _fp32_state(torch)[:2],
    )
    verdict = proofs.get(key)
    if verdict is False:
        raise Refusal(
            "form_proof_failed(shape=%s, output differed from the module in an earlier call)" % (selection.cell,),
            row,
            selection.fallback or "torch_math",
        )
    out = _serve_row(selection, z, zs4, mask, dname, weights, residual, eps, cache, config, pad, contract, stock)
    if verdict is True:
        return out
    ref = module(z, mask)
    ok = (
        isinstance(ref, torch.Tensor)
        and ref.shape == out.shape
        and ref.dtype == out.dtype
        and bool(torch.equal(ref, out))
    )
    proofs[key] = ok
    if not ok:
        if not isinstance(ref, torch.Tensor) or ref.shape != out.shape or ref.dtype != out.dtype:
            why = "module returned %s" % (
                ("%s %s" % (tuple(ref.shape), ref.dtype)) if isinstance(ref, torch.Tensor) else type(ref).__name__
            )
        else:
            why = "max_abs=%.3g" % float((ref.float() - out.float()).abs().max())
        raise Refusal("form_proof_failed(shape=%s;%s)" % (selection.cell, why), row, selection.fallback or "torch_math")
    return out


def _serve_row(selection, z, zs4, mask, dname, weights, residual, eps, cache, config, pad, contract, stock):
    row = selection.row
    w = _w10(weights, row)
    C, D = int(zs4.shape[-1]), int(weights["w_ap"].shape[0])
    # Run first calls through `_PS.padded_call`, which can speed up one-off setup.
    warm = cache.get("_warm")
    if warm is None:
        warm = cache["_warm"] = set()
    wk = (row, str(zs4.device), str(zs4.dtype), C, D)
    if wk not in warm:
        warm.add(wk)
        stock_preload_once()  # Import cuEquivariance now, before the model imports it lazily.
        return _PS.padded_call(
            _dispatch, row, z, mask, dname, w, residual, eps, cache, pad, selection, config, contract, stock, zs4, C
        )
    return _dispatch(row, z, mask, dname, w, residual, eps, cache, pad, selection, config, contract, stock, zs4, C)


def _dispatch(row, z, mask, dname, w, residual, eps, cache, pad, selection, config, contract, stock, zs4, C):
    if row not in STOCK_ROWS and on_another_gpu(z, row in (*NATIVE_ROWS, "esm_v61") and _device_cc(zs4)[0] == 9):
        raise Refusal("another_gpu", row, "torch_math")
    if row == "v4":
        return _serve_v4(z, mask, dname, w, residual, eps, cache, pad, selection.config)
    if row in ("tx_sm90a", "tx_sm90a_exact"):
        return _serve_tx(row, z, mask, dname, w, residual, eps, cache)
    if row == "ef2_fused":
        return _serve_ef2_fused(z, mask, dname, w, residual, eps, cache)
    if row == "esm_v5_fwd":
        return _serve_esm_v5(
            z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config
        )
    if row == "esm_v61":
        return _serve_esm_v61(
            z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config
        )
    if row in NATIVE_ROWS:
        return _serve_native(
            row, z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config,
            word=selection.word,
        )
    if row == "esm_v5_fwd:f32in":
        return _serve_esm_v5_f32in(
            z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config
        )
    if row in ("esm_shapes", "esm_shapes:f32in"):
        return _serve_esm_shapes(
            row, z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config
        )
    if row in ("esm_k1ptr", "esm_k1ptr:f32in"):
        from . import esm_k1ptr as _K1P

        return _K1P.serve(
            row, z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config,
            compute_input, Refusal,
        )
    if row == "of3_form":
        return _serve_of3_form(
            z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config
        )
    if row == "af3t_form":
        return _serve_af3t_form(
            z, mask, dname, w, residual, eps, cache, selection.config if selection.config is not None else config
        )
    if row == "cueq":
        out = _cueq_call(_cueq_fn(stock), z, mask, dname, w, eps, cache)
        return z + out if residual else out
    if row == "torch_math":
        return torch_math(z, mask, direction=dname, weights=w, eps=eps, residual=residual)
    raise ValueError("kernel %r has no code path" % row)


serve = triangle_multiplication

PRELOAD_MODULES = {
    "cueq": ("cuequivariance_torch",),
    "v4": (
        "opt_core.kernels.fpf_trimul_v4.generic",
        "opt_core.kernels.fpf_trimul_v4.kernels",
        "opt_core.kernels.fpf_trimul_v4.cells",
    ),
    "tx_sm90a": ("opt_core.kernels.trimul.tx_sm90a.ops",),
    "tx_sm90a_exact": ("opt_core.kernels.trimul.tx_sm90a.ops",),
    "esm_v5_fwd": ("opt_core.kernels.trimul.esm_v5.route",),
    "esm_v5_fwd:f32in": ("opt_core.kernels.trimul.esm_v5.route",),
    "esm_v61": ("opt_core.kernels.trimul.esm_v61",),
    "native": ("opt_core.kernels.trimul.native",),
    "native_exact": ("opt_core.kernels.trimul.native",),
    "native:f32in": ("opt_core.kernels.trimul.native",),
    "ef2_fused": ("opt_core.kernels.trimul.esm_v5.route",),
    "esm_shapes": ("opt_core.kernels.trimul_esm_shapes",),
    "esm_shapes:f32in": ("opt_core.kernels.trimul_esm_shapes",),
    "esm_k1ptr": ("opt_core.kernels.trimul_esm_shapes", "opt_core.kernels.trimul.esm_k1ptr"),
    "esm_k1ptr:f32in": ("opt_core.kernels.trimul_esm_shapes", "opt_core.kernels.trimul.esm_k1ptr"),
    "of3_form": ("opt_core.kernels.trimul.of3_form",),
    "torch_math": (),
    "of3_form": ("torch", "opt_core.kernels.trimul.of3_form", "opt_core.kernels.ln"),
    "af3t_form": ("torch", "triton", "opt_core.kernels.trimul.af3t_form"),
}


def preload(rows=None, *, stock_libraries=False):
    """Import the modules that the given rows load on first call."""
    import time as _time

    names = []
    for r in ROW_NAMES if rows is None else tuple(rows):
        for m in PRELOAD_MODULES.get(r, ()):
            if m not in names:
                names.append(m)
    if stock_libraries and cueq_present() and "cuequivariance_torch" not in names:
        names.append("cuequivariance_torch")
    out = {}
    for m in names:
        if m.startswith("cuequivariance") and not cueq_present():
            out[m] = "absent"
            continue
        t0 = _time.perf_counter()
        try:
            _PS.import_padded(m)
            out[m] = round(_time.perf_counter() - t0, 3)
        except ImportError as e:
            out[m] = (
                "absent"
                if m.split(".")[0] in str(getattr(e, "name", "") or "")
                else "error:%s" % str(e).split("\n")[0][:60].replace(" ", "_")
            )
        except Exception as e:
            out[m] = "error:%s:%s" % (type(e).__name__, str(e).split("\n")[0][:60].replace(" ", "_"))
    return out


STOCK_PRELOAD_ENV = "OPT_CORE_NO_STOCK_PRELOAD"
STOCK_PRELOAD = {}


def stock_preload_once():
    """Preload cuEquivariance once per process and return the import report."""
    if STOCK_PRELOAD:
        return STOCK_PRELOAD
    try:
        from opt_core.warm import auto_warm

        STOCK_PRELOAD.update(auto_warm("trimul") or {"cuequivariance_torch": "decided"})
    except Exception as e:  # pragma: no cover
        STOCK_PRELOAD["cuequivariance_torch"] = "error:%s" % type(e).__name__
    if not STOCK_PRELOAD:
        STOCK_PRELOAD["cuequivariance_torch"] = "decided"
    return STOCK_PRELOAD
