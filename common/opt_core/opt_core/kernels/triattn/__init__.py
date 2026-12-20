"""Triangle attention dispatcher that picks a kernel from the table in TRIATTN_CELLS.json.

Every kernel follows cuEquivariance's `triangle_attention` calling convention. Shapes: q, k, v
[B, N, H, S, D], bias [B, 1, H, S, S] fp32, mask [B, N, 1, 1, S] bool. For ending-node attention,
the caller transposes the inputs.
"""

import json
import sys
import math
import os
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from ... import cell_census as _CENSUS  # Records which kernels were selected.

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_FILE = os.path.join(HERE, "TRIATTN_CELLS.json")
PREBUILT_DIR = os.path.join(HERE, "cuda_sm90a", "prebuilt")

ROW_NAMES = (
    "k2b", "k2", "flash", "cuda_sm90a", "triattn_native", "exact_headsplit", "triattn_exact", "cueq",
    "ds4sci", "sdpa", "stock",
)
TIER_WORDS = ("fast", "exact", "big")
PEAK_NOISE_MIB = 8.0  # Noise margin for comparing kernels' peak memory in `big` mode.
PEAK_NOISE_FRAC = 0.02
FP32_WORDS = ("tf32", "tf32x3", "ieee")
STOCK_ROWS = ("cueq", "ds4sci", "sdpa", "stock")
NEEDS_STOCK = ("cueq", "ds4sci", "stock", "exact_headsplit", "triattn_exact")
TRITON_ROWS = ("k2b", "k2", "flash")
KERNEL_ROWS = ("k2b", "k2", "flash", "triattn_native", "cuda_sm90a", "triattn_exact")

_ABI_KEY_RE = re.compile(r"^torch\d+\.\d+\.\d+(?:\+[a-z0-9.]+)?-cpython-\d+")
_TORCH_BUILD_RE = re.compile(r"(?:torch)?(\d+\.\d+\.\d+\+[a-z]+\d+)")


def stack_key_candidates(stack: Optional[str], built) -> Optional[List[str]]:
    """Return the prebuilt keys that match `stack`.

    A key names the torch build and Python ABI an extension was compiled for.
    """
    if stack is None:
        return None
    built = sorted(built)
    if _ABI_KEY_RE.match(stack):
        base = re.sub(r"-sm_?\d+a?$", "", stack)
        return [k for k in built if k == stack or re.sub(r"-sm_?\d+a?$", "", k) == base]
    m = _TORCH_BUILD_RE.search(stack)
    if m is None:
        return [k for k in built if k == stack]
    pre = f"torch{m.group(1)}-cpython-"
    return [k for k in built if k.startswith(pre)]


INT32_OFFSET_LIMIT = 2**31  # Triton kernels compute wrong results once a 32-bit offset reaches this.
FWD, FWDBWD = "fwd", "fwdbwd"

_DTYPE_WORDS = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "torch.float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "torch.float32": "fp32",
}
_DIRECTION_WORDS = {
    None: FWD, "fwd": FWD, "forward": FWD, "inference": FWD, "start": FWD, "starting": FWD, "end": FWD, "ending": FWD,
    "outgoing": FWD, "incoming": FWD,
    "bwd": FWDBWD, "fwdbwd": FWDBWD, "fwd+bwd": FWDBWD, "backward": FWDBWD, "grad": FWDBWD, "train": FWDBWD,
}


class Refusal(RuntimeError):
    """Raised when a kernel cannot handle a call.

    `fallback` names the kernel to use instead.
    """

    def __init__(self, kind: str, row: str, fallback: Optional[str], detail: str = ""):
        self.kind, self.row, self.fallback, self.detail = kind, row, fallback, detail
        RuntimeError.__init__(
            self,
            f"triattn kernel {row!r} cannot handle this call: {kind}"
            + (f" ({detail})" if detail else "")
            + (f"; use kernel {fallback!r} instead" if fallback else ""),
        )


class Selection(NamedTuple):
    row: str
    word: str
    cell: Optional[str]
    config: Optional[Dict[str, int]]
    input_precision: Optional[str]
    cls: str
    exact_vs: Optional[str]
    capture_safe: bool  # False if the kernel is unsafe under CUDA graph capture.
    backward: bool
    measured: bool  # False if no timing in the lookup table covers this call and kernel.
    x_stock: Optional[float]
    tested: bool
    reason: str


_TABLE: Optional[Dict[str, Any]] = None


def table() -> Dict[str, Any]:
    """Load TRIATTN_CELLS.json once."""
    global _TABLE
    if _TABLE is None:
        with open(CELLS_FILE, encoding="utf-8") as f:
            _TABLE = json.load(f)
    return _TABLE


def rows() -> Dict[str, Dict[str, Any]]:
    return table()["rows"]


def cells() -> Dict[str, Dict[str, Any]]:
    return table()["cells"]


_STACKS_BUILT: Optional[List[str]] = None
_SELECT_MEMO: Dict[tuple, Any] = {}  # Memoized select() results and raised errors, keyed by call arguments.


def select_cache_clear() -> None:
    """Clear cached selections and install results, for example after adding a prebuilt extension."""
    global _STACKS_BUILT
    _SELECT_MEMO.clear()
    _SEL_CACHE.clear()
    _STACKS_BUILT = None
    _RESOLVE_REFUSED.clear()
    _RESOLVED.clear()
    from . import triattn_native as _CC

    _CC.refresh()


def stacks_built() -> List[str]:
    global _STACKS_BUILT
    if _STACKS_BUILT is None:
        _STACKS_BUILT = (
            sorted(
                d for d in os.listdir(PREBUILT_DIR) if os.path.isfile(os.path.join(PREBUILT_DIR, d, "manifest.json"))
            )
            if os.path.isdir(PREBUILT_DIR)
            else []
        )
    return list(_STACKS_BUILT)


def norm_cc(cc: Union[str, float, Tuple[int, int], List[int]]) -> Tuple[int, int]:
    if isinstance(cc, (tuple, list)):
        return int(cc[0]), int(cc[1])
    s = str(cc).strip()
    if s.startswith("sm_") or s.startswith("sm"):
        s = s[3:] if s.startswith("sm_") else s[2:]
        s = s.rstrip("a")
        return int(s[:-1]), int(s[-1])
    major, _, minor = s.partition(".")
    return int(major), int(minor or 0)


def cc_word(cc) -> str:
    M, m = norm_cc(cc)
    return f"{M}.{m}"


def norm_dtype(dtype) -> str:
    s = str(dtype).strip().lower()
    if s not in _DTYPE_WORDS:
        raise ValueError(f"triattn: dtype {dtype!r} is not one of bf16 / fp16 / fp32")
    return _DTYPE_WORDS[s]


def norm_direction(direction) -> str:
    s = direction if direction is None else str(direction).strip().lower()
    if s not in _DIRECTION_WORDS:
        raise ValueError(
            f"triattn: unknown direction {direction!r}, expected fwd or fwdbwd (starting and ending both count as fwd)"
        )
    return _DIRECTION_WORDS[s]


def size_bucket(n_tokens: int, sizes: Sequence[int]) -> Tuple[Optional[int], bool]:
    """Return (smallest size >= n_tokens, True), else (largest size, False)."""
    if not sizes:
        return None, False
    for s in sorted(sizes):
        if int(n_tokens) <= s:
            return s, True
    return max(sizes), False


def _cell_dtype(dtype: str) -> str:
    return "bf16" if dtype == "fp16" else dtype


def cell_for(
    cc, dtype, head_dim: int, heads: int, n_tokens: int, direction=FWD
) -> Tuple[Optional[str], Optional[Dict[str, Any]], bool, str]:
    """Return (key, entry, measured, note) for the lookup-table entry used for this call."""
    ccw, dt, d = cc_word(cc), _cell_dtype(norm_dtype(dtype)), norm_direction(direction)
    prefix = f"{ccw}|{dt}|D{int(head_dim)}|"
    by_heads: Dict[int, List[int]] = {}
    for key in cells():
        if key.startswith(prefix) and key.endswith("|" + FWD):
            _, _, _, hpart, npart, _ = key.split("|")
            by_heads.setdefault(int(hpart[1:]), []).append(int(npart[3:]))
    if not by_heads:
        return None, None, False, f"no tuned configuration for cc {ccw} {dt} D{head_dim}"
    notes = []
    h = int(heads)
    if h not in by_heads:
        below = [x for x in by_heads if x < h]
        h_use = max(below) if below else min(by_heads)
        notes.append(f"heads {h} not measured, maps to the H{h_use} configuration")
    else:
        h_use = h
    size, inside = size_bucket(int(n_tokens), by_heads[h_use])
    if not inside:
        notes.append(f"{n_tokens} tokens is above the largest measured size {size}")
    if norm_dtype(dtype) == "fp16":
        notes.append("fp16 takes the bf16 configuration")
    if d == FWDBWD:
        notes.append("a backward is required: only rows with backward serve")
    key = f"{ccw}|{dt}|D{int(head_dim)}|H{h_use}|N<={size}|{FWD}"
    return (
        key,
        cells()[key],
        not notes or notes == ["a backward is required: only rows with backward serve"],
        "; ".join(notes),
    )


def int32_offset_terms(
    n_q: int,
    n_k: int,
    head_dim: int,
    *,
    q_pos_stride: int,
    k_pos_stride: int,
    v_pos_stride: int,
    mask_key_stride: int = 0,
    bias_q_stride: int = 0,
    bias_k_stride: int = 0,
) -> Dict[str, int]:
    """Return the largest offsets that the Triton kernels compute in 32-bit arithmetic.

    Transposed views can push these past 2**31, where the kernels give wrong results.
    """
    skp = -(-int(n_k) // 16) * 16
    return {
        "q_pos": (int(n_q) - 1) * int(q_pos_stride) + int(head_dim),
        "k_pos": (int(n_k) - 1) * int(k_pos_stride) + int(head_dim),
        "v_pos": (int(n_k) - 1) * int(v_pos_stride) + int(head_dim),
        "mask_key": (int(n_k) - 1) * abs(int(mask_key_stride)),
        "bias_src": (int(n_q) - 1) * abs(int(bias_q_stride)) + (int(n_k) - 1) * abs(int(bias_k_stride)),
        "bias_staged": int(n_q) * skp,
    }


def int32_offsets_ok(terms: Dict[str, int]) -> Tuple[bool, str]:
    over = [f"{k}={v}" for k, v in terms.items() if int(v) >= INT32_OFFSET_LIMIT]
    return (not over, "ok" if not over else "int32_offset:" + ",".join(over) + ">=2**31")


def position_stride_bound(n_tokens: int, head_dim: int) -> int:
    """Return the largest q/k/v position stride the Triton kernels accept at `n_tokens`."""
    n = max(int(n_tokens) - 1, 1)
    return (INT32_OFFSET_LIMIT - int(head_dim) - 1) // n


def admits(
    row: str,
    cc,
    dtype,
    head_dim: int,
    heads: int,
    n_tokens: int,
    direction=FWD,
    *,
    stack: Optional[str] = None,
    position_stride: Optional[int] = None,
) -> Tuple[bool, str]:
    """Return (ok, reason) saying whether kernel `row` supports this call."""
    if row in _RESOLVE_REFUSED:
        return False, f"install_failed:{_RESOLVE_REFUSED[row]}"
    if row not in ROW_NAMES:
        return False, f"unknown_row:{row}"
    R = rows()[row]
    M, m = norm_cc(cc)
    dt, d = norm_dtype(dtype), norm_direction(direction)
    if d == FWDBWD and R.get("backward") is False:
        return False, "no_backward"
    if row in STOCK_ROWS:
        return True, "ok"
    if row == "exact_headsplit":
        return (True, "ok") if int(heads) > 1 else (False, "single_head")
    if row == "triattn_exact":
        if f"{M}.{m}" not in R["cc"]:
            return False, f"cc {M}.{m}: supported on " + " / ".join(R["cc"]) + " only"
        if dt not in R["dtypes"]:
            return False, f"dtype_{dt}"
        if int(head_dim) not in R["head_dims"]:
            return False, f"head_dim_{head_dim}"
        if n_tokens is not None and int(n_tokens) < int(R.get("min_tokens", 0)):
            return False, f"below_min_tokens_{R.get('min_tokens')}"
        from . import exact_member as _EM

        return _EM.library_gate(R)
    if row in TRITON_ROWS:
        if (M, m) < (8, 0):
            return False, f"cc<8.0:sm_{M}{m}"
        if dt not in R["dtypes"]:
            return False, f"dtype_{dt}"
        if int(head_dim) not in R["head_dims"]:
            return False, f"head_dim_{head_dim}"
        ps = int(head_dim) if position_stride is None else int(position_stride)
        ok, why = int32_offsets_ok(
            int32_offset_terms(n_tokens, n_tokens, head_dim, q_pos_stride=ps, k_pos_stride=ps, v_pos_stride=ps)
        )
        if not ok:
            return False, why
        return True, "ok"
    if row == "cuda_sm90a":
        if f"{M}.{m}" not in R["cc"]:
            return False, f"cc {M}.{m}: built for sm_90a only"
        if dt not in R["dtypes"]:
            return False, f"dtype_{dt}"
        if int(head_dim) not in R["head_dims"]:
            return False, f"head_dim_{head_dim}"
        if int(n_tokens) > int(R["max_tokens"]):
            return False, f"tokens>{R['max_tokens']}"
        cands = stack_key_candidates(stack, stacks_built())
        if cands is not None and not cands:
            return False, f"no_prebuilt:{stack}"
        if cands and cands != [stack]:
            return True, f"prebuilt: any-of {cands}"
        return True, "ok"
    if row == "triattn_native":
        if f"{M}.{m}" not in R["cc"]:
            return False, f"cc {M}.{m}: supported on " + " / ".join(R["cc"]) + " only"
        from . import triattn_native as _CC

        strided = position_stride is not None and int(position_stride) != int(head_dim)
        # Some triattn_native kernels require Gluon.
        gl = _CC.triton_gluon_available() if (stack is not None or (M, m) != (9, 0)) else None
        # A `stack` that names only a torch build matches every prebuilt key for it.
        if stack is not None and not _ABI_KEY_RE.match(stack):
            cands = stack_key_candidates(stack, _CC.stacks_built().keys())
            if not cands:
                ok0, why0 = _CC.admits(
                    dt, int(head_dim), int(n_tokens), key=None, strided=strided, triton_gluon=gl, cc=(M, m)
                )
                return (
                    (False, f"no_prebuilt:{_CC.ACTIVE_PKG}@{stack}")
                    if ok0
                    and (M, m) == (9, 0)
                    and _CC.route_kind(dt, int(head_dim), int(n_tokens), strided).startswith("ext:")
                    else (ok0, why0)
                )
            verdicts = [
                (k, _CC.admits(dt, int(head_dim), int(n_tokens), key=k, strided=strided, triton_gluon=gl, cc=(M, m)))
                for k in cands
            ]
            oks = [k for k, (ok_, _w) in verdicts if ok_]
            if oks:
                return True, (
                    f"prebuilt: any-of {oks}" if verdicts[0][1][1].startswith("prebuilt") else verdicts[0][1][1]
                )
            return verdicts[0][1]
        return _CC.admits(dt, int(head_dim), int(n_tokens), key=stack, strided=strided, triton_gluon=gl, cc=(M, m))
    return False, f"unknown_row:{row}"  # pragma: no cover


def _fallback_for(
    row: str,
    cell: Optional[Dict[str, Any]],
    args,
    stack,
    position_stride: Optional[int] = None,
    exclude: Sequence[str] = (),
) -> str:
    """Return the first usable fallback kernel for `row`, or cueq if none.

    Candidates are `row`'s listed fallback, then the table entry's `fast_order`.
    """
    cand = []
    fb = rows().get(row, {}).get("fallback")
    if fb:
        cand.append(fb)
    if cell:
        cand += [r.split("@")[0] for r in cell.get("fast_order", []) if r.split("@")[0] != row]
    for r in cand:
        if r in exclude:
            continue
        if r in STOCK_ROWS or admits(r, *args, stack=stack, position_stride=position_stride)[0]:
            return r
    return "cueq"


def _config_word(word: str, cc=None) -> Tuple[str, Optional[Dict[str, int]], str]:
    """Split a setting like 'k2b@m128r2' into (kernel, launch config, note)."""
    if "@" not in word:
        return word, None, ""
    if word.startswith("triattn_native@"):
        from . import triattn_native as _CC

        ver = word.split("@", 1)[1]
        ok, why = _CC.honours(ver, norm_cc(cc) if cc is not None else None)
        if not ok:
            raise Refusal(
                f"pkg_version:{why}", "triattn_native", rows().get("triattn_native", {}).get("fallback", "cuda_sm90a")
            )
        return "triattn_native", None, f"package {ver}" + ("" if str(ver) == str(_CC.ACTIVE_PKG) else f" ({why})")
    cw = table()["words"]["config_words"]
    if word not in cw:
        raise Refusal(f"unknown_config_word:{word}", word.split("@")[0], word.split("@")[0])
    return word.split("@")[0], dict(cw[word]["config"]), cw[word].get("evidence", "")


_RESOLVE_REFUSED: Dict[str, str] = {}  # Kernels that failed to install during selection, with the reason.
_RESOLVED: Dict[str, dict] = {}  # Install reports of kernels loaded during selection.


def _install_at_resolve(row: str) -> Optional[str]:
    """Load and check a kernel once, when select() first picks it.

    Returns the failure reason, or None if loading succeeded or was skipped.
    """
    if row in _RESOLVED or row in _RESOLVE_REFUSED or row not in ("triattn_native", "cuda_sm90a", "triattn_exact"):
        return _RESOLVE_REFUSED.get(row)
    torch = sys.modules.get("torch")
    if torch is None or not hasattr(torch, "cuda") or not torch.cuda.is_available():
        return None
    import time as _time

    t0 = _time.perf_counter()
    rep: dict = {}
    try:
        if row == "triattn_native":
            from . import triattn_native as _CC

            r = _CC.install()
            rep = {"verdict_cache": r.get("verdict_cache"), "install_s": r.get("install_s")}
        elif row == "cuda_sm90a":
            from . import cuda_sm90a as _CS

            r = _CS.install()
            rep = {"route": r.get("route")}
        elif row == "triattn_exact":
            from . import exact_member as _EM

            r = _READY["triattn_exact"] = _EM.install()
            rep = {k_: r.get(k_) for k_ in ("probe", "route", "backend", "prepare_s", "cache_dir", "proven_cells")}
    except Exception as e:  # Reject the kernel for this process, but re-raise out-of-memory errors.
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        return f"{type(e).__name__}:{str(e)[:120]}"
    rep["seconds"] = round(_time.perf_counter() - t0, 3)
    _RESOLVED[row] = rep
    return None


def select(
    cc,
    dtype,
    head_dim: int,
    heads: int,
    n_tokens: int,
    direction=FWD,
    *,
    word: str,
    prefer: Optional[Sequence[str]] = None,
    stack: Optional[str] = None,
    config: Optional[Dict[str, int]] = None,
    position_stride: Optional[int] = None,
    form: Optional[str] = None,
    exact_stack: Optional[str] = None,
    lib: Optional[str] = None,
) -> Selection:
    """Select a kernel for this call, or raise `Refusal`.

    `word` is a kernel name, a kernel setting such as 'k2b@m128r2', a mode (`fast`, `exact` or
    `big`) or an fp32 precision.
    """
    try:
        key = (
            tuple(norm_cc(cc)), str(dtype), int(head_dim), int(heads), int(n_tokens), str(direction), word,
            tuple(prefer) if prefer else None, stack, tuple(sorted((config or {}).items())) or None,
            None if position_stride is None else int(position_stride), form, exact_stack, lib,
        )
    except (TypeError, ValueError, Refusal):
        key = None  # Skip the cache so the uncached path raises the proper error.
    if key is not None:
        hit = _SELECT_MEMO.get(key)
        if hit is not None:
            if isinstance(hit, Selection):
                return hit
            raise Refusal(*hit)
    try:
        sel = _select_uncached(
            cc,
            dtype,
            head_dim,
            heads,
            n_tokens,
            direction,
            word=word,
            prefer=prefer,
            stack=stack,
            config=config,
            position_stride=position_stride,
            form=form,
            exact_stack=exact_stack,
            lib=lib,
        )
        failed = _install_at_resolve(sel.row)
        if failed:
            _RESOLVE_REFUSED[sel.row] = failed
            base_ = str(word).split("@")[0]
            if base_ in ROW_NAMES:  # An explicitly named kernel that failed to load is rejected.
                raise Refusal(
                    f"install_failed:{failed}",
                    sel.row,
                    _fallback_for(
                        sel.row,
                        cells().get(sel.cell) if sel.cell else None,
                        (cc, dtype, head_dim, heads, n_tokens, direction),
                        stack,
                        position_stride,
                    ),
                )
            sel = _select_uncached(
                cc,
                dtype,
                head_dim,
                heads,
                n_tokens,
                direction,
                word=word,
                prefer=prefer,
                stack=stack,
                config=config,
                position_stride=position_stride,
                form=form,
                exact_stack=exact_stack,
                lib=lib,
            )
    except Refusal as r:
        if key is not None and len(_SELECT_MEMO) < 4096:
            _SELECT_MEMO[key] = (r.kind, r.row, r.fallback, r.detail)
        _census(
            cc, dtype, head_dim, heads, n_tokens, direction, word,
            stack if exact_stack is None else exact_stack, form, None, r,
        )
        raise
    if key is not None and len(_SELECT_MEMO) < 4096:
        _SELECT_MEMO[key] = sel
    _census(
        cc, dtype, head_dim, heads, n_tokens, direction, word,
        stack if exact_stack is None else exact_stack, form, sel, None,
    )
    return sel


# Parse the first skipped kernel in a selection reason, preferring one that failed to load.
_PASSED_RE = re.compile(r"""passed over \[(?:.*?(?=['"]\w+:install_failed:))?['"]([^'"\]]+?):(.*?)['"](?:, ['"]|\])""")


def _census(cc, dtype, head_dim, heads, n_tokens, direction, word, stack, form, sel, refusal) -> None:
    """Record the outcome of a select() call in `cell_census`."""
    try:
        ckey, _cell, measured, note = cell_for(cc, dtype, head_dim, heads, n_tokens, direction)
        inside = False
        if ckey:
            try:
                inside = int(n_tokens) <= int(ckey.split("|")[4][3:])
            except (IndexError, ValueError):
                inside = False
        key = dict(
            cc=cc_word(cc),
            stack=stack,
            dtype=norm_dtype(dtype),
            shape="D%sH%s" % (int(head_dim), int(heads)),
            bucket=_CENSUS.bucket_word(n_tokens, ckey, inside),
            form=norm_direction(direction) + (("+" + str(form)) if form else ""),
            word=word,
        )
        if refusal is not None:
            _CENSUS.record(
                "triattn",
                key,
                "named_fallback",
                "caller:%s" % (refusal.fallback or "-"),
                cell_id=ckey,
                refused="%s:%s" % (refusal.row or word, refusal.kind),
                note="raised",
            )
            return
        base = str(word).split("@")[0]
        if base in ROW_NAMES:
            _CENSUS.record("triattn", key, "opt_in", sel.row, cell_id=ckey, note="" if measured else note)
            return
        m = _PASSED_RE.search(sel.reason or "")
        if INHERITED_CC in (sel.reason or ""):
            _CENSUS.record(
                "triattn",
                key,
                "inherited",
                sel.row,
                cell_id=sel.cell,
                note="%s(from %s)%s"
                % (
                    INHERITED_CC,
                    donor_cc(cc, dtype, head_dim, heads),
                    ";partial_cc" if cc_word(cc) in measured_ccs() else "",
                ),
            )
        elif m is not None:
            _CENSUS.record(
                "triattn", key, "named_fallback", sel.row, cell_id=ckey, refused="%s:%s" % (m.group(1), m.group(2))
            )
        elif ckey is None:
            _CENSUS.record("triattn", key, "inherited", sel.row, cell_id=None, note="family:none(%s)" % note)
        elif not measured:
            why = [
                (
                    "guard:heads(%s)"
                    if p.startswith("heads")
                    else "guard:dtype(%s)"
                    if p.startswith("fp16")
                    else "beyond_measured(%s)"
                    if "above the largest" in p
                    else "%s"
                )
                % p
                for p in str(note).split("; ")
                if p and not p.startswith("a backward")
            ]
            _CENSUS.record("triattn", key, "inherited", sel.row, cell_id=ckey, note=";".join(why))
        elif sel.row in STOCK_ROWS:
            _CENSUS.record("triattn", key, "stock", sel.row, cell_id=ckey)
        else:
            _CENSUS.record("triattn", key, "cell_hit", sel.row, cell_id=ckey)
    except Exception:  # Recording statistics must never break a selection.
        return


def vouch_keys(row: str, exact_stack: Optional[str]) -> List[str]:
    """Return the keys under which `row` may be recorded as bit-exact on `exact_stack`."""
    if not exact_stack:
        return []
    builds = rows().get(row, {}).get("ops_builds")
    if not builds:
        return [str(exact_stack)]
    from . import exact_member as _EM

    found = _EM.ops_distribution()
    live = [found[1]] if found else [str(b) for b in builds]
    parts = str(exact_stack).split("|")
    if len(parts) < 3:
        return [str(exact_stack)]
    return ["|".join(parts[:2] + [parts[2] + "+" + b] + parts[3:]) for b in live]


def vouched(row: str, cell, exact_stack: Optional[str]) -> bool:
    """Return whether `row` is recorded as bit-exact on `exact_stack`."""
    listed = ((cell or {}).get("vouched_on") or {}).get(row) or rows().get(row, {}).get("vouched_on") or []
    return any(k in listed for k in vouch_keys(row, exact_stack))


def exact_floor_for(cell, stack: Optional[str]) -> Optional[dict]:
    ef = (cell or {}).get("exact_floor") or {}
    if not ef or not stack:
        return None
    st = str(stack)
    for build, rec in ef.items():
        b = str(build).replace("torch", "")
        if re.search(r"(?<![0-9.])" + re.escape(b) + r"(?![0-9])", st.replace("torch", "")):
            out = dict(rec)
            out["stack"] = build
            return out
    return None


def cell_peaks(cell) -> Dict[str, float]:
    pm = (cell or {}).get("peak_mib") or {}
    rows_ = pm.get("rows")
    if not rows_ and isinstance(pm.get("at"), dict) and pm["at"]:
        size = max(pm["at"], key=lambda s_: int(str(s_).split("/")[0]) if str(s_).split("/")[0].isdigit() else -1)
        rows_ = pm["at"][size]
    out: Dict[str, float] = {}
    for name, v in (rows_ or {}).items():
        if not isinstance(v, (int, float)) or "(" in str(name):
            continue
        base = str(name).split("@")[0].split(":")[0]
        out[base] = min(float(v), out.get(base, float("inf")))
    return out


def peak_exceeds_stock(cell, row: str) -> Optional[str]:
    """Return why `row`'s peak memory is too high, else None.

    Too high means above upstream's and k2b's peaks plus a noise margin.
    """
    peaks = cell_peaks(cell)
    stock = _stock_of(cell)
    sp = peaks.get(stock, peaks.get("cueq"))
    rp = peaks.get(str(row).split("@")[0])
    if sp is None or rp is None:
        return None
    ref, refname = sp, stock
    kp = peaks.get("k2b")
    if kp is not None and kp > ref:
        ref, refname = kp, "k2b"
    if rp > ref + max(PEAK_NOISE_MIB, PEAK_NOISE_FRAC * ref):
        return f"{rp:g} MiB > {refname} {ref:g} MiB"
    return None


def measured_ccs() -> List[str]:
    return sorted({k.split("|")[0] for k in cells()}, key=lambda w: tuple(int(x) for x in w.split(".")))


def group_measured(ccw: str, dtype, head_dim: int, heads: int) -> bool:
    prefix = f"{ccw}|{_cell_dtype(norm_dtype(dtype))}|D{int(head_dim)}|H{int(heads)}|"
    return any(k.startswith(prefix) for k in cells())


def donor_cc(cc, dtype=None, head_dim: Optional[int] = None, heads: Optional[int] = None) -> Optional[str]:
    """Return the compute capability to borrow table entries from when `cc` has none for this dtype and shape."""
    M, m = norm_cc(cc)
    me = cc_word(cc)
    cols = [c for c in measured_ccs() if c != me and (dtype is None or group_measured(c, dtype, head_dim, heads))]
    below = [c for c in cols if tuple(int(x) for x in c.split(".")) <= (M, m)]
    return below[-1] if below else (cols[0] if cols else None)


INHERITED_CC = "inherited_cc:unmeasured"
# Maps (cc, kernel) to the exception name for kernels that failed in _serve_inherited().
_DEAD_INHERITED: Dict[Tuple[str, str], str] = {}


def inherited_row_dead(cc, row: str) -> Optional[str]:
    return _DEAD_INHERITED.get((cc_word(cc), str(row).split("@")[0]))


def _inherit_unmeasured_cc(base, word, args, stack, position_stride, form, prefer) -> "Selection":
    """Select a kernel from another compute capability's table entry when this GPU has none.

    `fast` and `big` use only portable Triton kernels. `exact` uses the upstream op.
    """
    cc, dtype, head_dim, heads, n_tokens, direction = args
    ccw, donor = cc_word(cc), donor_cc(cc, dtype, head_dim, heads)
    dkey, dcell, _dm, dnote = (
        cell_for(donor, dtype, head_dim, heads, n_tokens, direction) if donor else (None, None, False, "")
    )
    partial = ccw in measured_ccs()
    tag = (
        f"{INHERITED_CC} (cc {ccw} has no tuned configuration for {_cell_dtype(norm_dtype(dtype))} "
        f"D{int(head_dim)} H{int(heads)}"
        + (
            "; partial_cc: it has tuned configurations for other shapes"
            if partial
            else "; no tuned configurations for this cc"
        )
        + f"; using the cc {donor} configurations"
        + (f", configuration {dkey}" if dkey else "")
        + ")"
    )
    if base == "exact":
        stock = _stock_of(dcell) if dcell else "cueq"
        return _selection(
            stock, word, dkey, dcell, None, None, False, args,
            f"mode exact; {tag}: no exact kernel verified on cc {ccw}, using the library op {stock}",
        )
    order: List[str] = []
    if dcell:
        order = list(dcell.get("fast_order") or [])
        strided = position_stride not in (None, int(head_dim))
        fr = (dcell.get("forms") or {}).get(form) if form else None
        if isinstance(fr, dict):
            lay = fr.get("strided" if strided else "contiguous") or {}
            order = list(lay.get("fast_order") or order)
        elif strided and isinstance(dcell.get("strided"), dict):
            order = list(dcell["strided"].get("fast_order") or order)
    if prefer:
        order = [str(r) for r in prefer] + order
    cands: List[Tuple[str, Optional[str]]] = []
    skipped: List[str] = []
    for name in order + list(TRITON_ROWS):
        rname = str(name).split("@")[0]
        ipx = None
        if ":" in rname:
            rname, ipx = rname.split(":", 1)
            if ipx not in FP32_WORDS:
                ipx = None
        if rname in TRITON_ROWS:
            if (rname, ipx) not in cands:
                cands.append((rname, ipx))
        elif rname not in STOCK_ROWS and rname in ROW_NAMES and rname not in skipped:
            skipped.append(rname)
    passed: List[str] = []
    for rname, ipx in cands:
        dead = _DEAD_INHERITED.get((ccw, rname))
        if dead:
            passed.append(f"{rname}:stepped_aside:error:{dead}")
            continue
        ok, why = admits(rname, *args, stack=stack, position_stride=position_stride)
        if not ok:
            passed.append(f"{rname}:{why}")
            continue
        if base == "big" and dcell is not None:
            pk = peak_exceeds_stock(dcell, rname)
            if pk:
                passed.append(f"{rname}:peak:{pk}")
                continue
        why_ = (
            f"mode {base}; {tag}: portable Triton kernels only, using {rname} with its default launch configuration"
            + (f"; architecture-specific kernels {skipped} skipped" if skipped else "")
            + (f"; passed over {passed}" if passed else "")
            + (f"; {dnote}" if dnote else "")
        )
        return _selection(rname, word, dkey, dcell, None, ipx, False, args, why_)
    raise Refusal(f"no_cell:cc={ccw}", base, "cueq", f"{tag}: no portable Triton kernel supports this call ({passed})")


def _select_uncached(
    cc,
    dtype,
    head_dim: int,
    heads: int,
    n_tokens: int,
    direction=FWD,
    *,
    word: str,
    prefer: Optional[Sequence[str]] = None,
    stack: Optional[str] = None,
    config: Optional[Dict[str, int]] = None,
    position_stride: Optional[int] = None,
    form: Optional[str] = None,
    exact_stack: Optional[str] = None,
    lib: Optional[str] = None,
) -> Selection:
    if not isinstance(word, str) or not word:
        raise TypeError(
            "triattn.select: word= is required (a kernel name, 'fast', 'exact', or an fp32 precision option)"
        )
    dt, d = norm_dtype(dtype), norm_direction(direction)
    args = (cc, dtype, head_dim, heads, n_tokens, direction)
    key, cell, measured, note = cell_for(*args)
    ip: Optional[str] = None
    w = word
    if w in FP32_WORDS:
        if dt != "fp32":
            raise Refusal(f"fp32_word_on_{dt}", w, None, "tf32 / tf32x3 / ieee apply to fp32 inputs only")
        ip = w
        fp = (cell or {}).get("fp32_words", {}).get(w, {})
        w = "flash" if w in ("tf32x3", "ieee") else str(fp.get("row", "k2b"))
        if w not in ROW_NAMES:
            w = "k2b"
    base, cfg, cfg_note = _config_word(w, cc) if w not in TIER_WORDS else (w, None, "")
    if config is not None:
        cfg = dict(config)
    if base in ROW_NAMES:
        ok, why = admits(base, *args, stack=stack, position_stride=position_stride)
        if not ok:
            same = TRITON_ROWS if why.startswith("int32_offset") else ()
            raise Refusal(
                why,
                base,
                _fallback_for(base, cell, args, stack, position_stride, exclude=same),
                "32-bit offsets would overflow. Pass contiguous [B, N, H, S, D] operands or use the fallback kernel"
                if same
                else "",
            )
        if exact_stack is not None and rows().get(base, {}).get("class") == "exact":
            if not vouched(base, cell, exact_stack):
                listed = ((cell or {}).get("vouched_on") or {}).get(base) or rows()[base].get("vouched_on") or []
                raise Refusal(f"exact_vouch_not_recorded:{exact_stack}", base, _stock_of(cell), f"verified on {listed}")
        return _selection(
            base,
            word,
            key,
            cell,
            cfg,
            ip if base == "flash" else None,
            measured,
            args,
            _reason(
                base, cell, key, note, "requested kernel" + (f"; setting {w}: {cfg_note[:80]}" if cfg_note else "")
            ),
        )
    if base not in TIER_WORDS:
        raise Refusal(
            f"unknown_word:{word}",
            str(word),
            None,
            f"valid options: kernels {ROW_NAMES}, modes {TIER_WORDS}, fp32 precisions {FP32_WORDS}, settings "
            f"{tuple(table()['words']['config_words'])}",
        )
    # No table entry for this cc, dtype and shape: borrow another cc's entry.
    if not group_measured(cc_word(cc), dtype, head_dim, heads) and donor_cc(cc, dtype, head_dim, heads) is not None:
        return _inherit_unmeasured_cc(base, word, args, stack, position_stride, form, prefer)
    # Raise if the nearest entry is for another head count or dtype.
    for part in str(note).split("; "):
        if part.startswith("heads ") and " not measured" in part:
            raise Refusal(
                f"no_cell:heads={int(heads)}",
                base,
                _stock_of(cell),
                f"modes support only tuned (cc, dtype, head_dim, heads) configurations ({part}). Pass a kernel name "
                "to run at this head count",
            )
        if part.startswith("fp16 takes"):
            raise Refusal(
                "no_cell:dtype=fp16",
                base,
                _stock_of(cell),
                "modes support only tuned dtypes (no fp16 configuration). Pass a kernel name to run fp16",
            )
    no_row = None
    if cell is None and not prefer:
        whys = {r: admits(r, *args, stack=stack, position_stride=position_stride) for r in KERNEL_ROWS}
        admitted = [r for r, (ok_, _w) in whys.items() if ok_]
        if admitted:
            raise Refusal(
                f"no_cell:{_cell_dtype(norm_dtype(dtype))}_D{int(head_dim)}",
                base,
                "cueq",
                f"modes support only tuned configurations. Kernels {admitted} support this call if named explicitly",
            )
        hd = all("head_dim" in _w for ok_, _w in whys.values())
        no_row = (
            f"no_row:head_dim{int(head_dim)}" if hd else "no_row:" + "|".join(sorted({_w for ok_, _w in whys.values()}))
        )
    if base in ("fast", "big"):
        strided = (
            position_stride is not None
            and int(position_stride) != int(head_dim)
            and cell is not None
            and "strided" in cell
        )
        formrec = (cell or {}).get("forms", {}).get(form) if form else None
        formrec = (formrec or {}).get("strided" if strided else "contiguous") if formrec else None
        cands = (
            list(prefer)
            if prefer
            else list(
                (formrec if formrec else cell["strided"] if strided else (cell or {})).get(
                    "fast_order", ["k2b", "cueq"]
                )
            )
        )
        libmap = (cell or {}).get("fast_by_lib") or {}
        if lib and not prefer and not formrec and not strided and lib in libmap:
            cands = list(libmap[lib].get("fast_order") or cands)
            note = (note + "; " if note else "") + f"fast_by_lib[{lib}] ({libmap[lib].get('column', '?')})"
    else:
        cands = [
            r
            for r in (list(prefer) if prefer else [(cell or {}).get("exact", "cueq"), "cueq"])
            if r in STOCK_ROWS or rows().get(r, {}).get("class") == "exact"
        ]
        floor = exact_floor_for(cell, exact_stack or stack)
        if floor and int(n_tokens) < int(floor["below_tokens"]) and not prefer:
            cands = [floor.get("row") or _stock_of(cell)]
            note = (
                note + "; " if note else ""
            ) + f"exact mode on {floor['stack']} uses {cands[0]} below {floor['below_tokens']} tokens"
        if not cands:
            raise Refusal(
                "prefer_has_no_exact_row", "exact", (cell or {}).get("exact", "cueq"), f"prefer={tuple(prefer or ())}"
            )
    refused = []
    for rw in cands:
        r = rw
        if isinstance(rw, str) and "@" in rw:
            try:
                r = _config_word(rw, cc)[0]
            except Refusal as e_:
                refused.append(f"{rw}:{e_.kind}")
                continue
        if r not in ROW_NAMES:
            refused.append(f"{r}:unknown_row")
            continue
        ok, why = admits(r, *args, stack=stack, position_stride=position_stride)
        if ok and base == "big" and cell is not None and r not in STOCK_ROWS:
            over = peak_exceeds_stock(cell, r)
            if over:
                refused.append(f"{r}:peak:{over}")
                continue
        if ok and exact_stack is not None and rows().get(r, {}).get("class") == "exact":
            if not vouched(r, cell, exact_stack):
                refused.append(f"{r}:exact_vouch_not_recorded:{exact_stack}")
                continue
        if ok:
            passed = refused + ([no_row] if no_row else [])
            why_this = (
                f"mode {base}"
                + (f" among prefer={tuple(prefer)}" if prefer else "")
                + (f"; passed over {passed}" if passed else "")
                + (f"; {why}" if str(why).startswith("prebuilt: any-of") else "")
                + (
                    f"; exact output verified on {exact_stack}"
                    if exact_stack and rows().get(r, {}).get("class") == "exact"
                    else ""
                )
            )
            if cfg is None and cell is not None:  # Default to the table entry's tuned launch config.
                tuned = (cell.get("tuned") or {}).get(r)
                if tuned and int(args[4]) >= int(tuned.get("n_floor", 0)):
                    cfg = dict(tuned["config"])
                    note = (
                        note + "; " if note else ""
                    ) + f"tuned launch configuration {tuned.get('config_word', '')} (n_floor {tuned.get('n_floor', 0)})"
            return _selection(r, word, key, cell, cfg, None, measured, args, _reason(r, cell, key, note, why_this))
        refused.append(f"{r}:{why}")
    raise Refusal("no_candidate_admitted", base, "cueq", "; ".join(refused))


def _selection(row, word, key, cell, cfg, ip, measured, args, reason) -> Selection:
    R = rows()[row]
    x = None
    if cell and row not in STOCK_ROWS:
        xr = row if ip in (None, "tf32") else f"flash:{ip}"
        x = cell.get("x_stock", {}).get(xr)
        if x is None and row == "triattn_native":
            from . import triattn_native as _CC

            x = cell.get("x_stock", {}).get(f"triattn_native@{_CC.ACTIVE_PKG}")
            if x is None:
                for ver, on in _CC.HONOURED.get(_CC.ACTIVE_PKG, {}).items():
                    if tuple(norm_cc(key.split("|")[0])) in on and f"triattn_native@{ver}" in cell.get("x_stock", {}):
                        x = cell["x_stock"][f"triattn_native@{ver}"]
                        break
    tested = True
    if row == "exact_headsplit":
        tested = cc_word(args[0]) in R.get("tested_cc", [])
    backward = R.get("backward")
    exact_vs = (str(R.get("exact_vs", "")).split(" ")[0] or None) if R["class"] == "exact" else None
    return Selection(
        row=row,
        word=word,
        cell=key,
        config=cfg,
        input_precision=ip,
        cls=R["class"],
        exact_vs=exact_vs,
        capture_safe=bool(R.get("capture_safe", True)),
        backward=backward is True or (isinstance(backward, str) and row == "exact_headsplit"),
        measured=bool(measured and cell is not None and (row in STOCK_ROWS or x is not None)),
        x_stock=x,
        tested=tested,
        reason=reason,
    )


def _reason(row, cell, key, note, why) -> str:
    parts = [why]
    if key:
        parts.append(f"configuration {key}: fast={cell.get('fast')} exact={cell.get('exact')}")
        for role, text in (cell.get("parity") or {}).items():
            if text.split(" ")[0] == row:
                parts.append(f"parity ({role}): {text}")
    if note:
        parts.append(note)
    return "; ".join(parts)


def describe(sel: Selection) -> str:
    """Return a one-line summary of a selection for logging."""
    bits = [f"row={sel.row}", f"word={sel.word}", f"class={sel.cls}"]
    if sel.exact_vs:
        bits.append(f"exact_vs={sel.exact_vs}")
    if sel.input_precision:
        bits.append(f"ip={sel.input_precision}")
    if sel.config:
        bits.append("config=" + ",".join(f"{k}{v}" for k, v in sel.config.items()))
    bits.append(f"cell={sel.cell or '-'}")
    bits.append(f"measured={'yes' if sel.measured else 'no'}")
    if sel.x_stock is not None:
        bits.append(f"x_stock={sel.x_stock}")
    if not sel.capture_safe:
        bits.append("capture_safe=NO")
    if not sel.tested:
        bits.append("tested_cc=NO")
    return " ".join(bits)


def coverage(cc, shapes: Sequence[Tuple[str, int, int]], sizes: Sequence[int] = (400, 800, 1200)) -> Dict[str, str]:
    out = {}
    for dt, D, H in shapes:
        for n in sizes:
            key, cell, measured, note = cell_for(cc, dt, D, H, n)
            tag = f"{cc_word(cc)}|{dt}|D{D}|H{H}|N{n}"
            if cell is None:
                out[tag] = f"n/a: {note}"
            else:
                out[tag] = f"{key} fast={cell['fast']} exact={cell['exact']}" + ("" if measured else f" ({note})")
    return out


_HS_WRAPPED: Dict[int, Any] = {}
_READY: Dict[str, Any] = {}
_SEL_CACHE: Dict[tuple, Selection] = {}


def _tensor_facts(q, k):
    import torch

    dt = q.dtype
    if torch.is_autocast_enabled():
        dt = torch.get_autocast_dtype("cuda")
    dtype = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}.get(dt, str(dt))
    cc = torch.cuda.get_device_capability(q.device) if q.is_cuda else (0, 0)
    heads = int(q.shape[-3]) if q.dim() >= 3 else 1
    direction = FWDBWD if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad) else FWD
    return cc, dtype, int(q.shape[-1]), heads, int(k.shape[-2]), direction


def _pos_stride(x) -> int:
    """Return an operand's position stride as the Triton kernels will see it."""
    return int(x.shape[-1]) if x.stride(-1) != 1 else int(x.stride(-2))


def _tensor_offset_terms(q, k, v, bias, mask) -> Dict[str, int]:
    n_q, n_k, d = int(q.shape[-2]), int(k.shape[-2]), int(q.shape[-1])
    mks = (
        int(mask.stride(-1))
        if (mask is not None and hasattr(mask, "stride") and mask.dim() >= 1 and mask.shape[-1] == n_k)
        else 0
    )
    bq = int(bias.stride(-2)) if bias.dim() >= 2 else 0
    bk = int(bias.stride(-1)) if bias.dim() >= 1 else 0
    return int32_offset_terms(
        n_q,
        n_k,
        d,
        q_pos_stride=_pos_stride(q),
        k_pos_stride=_pos_stride(k),
        v_pos_stride=_pos_stride(v),
        mask_key_stride=mks,
        bias_q_stride=bq,
        bias_k_stride=bk,
    )


def _stock_of(cell) -> str:
    order = (cell or {}).get("fast_order") or []
    return order[-1] if order and order[-1] in STOCK_ROWS else "cueq"


def exact_stack_key(cc=None) -> str:
    """Return the `exact_stack` key for this GPU, torch version and cuEquivariance version."""
    import sys as _sys

    try:  # If detection fails, the key matches no bit-exact record, so exact mode falls back to upstream.
        import torch

        M, m = norm_cc(cc if cc is not None else tuple(torch.cuda.get_device_capability()))
        tv = str(torch.__version__)
    except (ImportError, AttributeError, RuntimeError, AssertionError, TypeError, ValueError):
        try:
            M, m = norm_cc(cc) if cc is not None else ("?", "?")
        except (AttributeError, TypeError, ValueError):
            M, m = "?", "?"
        tv = "?"
    lib = getattr(_sys.modules.get("cuequivariance_torch"), "__version__", None)
    if lib is None:
        try:
            from importlib import metadata as _md

            lib = _md.version("cuequivariance-torch")
        except (ImportError, LookupError, ValueError):
            lib = "none"
    tag = device_tag(f"{M}.{m}") if tv != "?" else ""
    return f"{M}.{m}|torch{tv}|cueq{lib}" + (f"|{tag}" if tag else "")


def stock_lib_key() -> Optional[str]:
    """Return 'cueq<version>' for the installed cuEquivariance, or None."""
    import sys as _sys

    lib = getattr(_sys.modules.get("cuequivariance_torch"), "__version__", None)
    if lib is None:
        try:
            from importlib import metadata as _md

            lib = _md.version("cuequivariance-torch")
        except (ImportError, LookupError, ValueError):
            return None
    return f"cueq{lib}"


def device_tag(ccw: Optional[str] = None, name: Optional[str] = None) -> str:
    """Return the GPU tag used in exact_stack_key(), or '' on a reference GPU or with no GPU."""
    dt = (table().get("words", {}).get("exact_vouch") or {}).get("device_tags") or {}
    if name is None:
        try:
            import torch

            if not torch.cuda.is_available():
                return ""
            name = str(torch.cuda.get_device_name())
        except (ImportError, AttributeError, RuntimeError, AssertionError, TypeError, ValueError):
            return ""
    refs = dt.get("reference_devices") or {}
    if ccw is not None and name in (refs.get(str(ccw)) or []):
        return ""
    if ccw is None and any(name in v for v in refs.values()):
        return ""
    tags = dt.get("tags") or {}
    if name in tags:
        return str(tags[name])
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", name).strip("_")[:40] or "device"


def _route(name: str):
    from opt_core.attn.pair_fused import _carried

    return _carried(name)


def warm(
    rows: Sequence[str] = ("triattn_native",), shapes: Sequence[Tuple[int, int, int]] = (), stock=None
) -> Dict[str, Any]:
    """Warm up the given kernels and return a status report for each."""
    import time as _time

    out: Dict[str, Any] = {}
    for row in rows:
        t0 = _time.perf_counter()
        rec: Dict[str, Any] = {}
        try:
            if row.split("@")[0] == "triattn_native":
                from . import triattn_native as _CC

                rec["report"] = _CC.warm(tuple(shapes))
            elif row == "cuda_sm90a":
                from . import cuda_sm90a as _C

                if "cuda_sm90a" not in _READY:
                    _READY["cuda_sm90a"] = _C.install()
                rec["report"] = {k_: _READY["cuda_sm90a"].get(k_) for k_ in ("route", "prebuilt", "stack_key")}
            elif row == "triattn_exact":
                from . import exact_member as _EM

                if "triattn_exact" not in _READY:
                    _READY["triattn_exact"] = _EM.install()
                rec["report"] = {
                    k_: _READY["triattn_exact"].get(k_)
                    for k_ in ("probe", "route", "backend", "prepare_s", "cache_dir", "proven_cells")
                }
            elif row in TRITON_ROWS and shapes:
                import torch

                for H, S, D in shapes:
                    g = torch.Generator(device="cuda").manual_seed(S)
                    q, k, v = (
                        torch.randn((1, min(S, 64), H, S, D), device="cuda", dtype=torch.bfloat16, generator=g)
                        for _ in range(3)
                    )
                    bias = torch.randn((1, 1, H, S, S), device="cuda", dtype=torch.bfloat16, generator=g).float()
                    triangle_attention(q, k, v, bias, None, word=row)
                    torch.cuda.synchronize()
                rec["report"] = {"jit": "warm"}
            else:
                rec["report"] = {"nothing_to_warm": True}
            rec["ready"] = True
        except Refusal as r:
            rec["ready"] = False
            rec["refused"] = {"kind": r.kind, "fallback": r.fallback}
        except Exception as e:
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            rec["ready"] = False
            rec["refused"] = {"kind": type(e).__name__, "detail": str(e)[:160]}
        rec["seconds"] = round(_time.perf_counter() - t0, 3)
        out[row] = rec
    return out


def _launch_triton(row: str, sel: "Selection", q, k, v, bias, mask, sc):
    kw = {"config": dict(sel.config)} if sel.config else {}
    if row == "k2b":
        return _route("fpf_triatt_k2b").attn_k2b(q, k, v, bias, mask=mask, scale=sc, **kw)
    if row == "k2":
        return _route("fpf_triatt_k2b").attn_k2(q, k, v, bias, mask=mask, scale=sc, **kw)
    if sel.input_precision:
        kw["input_precision"] = sel.input_precision
    return _route("flash_triattn").flash_triangle_attention(q, k, v, bias, mask=mask, scale=sc, **kw)


def _serve_inherited(sel: "Selection", q, k, v, bias, mask, sc, stock, args, word, prefer, stack, config, form):
    """Run a Triton kernel on a GPU with no table entry for this call, trying others on failure."""
    from opt_core.oom import is_oom

    cc = args[0]
    ccw = cc_word(cc)
    tried: List[str] = []
    cur = sel
    for _ in range(len(TRITON_ROWS) + 1):
        row = cur.row
        try:
            return _launch_triton(row, cur, q, k, v, bias, mask, sc)
        except Refusal:
            raise
        except Exception as e:
            if is_oom(e):
                raise
            _DEAD_INHERITED[(ccw, row)] = type(e).__name__
            tried.append(f"{row}:{type(e).__name__}")
            _SELECT_MEMO.clear()
            _SEL_CACHE.clear()
            try:
                _CENSUS.record(
                    "triattn",
                    {
                        "cc": ccw,
                        "stack": stack or "-",
                        "dtype": str(args[1]),
                        "shape": f"D{int(args[2])}H{int(args[3])}",
                        "bucket": f"N={int(args[4])}",
                        "form": str(args[5]),
                        "word": str(word),
                    },
                    "named_fallback",
                    "next_portable_row",
                    cell_id=cur.cell,
                    refused=f"{row}:stepped_aside:error:{type(e).__name__}",
                    note="stepped_aside:error:%s" % type(e).__name__,
                )
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                pass
        try:
            cur = _inherit_unmeasured_cc(
                str(word).split("@")[0] if str(word).split("@")[0] in TIER_WORDS else "fast",
                word,
                args,
                stack,
                None,
                form,
                prefer,
            )
        except Refusal:
            break
        if cur.row not in TRITON_ROWS or cur.row in [t.split(":")[0] for t in tried]:
            break
    if stock is not None:
        return stock(q, k, v, bias, mask=mask, scale=sc)
    raise Refusal(
        "inherited_rows_failed",
        sel.row,
        "cueq",
        f"the portable Triton kernels failed to build or launch on cc {ccw} in this process ({tried}). "
        "Use the library op instead",
    )


def _boolean_mask(mask):
    """Convert a floating-point mask to True = keep. Return any other mask unchanged."""
    if not getattr(getattr(mask, "dtype", None), "is_floating_point", False) or not mask.numel():
        return mask
    import warnings

    warnings.warn(
        "opt_core: triangle attention reads a floating-point mask as additive (0 = keep) unless it has a "
        "positive entry. Pass a boolean mask (True = keep)."
    )
    return mask.sign() == (mask.amax() > 0)


def triangle_attention(
    q,
    k,
    v,
    bias,
    mask=None,
    scale=None,
    *,
    word: str,
    prefer: Optional[Sequence[str]] = None,
    stock=None,
    config: Optional[Dict[str, int]] = None,
    selection: Optional[Selection] = None,
    form: Optional[str] = None,
):
    """Run triangle attention with the kernel selected for these tensors and `word`.

    `stock` is the upstream callable, which some kernels require.
    """
    global _WARMED
    if not _WARMED:
        _WARMED = True
        from opt_core.warm import auto_warm

        auto_warm("triattn")
    cc, dtype, D, H, S, direction = _tensor_facts(q, k)
    stack = None
    wants_cuda = (
        (word.split("@")[0] in ("cuda_sm90a", "triattn_native"))
        or (prefer and any(str(p_).split("@")[0] in ("cuda_sm90a", "triattn_native") for p_ in prefer))
        or (word in ("fast", "big") and not prefer)
    )
    if wants_cuda and tuple(cc) == (9, 0):
        from . import cuda_sm90a as _C

        stack = _C.stack_key()
    elif wants_cuda and tuple(cc) == (8, 0):
        from . import triattn_native as _CCk

        stack = _CCk.stack_key()
    sel = selection
    if sel is None:
        key = (
            form, tuple(cc), dtype, D, H, S, direction, word, tuple(prefer or ()), stack,
            tuple(sorted((config or {}).items())),
        )
        sel = _SEL_CACHE.get(key)
        if sel is None:
            xst = (
                exact_stack_key(cc)
                if (
                    word.split("@")[0] == "exact"
                    or rows().get(word.split("@")[0], {}).get("class") == "exact"
                    or (prefer and any(rows().get(str(p_).split("@")[0], {}).get("class") == "exact" for p_ in prefer))
                )
                else None
            )
            sel = _SEL_CACHE[key] = select(
                cc,
                dtype,
                D,
                H,
                S,
                direction,
                word=word,
                prefer=prefer,
                stack=stack,
                config=config,
                form=form,
                exact_stack=xst,
                lib=stock_lib_key(),
            )
    row = sel.row
    if row not in NEEDS_STOCK or row == "triattn_exact":
        given, mask = mask, _boolean_mask(mask)
        if stock is not None and mask is not given:  # The caller's own function gets the caller's own mask.
            stock = lambda *a, _theirs=stock, **kw: _theirs(*a, **dict(kw, mask=given))
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    from opt_core.gates import on_another_gpu

    if (
        row not in STOCK_ROWS
        and row != "triattn_exact"
        and on_another_gpu(q, cc[0] == 9 and row in ("cuda_sm90a", "triattn_native"))
    ):
        raise Refusal(
            "another_gpu",
            row,
            "stock",
            "use one GPU per process, and select it with torch.cuda.set_device before the first call",
        )
    if row in TRITON_ROWS:  # The Triton kernels use 32-bit offsets, so check the actual strides.
        ok, why = int32_offsets_ok(_tensor_offset_terms(q, k, v, bias, mask))
        if not ok:
            args = (cc, dtype, D, H, S, direction)
            raise Refusal(
                why,
                row,
                _fallback_for(
                    row,
                    cells().get(sel.cell) if sel.cell else None,
                    args,
                    stack,
                    max(_pos_stride(q), _pos_stride(k), _pos_stride(v)),
                    exclude=TRITON_ROWS,
                ),
                f"32-bit offsets would overflow in the Triton kernels (position stride limit at {S} tokens: "
                f"{position_stride_bound(S, D)}). Pass contiguous [B, N, H, S, D] operands or use the fallback kernel",
            )
    if row in NEEDS_STOCK and stock is None:
        raise Refusal("needs_stock", row, None, "pass stock=<the kit's original triangle_attention callable>")
    if row in TRITON_ROWS and INHERITED_CC in (sel.reason or ""):
        return _serve_inherited(
            sel, q, k, v, bias, mask, sc, stock, (cc, dtype, D, H, S, direction), word, prefer, stack, config, form
        )
    if row == "k2b":
        kw = {"config": dict(sel.config)} if sel.config else {}
        return _route("fpf_triatt_k2b").attn_k2b(q, k, v, bias, mask=mask, scale=sc, **kw)
    if row == "k2":
        kw = {"config": dict(sel.config)} if sel.config else {}
        return _route("fpf_triatt_k2b").attn_k2(q, k, v, bias, mask=mask, scale=sc, **kw)
    if row == "flash":
        kw = {}
        if sel.config:
            kw["config"] = dict(sel.config)
        if sel.input_precision:
            kw["input_precision"] = sel.input_precision
        return _route("flash_triattn").flash_triangle_attention(q, k, v, bias, mask=mask, scale=sc, **kw)
    if row == "cuda_sm90a":
        from . import cuda_sm90a as C

        if not _READY.get("cuda_sm90a"):
            try:
                _READY["cuda_sm90a"] = C.install()
            except C.Refused as e:
                raise Refusal("refused_at_install", row, "k2b", str(e)) from None
        return C.attn(q, k, v, bias, mask=mask, scale=sc)
    if row == "triattn_native":
        from . import triattn_native as CCm

        try:
            return CCm.triangle_attention(q, k, v, bias, mask, sc)
        except CCm.Unavailable as e:
            args = (cc, dtype, D, H, S, direction)
            raise Refusal(
                e.kind, row, _fallback_for(row, cells().get(sel.cell) if sel.cell else None, args, stack), str(e)
            ) from None
    if row == "triattn_exact":
        from . import exact_member as EM

        if not _READY.get("triattn_exact"):
            try:
                _READY["triattn_exact"] = EM.install()
            except Exception as e:
                from opt_core.oom import is_oom

                if is_oom(e):
                    raise
                raise Refusal(
                    "refused_at_install",
                    row,
                    _fallback_for(
                        row, cells().get(sel.cell) if sel.cell else None, (cc, dtype, D, H, S, direction), stack
                    ),
                    f"{type(e).__name__}: {str(e)[:160]}",
                ) from None
        return EM.serve(q, k, v, bias, mask, sc, stock)
    if row == "exact_headsplit":
        from . import headsplit as HS

        fn = _HS_WRAPPED.get(id(stock))
        if fn is None:
            pol, _cc = HS._device_policy()
            HS.N_SPLIT = int(pol["n_split"])
            HS._STATE["device"] = pol
            fn = _HS_WRAPPED[id(stock)] = HS._make_split(stock, "tl")
        return fn(q, k, v, bias, mask=mask, scale=sc)
    if row == "sdpa":
        return sdpa_reference(q, k, v, bias, mask, sc)
    return stock(q, k, v, bias, mask=mask, scale=sc)


def sdpa_reference(q, k, v, bias, mask=None, scale=None):
    """Compute the op with torch SDPA, folding bias and key mask into one additive mask."""
    import torch
    import torch.nn.functional as F

    B, N, H, S, D = q.shape
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    add = bias.to(torch.float32).expand(B, N, H, S, S)
    mask = _boolean_mask(mask)
    if mask is not None:
        keep = mask.reshape(B, N, 1, 1, S).to(torch.bool)
        add = add.masked_fill(~keep, -1e9)
    out = F.scaled_dot_product_attention(
        q.reshape(B * N, H, S, D),
        k.reshape(B * N, H, S, D),
        v.reshape(B * N, H, S, D),
        attn_mask=add.reshape(B * N, H, S, S).to(q.dtype),
        scale=sc,
    )
    return out.reshape(B, N, H, S, D)


def reference(q, k, v, bias, mask=None, scale=None, dtype=None, rows_per_step: int = 32):
    """Compute the op in plain PyTorch, fp32 by default, as a numerical reference.

    Processes `rows_per_step` pair rows at a time to bound memory.
    """
    import torch

    dtype = torch.float32 if dtype is None else dtype
    B, N, H, S, D = q.shape
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    out = torch.empty(B, N, H, S, D, dtype=dtype, device=q.device)
    bias_ = bias.to(dtype)
    mask = _boolean_mask(mask)
    for n0 in range(0, N, int(rows_per_step)):
        n1 = min(N, n0 + int(rows_per_step))
        s = torch.einsum("bnhqd,bnhkd->bnhqk", q[:, n0:n1].to(dtype), k[:, n0:n1].to(dtype)) * sc + bias_
        if mask is not None:
            keep = mask[:, n0:n1].reshape(B, n1 - n0, 1, 1, S).to(torch.bool)
            dead = ~keep.any(dim=-1, keepdim=True)
            s = torch.where(keep | dead, s, torch.full_like(s, float("-inf")))
            s = torch.where(dead.expand_as(s), torch.zeros_like(s), s)
        out[:, n0:n1] = torch.einsum("bnhqk,bnhkd->bnhqd", torch.softmax(s, dim=-1), v[:, n0:n1].to(dtype))
    return out


_WARMED = False
