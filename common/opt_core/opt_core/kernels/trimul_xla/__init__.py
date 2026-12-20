"""Triangle multiplication for JAX using the prebuilt trimul_native cubins via XLA FFI.

K1 applies the input LayerNorm, gated projections and mask. A batched cuBLAS GEMM, or XLA's dot,
does the contraction. K3 applies the output LayerNorm, gated output projection and
optional residual.

FORWARD ONLY: jax.grad or vjp through `triangle_multiplication` raises `Refused`. Modules with
projection, gate or output biases are rejected.

CELLS.json holds the bundled cubins' tile table, copied from trimul_native.

On identical inputs, K1 and K3 match trimul_native's torch launch of the same cubins bit for bit.
The contraction is the same cuBLAS call that trimul_native makes through torch.bmm. The final output
matches the torch op bit for bit on every case recorded in vectors.json. A different cuBLAS release
may order that GEMM's sums differently. The results are then equal up to bf16 rounding of the same
fp32 sums.
"""

import hashlib
import json
import os

from ... import cell_census as _CENSUS
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

__version__ = "1.0.0"
PACKAGE = "trimul_native"
HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(HERE, "pkg", "v1")
ROOT_NAME = "trimul_xla"
ROW = "native_xla"
ROWS = (ROW,)
FALLBACK = "kernels.pallas cd_trimul (or the original XLA implementation)"
NTHREADS = 384
EPS_DEFAULT = 1e-5
N_MIN, N_MAX = 16, 4096
COUNTS: Dict[str, int] = {ROW: 0, "refused": 0}
_STATE: Dict[str, Any] = {}

with open(os.path.join(HERE, "CELLS.json"), encoding="utf-8") as _f:
    CELLS: Dict[str, Any] = json.load(_f)
UNITS: Dict[str, Dict[str, Any]] = CELLS["units"]


class Refused(RuntimeError):
    """Raised when this kernel cannot handle a call. `kind` names the reason."""

    def __init__(self, kind: str, msg: str):
        super().__init__("trimul_xla %s does not support this call (%s): %s; fallback: %s" % (ROW, kind, msg, FALLBACK))
        self.kind = kind


def manifest() -> Dict[str, Any]:
    if "manifest" not in _STATE:
        with open(os.path.join(PKG_DIR, "build", "manifest.json"), encoding="utf-8") as f:
            _STATE["manifest"] = json.load(f)
    return _STATE["manifest"]


def package_version() -> str:
    with open(os.path.join(PKG_DIR, "VERSION"), encoding="utf-8") as f:
        return f.read().split()[-1]


def sha256sums() -> Dict[str, str]:
    if "sums" not in _STATE:
        out = {}
        with open(os.path.join(PKG_DIR, "SHA256SUMS"), encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    out[parts[1].lstrip("./")] = parts[0]
        _STATE["sums"] = out
    return _STATE["sums"]


def cubin_entry(unit: str) -> Dict[str, Any]:
    """Return path, SHA-256 and kernel names of a bundled cubin, verifying its checksum."""
    key = "cubin:" + unit
    if key not in _STATE:
        rel = UNITS[unit]["cubin"]
        full = os.path.join(PKG_DIR, rel)
        if not os.path.exists(full):
            raise Refused("carry", "cubin %s is not in the package" % rel)
        with open(full, "rb") as f:
            have = hashlib.sha256(f.read()).hexdigest()
        want = sha256sums().get(rel)
        if want is not None and want != have:
            raise Refused("carry", "cubin %s has sha256 %s, but SHA256SUMS lists %s" % (rel, have[:16], want[:16]))
        munit = manifest()["units"].get(UNITS[unit]["manifest_unit"], {})
        _STATE[key] = {"path": rel, "sha256": have, "sha16": have[:16], "kernels": sorted(munit.get("kernels", {}))}
    return _STATE[key]


def levers_off() -> Tuple[bool, str]:
    words = [w.strip() for w in os.environ.get("MODEL_OPT_LEVERS_OFF", "").replace(",", " ").split() if w.strip()]
    for w in words:
        if w in ("trimul_xla", "trimul_xla:" + ROW, ROW):
            return True, w
    return False, ""


def device_cc(cc: Optional[str] = None) -> str:
    if cc:
        return str(cc)
    env = os.environ.get("TRIMUL_XLA_CC") or os.environ.get("TRIATTN_XLA_CC")
    if env:
        return env
    try:
        import jax  # noqa: WPS433

        d = jax.devices()[0]
        v = getattr(d, "compute_capability", None)
        return str(v) if v else "cpu"
    except (ImportError, RuntimeError, AttributeError, IndexError):
        return "?"


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def unit_key(c_z: int, c_h: int) -> str:
    return "%dx%d" % (int(c_z), int(c_h))


def tile_cfg(unit: str, form: str, n: int) -> Dict[str, Any]:
    """Return the K1 and K3 tile configs for `n` tokens.

    `form` is "b" for bf16 input and "f" for fp32.
    """
    u = UNITS[unit].get(form)
    if u is None:
        raise Refused(
            "form", "the %s kernels do not support %s input" % (unit, {"b": "bf16", "f": "fp32-resident"}[form])
        )
    out = {
        "k1": tuple(u["k1"]),
        "k3": tuple(u["k3"]),
        "k3_mode": u.get("k3_mode", "b" if form == "b" else "f"),
        "covered": True,
    }
    by_n = {int(k): v for k, v in u.get("by_n", {}).items()}
    if by_n:
        fit = [b for b in sorted(by_n) if b >= n]
        b = fit[0] if fit else max(by_n)
        out["covered"] = bool(fit)
        for k in ("k1", "k3"):
            if k in by_n[b]:
                out[k] = tuple(by_n[b][k])
    return out


def k1_name(c_z: int, c_h: int, cfg: Sequence[int], masked: bool, zf32: bool) -> str:
    bi, bj, nslot, skch = cfg
    lnm = UNITS[unit_key(c_z, c_h)]["lnm"]["k1_f" if zf32 else "k1_b"]
    return "tmn_k1_z%d_h%d_%s_t%dx%d_s%dk%d_m%d_l%d_v0" % (
        c_z, c_h, "f" if zf32 else "b", bi, bj, nslot, skch, int(masked), lnm,
    )


def k3_name(c_z: int, c_h: int, cfg: Sequence[int], mode: str) -> str:
    bi, bj, nslot, nacc = cfg
    lnm = UNITS[unit_key(c_z, c_h)]["lnm"]["k3"]
    return "tmn_k3_z%d_h%d_%s_t%dx%d_s%da%d_l%d" % (c_z, c_h, mode, bi, bj, nslot, nacc, lnm)


def k1_smem(c_z: int, zbytes: int, nslot: int, skch: int) -> int:
    """Return K1's shared memory size in bytes.

    Must match K1Cfg::SMEM in tmn_kernels.cuh.
    """
    nkca = c_z // (128 // zbytes)
    nbar = 2 + 2 * nslot
    return nkca * 16384 + nslot * skch * 8192 + 16384 + 2 * c_z * 4 + ((nbar * 8 + 127) // 128) * 128


def k3_smem(c_z: int, c_h: int, zbytes: int, bi: int, bj: int, nslot: int) -> int:
    """Return K3's shared memory size in bytes.

    Must match K3Cfg::SMEM in tmn_kernels.cuh for the modes that `k3_launch` accepts.
    """
    bmt = bi * bj
    nkcz = c_z // (128 // zbytes)
    slot = max(c_z, c_h) * 64
    ob = 16 * 64 * zbytes
    nbar = 2 * nkcz + 2 + 2 * nslot
    return (
        (bmt // 64) * c_h * 128
        + nkcz * bmt * 128
        + nslot * slot
        + 8 * ob
        + (2 * c_z + 2 * c_h) * 4
        + ((nbar * 8 + 127) // 128) * 128
    )


K1_PARAMS_SIZE, K3_PARAMS_SIZE = 384, 640  # Must match the K1Params / K3Params struct sizes in tmn_kernels.cuh.


def k1_launch(c_z: int, c_h: int, n: int, zf32: bool, masked: bool, transpose: bool, eps: float) -> Dict[str, Any]:
    """Return the launch parameters for K1.

    Inputs are z, w1, ln_in_w, ln_in_b and an optional fp32 mask, in that order. The output ab is
    [2 * c_h, Np, Np] bf16, where Np is N padded to a multiple of 16.
    """
    from ..triattn_xla import _launch as L  # noqa: WPS433

    unit = unit_key(c_z, c_h)
    cfg = tile_cfg(unit, "f" if zf32 else "b", n)
    bi, bj, nslot, skch = cfg["k1"]
    esz = 4 if zf32 else 2
    np_ = _ceil(n, 16) * 16
    tiles_i, tiles_j = _ceil(np_, bi), _ceil(np_, bj)
    num_tiles = tiles_i * tiles_j
    ms_i, ms_j = (1, n) if transpose else (n, 1)
    s_fast, s_slow = c_z * esz, n * c_z * esz
    if transpose:
        s_fast, s_slow = s_slow, s_fast
    tm_z = L.tmap_token(
        "f32" if zf32 else "bf16", [c_z, n, n], [s_fast, s_slow], [128 // esz, bj, bi], swizzle=128, l2=128, oob=0
    )
    tm_w = L.tmap_token("bf16", [c_z, 4 * c_h], [c_z * 2], [64, 64], swizzle=128, l2=256, oob=0)
    fields = [
        "tb0:0", "tb1:1", ("b4" if masked else "n"), "b2", "b3", "o0", "n", "n", "i%d" % n, "i%d" % np_,
        "i%d" % tiles_j, "i%d" % num_tiles, "i%d" % int(np_ % 8 == 0), "i%d" % ms_i, "i%d" % ms_j, L.f32_token(eps),
        "i%d" % (ms_i * c_z), "i%d" % (ms_j * c_z), "i0", "i0", "z32",
    ]
    return {
        "kname": k1_name(c_z, c_h, cfg["k1"], masked, zf32),
        "shared": k1_smem(c_z, esz, nslot, skch),
        "grid": (num_tiles, 1, 1),
        "grid_rule": 1,
        "params": [L.struct_token(K1_PARAMS_SIZE, fields)],
        "tmaps": [tm_z, tm_w],
        "np": np_,
        "cfg": cfg,
    }


def k3_launch(c_z: int, c_h: int, n: int, zf32: bool, residual: bool, eps: float) -> Dict[str, Any]:
    from ..triattn_xla import _launch as L  # noqa: WPS433

    unit = unit_key(c_z, c_h)
    cfg = tile_cfg(unit, "f" if zf32 else "b", n)
    mode = cfg["k3_mode"]
    if mode not in ("b", "f"):
        raise Refused("form", "K3 operand mode %r of unit %s is not supported, expected b or f" % (mode, unit))
    bi, bj, nslot, nacc = cfg["k3"]
    esz = 4 if zf32 else 2
    np_ = _ceil(n, 16) * 16
    tiles_i, tiles_j = _ceil(n, bi), _ceil(n, bj)
    num_tiles = tiles_i * tiles_j
    tm_z = L.tmap_token(
        "f32" if zf32 else "bf16",
        [c_z, n, n],
        [c_z * esz, n * c_z * esz],
        [128 // esz, bj, bi],
        swizzle=128,
        l2=128,
        oob=0,
    )
    tm_x = L.tmap_token("bf16", [np_, np_, c_h], [np_ * 2, np_ * np_ * 2], [64, 1, 64], swizzle=128, l2=128, oob=0)
    tm_wg = L.tmap_token("bf16", [c_z, c_z], [c_z * 2], [64, 32], swizzle=128, l2=256, oob=0)
    tm_wo = L.tmap_token("bf16", [c_h, c_z], [c_h * 2], [64, 32], swizzle=128, l2=256, oob=0)
    fields = [
        "tb0:0", "tb1:1", "tb2:2", "tb3:3", "b4", "b5", "b6", "b7", "b0", "o0", "n", "i%d" % n, "i%d" % np_,
        "i%d" % tiles_j, "i%d" % num_tiles, "i%d" % int(bool(residual)), "i0", L.f32_token(eps), "i0", "z40",
    ]
    return {
        "kname": k3_name(c_z, c_h, cfg["k3"], mode),
        "shared": k3_smem(c_z, c_h, esz, bi, bj, nslot),
        "grid": (num_tiles, 1, 1),
        "grid_rule": 1,
        "params": [L.struct_token(K3_PARAMS_SIZE, fields)],
        "tmaps": [tm_z, tm_x, tm_wg, tm_wo],
        "np": np_,
        "cfg": cfg,
    }


def cannot_serve(
    cc: str, dtype: Any, c_z: int, c_h: int, n: int, *, biases: bool = False, batch: int = 1
) -> Optional[Tuple[str, str]]:
    """Return None if this kernel supports the call, else (reason, message)."""
    off, word = levers_off()
    if off:
        return "levers_off", "MODEL_OPT_LEVERS_OFF contains %r" % word
    if biases:
        return (
            "biases",
            "the module has projection, gate or output biases, and these kernels support only the bias-free form",
        )
    ccs = str(cc)
    if not ccs.startswith("9.0"):
        return "arch", "compute capability %s is not supported, expected 9.0" % ccs
    unit = unit_key(c_z, c_h)
    if unit not in UNITS:
        return "width", "c_z=%d, c_hidden=%d is not supported (supported: %s)" % (c_z, c_h, ", ".join(sorted(UNITS)))
    dw = _dtype_word(dtype)
    if dw not in ("bf16", "f32"):
        return "dtype", "z dtype %s is not supported, expected bf16 or fp32" % dw
    if dw == "f32" and "f" not in UNITS[unit]:
        return "dtype", "unit %s does not support fp32" % unit
    if n < N_MIN or n > N_MAX:
        return "size", "N=%d is outside the supported range %d..%d" % (n, N_MIN, N_MAX)
    if (n * c_z * (4 if dw == "f32" else 2)) % 16:
        return "size", "row stride N*c_z*elem = %d bytes is not a multiple of 16 (TMA)" % (
            n * c_z * (4 if dw == "f32" else 2)
        )
    from ..triattn_xla import old_driver  # noqa: WPS433

    return ("driver", old_driver()) if old_driver() else None


def _dtype_word(dtype: Any) -> str:
    s = str(getattr(dtype, "name", dtype)).replace("jnp.", "").replace("numpy.", "")
    return {"bfloat16": "bf16", "float32": "f32", "float16": "f16"}.get(s, s)


def select(cc: Optional[str], dtype: Any, c_z: int, c_h: int, n: int, *, biases: bool = False, batch: int = 1) -> str:
    """Return this implementation's name if it supports the call, else raise."""
    ccs = device_cc(cc)
    why = cannot_serve(ccs, dtype, c_z, c_h, n, biases=biases, batch=batch)
    key = {
        "cc": ccs,
        "dtype": _dtype_word(dtype),
        "shape": "c%dx%d" % (int(c_z), int(c_h)),
        "bucket": _CENSUS.bucket_word(n),
        "form": "biases" if biases else "bias_free",
        "word": ROW,
    }
    if why is not None:
        COUNTS["refused"] += 1
        _CENSUS.record(
            "trimul_xla",
            key,
            "named_fallback",
            "caller:" + FALLBACK.split(" ")[1],
            cell_id="by_cc:" + ccs.split(".")[0] + ".x",
            refused="%s:%s" % (ROW, why[0]),
            note="raised",
        )
        raise Refused(*why)
    _CENSUS.record("trimul_xla", key, "opt_in", ROW, cell_id="by_cc:9.0")
    return ROW


def measured(cc: Optional[str] = None) -> Sequence[Dict[str, Any]]:
    ccs = device_cc(cc)
    return [r for r in CELLS.get("measured", []) if str(r.get("cc")) == ccs or cc is None]


WEIGHT_KEYS = ("ln_in_w", "ln_in_b", "w_ag", "w_ap", "w_bg", "w_bp", "ln_out_w", "ln_out_b", "w_o", "w_og")
MATH_BIAS_KEYS = ("left_b", "right_b", "left_gate_b", "right_gate_b", "out_b", "gate_b")


def weights_from_math_layout(params: Dict[str, Any], direction: str) -> Dict[str, Any]:
    """Convert the [in, out] weights used by kernels.pallas to this module's [out, in] layout.

    For `incoming`, the left and right weights are swapped to match the kernels.
    """
    import jax.numpy as jnp  # noqa: WPS433

    present = [k for k in MATH_BIAS_KEYS if params.get(k) is not None]
    if present:
        COUNTS["refused"] += 1
        raise Refused("biases", "params contain biases: %s" % ", ".join(present))
    if direction not in ("outgoing", "incoming"):
        raise ValueError("direction must be 'outgoing' or 'incoming'")
    t = jnp.swapaxes
    a, b = ("left", "right") if direction == "outgoing" else ("right", "left")
    return {
        "ln_in_w": params["ln_in_scale"],
        "ln_in_b": params["ln_in_offset"],
        "w_ag": t(params[a + "_gate_w"], 0, 1),
        "w_ap": t(params[a + "_w"], 0, 1),
        "w_bg": t(params[b + "_gate_w"], 0, 1),
        "w_bp": t(params[b + "_w"], 0, 1),
        "ln_out_w": params["ln_c_scale"],
        "ln_out_b": params["ln_c_offset"],
        "w_o": t(params["out_w"], 0, 1),
        "w_og": t(params["gate_w"], 0, 1),
    }


def pack_weights(weights: Any) -> Dict[str, Any]:
    """Pack weights into the kernels' operand layout.

    Must match trimul_native's pack_weights. w1 is [4 * c_h, c_z] bf16, alternating 32-row blocks of
    [w_ag; w_bg] and [w_ap; w_bp].
    """
    import jax.numpy as jnp  # noqa: WPS433

    g = (lambda k: weights[k]) if isinstance(weights, dict) else (lambda k: getattr(weights, k))
    w = {k: jnp.asarray(g(k)) for k in WEIGHT_KEYS}
    ch, cz = int(w["w_ag"].shape[0]), int(w["w_ag"].shape[1])
    bf = jnp.bfloat16
    gate = jnp.concatenate([w["w_ag"], w["w_bg"]], 0).astype(jnp.float32)
    proj = jnp.concatenate([w["w_ap"], w["w_bp"]], 0).astype(jnp.float32)
    nb = (2 * ch) // 32
    w1 = jnp.stack([gate.reshape(nb, 32, cz), proj.reshape(nb, 32, cz)], 1).reshape(4 * ch, cz).astype(bf)
    return {
        "c_z": cz,
        "c_h": ch,
        "w1": w1,
        "wg": w["w_og"].astype(bf),
        "wo": w["w_o"].astype(bf),
        "ln_in_w": w["ln_in_w"].astype(jnp.float32),
        "ln_in_b": w["ln_in_b"].astype(jnp.float32),
        "ln_out_w": w["ln_out_w"].astype(jnp.float32),
        "ln_out_b": w["ln_out_b"].astype(jnp.float32),
    }


def load() -> None:
    """Load the XLA-FFI launcher and register this package's cubin root."""
    if _STATE.get("loaded"):
        return
    from ..triattn_xla import _launch as L, Refused as TRefused  # noqa: WPS433

    try:
        L.add_root(ROOT_NAME, PKG_DIR)
    except TRefused as e:
        raise Refused("launcher", str(e))
    _STATE["loaded"] = True


def _calls(
    c_z: int, c_h: int, n: int, zf32: bool, masked: bool, transpose: bool, residual: bool, eps: float, out_dtype: Any
):
    """Return the cached K1 and K3 FFI calls for one configuration."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    from ..triattn_xla import _launch as L  # noqa: WPS433

    key = (c_z, c_h, n, zf32, masked, transpose, residual, float(eps), str(out_dtype))
    cache = _STATE.setdefault("calls", {})
    if key in cache:
        return cache[key]
    load()
    unit = unit_key(c_z, c_h)
    ent = cubin_entry(unit)
    k1 = k1_launch(c_z, c_h, n, zf32, masked, transpose, eps)
    k3 = k3_launch(c_z, c_h, n, zf32, residual, eps)
    for k in (k1, k3):
        if ent["kernels"] and k["kname"] not in ent["kernels"]:
            raise Refused("carry", "kernel %s is not in %s" % (k["kname"], ent["path"]))
    np_ = k1["np"]
    lab1 = "trimul_xla K1 %s N=%d%s%s" % (unit, n, " f32z" if zf32 else "", " T" if transpose else "")
    lab3 = "trimul_xla K3 %s N=%d%s%s" % (unit, n, " f32z" if zf32 else "", " +res" if residual else "")
    c1 = L.cubin_call(
        root=ROOT_NAME,
        path=ent["path"],
        sha=ent["sha16"],
        kname=k1["kname"],
        shared=k1["shared"],
        block=NTHREADS,
        grid=k1["grid"],
        grid_rule=k1["grid_rule"],
        params=k1["params"],
        tmaps=k1["tmaps"],
        out_types=[jax.ShapeDtypeStruct((2 * c_h, np_, np_), jnp.bfloat16)],
        label=lab1,
    )
    c3 = L.cubin_call(
        root=ROOT_NAME,
        path=ent["path"],
        sha=ent["sha16"],
        kname=k3["kname"],
        shared=k3["shared"],
        block=NTHREADS,
        grid=k3["grid"],
        grid_rule=k3["grid_rule"],
        params=k3["params"],
        tmaps=k3["tmaps"],
        out_types=[jax.ShapeDtypeStruct((n, n, c_z), out_dtype)],
        label=lab3,
    )
    cache[key] = (c1, c3)
    return c1, c3


# Workspace size for the GEMM call. This is PyTorch's per-handle default on this GPU generation.
CUBLAS_WORKSPACE_BYTES = 32 << 20


def contraction(ab, c_h: int, how: Optional[str] = None):
    """Compute x [c_h, Np, Np] = a @ b^T per channel from K1's output ab.

    Uses the same batched cuBLAS GEMM as trimul_native, or XLA's dot.
    """
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    from ..triattn_xla import _launch as L, Refused as TRefused  # noqa: WPS433

    np_ = int(ab.shape[-1])
    how = how or os.environ.get("TRIMUL_XLA_CONTRACTION") or "cublas"
    if how == "cublas" and _cublas_selfcheck() is not None:
        how = "selfcheck"
    if how == "cublas":
        try:
            key = ("bgemm", c_h, np_)
            cache = _STATE.setdefault("calls", {})
            if key not in cache:
                cache[key] = L.cublas_bgemm_nt(
                    [
                        jax.ShapeDtypeStruct((c_h, np_, np_), jnp.bfloat16),
                        jax.ShapeDtypeStruct((CUBLAS_WORKSPACE_BYTES,), jnp.uint8),
                    ],
                    a_buf=0,
                    a_off=0,
                    b_buf=0,
                    b_off=c_h * np_ * np_,
                    batch=c_h,
                    m=np_,
                    n=np_,
                    k=np_,
                    ws=CUBLAS_WORKSPACE_BYTES,
                    label="trimul_xla bgemm c_h=%d Np=%d" % (c_h, np_),
                )
            _STATE["contraction"] = "cublas (launcher target xla_cublas_bgemm_nt)"
            return cache[key](ab)[0]
        except TRefused as e:
            _STATE["contraction"] = "xla dot (%s)" % str(e)[:120]
    elif how == "selfcheck":
        _STATE["contraction"] = (
            "xla dot (the launcher's GEMM target failed its self-check in this process: %s)" % _STATE.get("selfcheck")
        )
    else:
        _STATE["contraction"] = "xla dot (TRIMUL_XLA_CONTRACTION=%s)" % how
    return jnp.matmul(ab[:c_h], jnp.swapaxes(ab[c_h:], 1, 2))


def _cublas_selfcheck() -> Optional[str]:
    """Check the cuBLAS GEMM against jnp.matmul once per process.

    Return None if it passes or cannot run while tracing, else the failure reason.
    """
    if "selfcheck" in _STATE:
        return _STATE["selfcheck"]
    import numpy as np  # noqa: WPS433
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    from ..triattn_xla import _launch as L, Refused as TRefused  # noqa: WPS433

    c, n = 2, 64
    host = ((np.arange(2 * c * n * n) % 13) - 6).reshape(2 * c, n, n).astype(np.float32) / 8
    try:
        f = L.cublas_bgemm_nt(
            [jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16), jax.ShapeDtypeStruct((CUBLAS_WORKSPACE_BYTES,), jnp.uint8)],
            a_buf=0,
            a_off=0,
            b_buf=0,
            b_off=c * n * n,
            batch=c,
            m=n,
            n=n,
            k=n,
            ws=CUBLAS_WORKSPACE_BYTES,
            label="trimul_xla bgemm self-check",
        )
        with jax.ensure_compile_time_eval():
            t = jnp.asarray(host).astype(jnp.bfloat16)
            y = jax.jit(lambda a: f(a)[0])(t)
            ref = jnp.matmul(t[:c], jnp.swapaxes(t[c:], 1, 2))
            if isinstance(y, jax.core.Tracer) or isinstance(ref, jax.core.Tracer):
                _STATE["selfcheck_note"] = "deferred (first use was inside a trace)"
                return None  # Not cached, so a later eager call can still run the check.
            ok = bool(
                np.array_equal(
                    np.asarray(jax.device_get(y)).view(np.uint16), np.asarray(jax.device_get(ref)).view(np.uint16)
                )
            )
        _STATE["selfcheck"] = None if ok else "result does not match the expected product"
    except TRefused as e:
        _STATE["selfcheck"] = "launcher target unavailable: %s" % str(e)[:160]
    except Exception as e:  # noqa: BLE001  # Tracing errors defer the check. Other errors disable the cuBLAS path.
        name = type(e).__name__
        if "Tracer" in name or "Concretization" in name:
            _STATE["selfcheck_note"] = "deferred (%s while tracing)" % name
            return None
        _STATE["selfcheck"] = "%s: %s" % (name, str(e)[:160])
    return _STATE.get("selfcheck")


def selfcheck() -> Optional[str]:
    """Rerun the cuBLAS self-check and return None or the failure reason.

    Call this outside jit.
    """
    _STATE.pop("selfcheck", None)
    return _cublas_selfcheck()


def _plane(
    z, mask, pw: Dict[str, Any], *, outgoing: bool, residual: bool, eps: float, save: Optional[Dict[str, Any]] = None
):
    """Run K1, the contraction and K3 on one [N, N, c_z] plane."""
    import jax.numpy as jnp  # noqa: WPS433

    n, c_z = int(z.shape[0]), int(z.shape[-1])
    c_h = int(pw["c_h"])
    zf32 = _dtype_word(z.dtype) == "f32"
    masked = mask is not None
    k1c, k3c = _calls(c_z, c_h, n, zf32, masked, not outgoing, residual, eps, z.dtype)
    args = [z, pw["w1"], pw["ln_in_w"], pw["ln_in_b"]] + ([mask.astype(jnp.float32)] if masked else [])
    ab = k1c(*args)[0]  # [2 * c_h, Np, Np] bf16, transposed for incoming
    x = contraction(ab, c_h)  # X[c, i, j] = sum_k a[c, i, k] * b[c, j, k]
    out = k3c(z, x, pw["wg"], pw["wo"], pw["ln_in_w"], pw["ln_in_b"], pw["ln_out_w"], pw["ln_out_b"])[0]
    if save is not None:
        save["ab"] = ab
        save["x"] = x
    return out


def _forward(z, mask, pw, outgoing: bool, residual: bool, eps: float, save=None):
    import jax.numpy as jnp  # noqa: WPS433

    if z.ndim == 3:
        return _plane(z, mask, pw, outgoing=outgoing, residual=residual, eps=eps, save=save)
    outs = [
        _plane(z[i], None if mask is None else mask[i], pw, outgoing=outgoing, residual=residual, eps=eps, save=save)
        for i in range(int(z.shape[0]))
    ]
    return jnp.stack(outs)


def _guarded(outgoing: bool, residual: bool, eps: float) -> Callable:
    """Return the masked and unmasked forward functions, which raise if differentiated."""
    import jax  # noqa: WPS433

    key = ("guard", outgoing, residual, float(eps))
    cache = _STATE.setdefault("guards", {})
    if key in cache:
        return cache[key]

    def raw(z, mask, w1, wg, wo, ln_in_w, ln_in_b, ln_out_w, ln_out_b):
        pw = {
            "c_z": int(z.shape[-1]),
            "c_h": int(wo.shape[1]),
            "w1": w1,
            "wg": wg,
            "wo": wo,
            "ln_in_w": ln_in_w,
            "ln_in_b": ln_in_b,
            "ln_out_w": ln_out_w,
            "ln_out_b": ln_out_b,
        }
        return _forward(z, mask, pw, outgoing, residual, eps)

    def raw_nomask(z, w1, wg, wo, ln_in_w, ln_in_b, ln_out_w, ln_out_b):
        pw = {
            "c_z": int(z.shape[-1]),
            "c_h": int(wo.shape[1]),
            "w1": w1,
            "wg": wg,
            "wo": wo,
            "ln_in_w": ln_in_w,
            "ln_in_b": ln_in_b,
            "ln_out_w": ln_out_w,
            "ln_out_b": ln_out_b,
        }
        return _forward(z, None, pw, outgoing, residual, eps)

    def fwd_only(fn):
        f = jax.custom_vjp(fn)

        def f_fwd(*args):
            return fn(*args), None

        def f_bwd(_res, _ct):
            raise Refused(
                "forward_only",
                "this kernel is forward-only and has no VJP (use kernels.pallas cd_trimul for gradients)",
            )

        f.defvjp(f_fwd, f_bwd)
        return f

    try:
        from ..triattn_xla import _batching as B  # noqa: WPS433

        wrap = lambda fn: B.per_sample(fn, 1) if B.custom_vmap_available() is None else fn  # noqa: E731
        vm = (
            "custom_vmap per-sample rule"
            if B.custom_vmap_available() is None
            else "ffi sequential rule (%s)" % B.custom_vmap_available()
        )
    except ImportError as e:
        wrap = lambda fn: fn  # noqa: E731
        vm = "none (%s)" % e
    _STATE["vmap"] = vm

    def unwrap1(fn):
        def g(*a):
            r = fn(*a)
            return r[0] if isinstance(r, (tuple, list)) else r

        return g

    out = (fwd_only(unwrap1(wrap(lambda *a: (raw(*a),)))), fwd_only(unwrap1(wrap(lambda *a: (raw_nomask(*a),)))))
    cache[key] = out
    return out


def triangle_multiplication(
    z,
    mask=None,
    *,
    weights: Any,
    direction: str,
    residual: bool = False,
    eps: float = EPS_DEFAULT,
    cc: Optional[str] = None,
    impl: str = "auto",
    return_row: bool = False,
):
    """Apply the bias-free triangle multiplicative update to the pair tensor z.

    z is [N, N, c_z] or [B, N, N, c_z] in bf16 or fp32. Forward only. Returns z + update if `residual`.
    """
    if direction not in ("outgoing", "incoming"):
        raise ValueError("direction must be 'outgoing' or 'incoming'")
    if impl not in ("auto", ROW):
        raise Refused("word", "invalid impl %r, expected one of: auto, %s" % (impl, ROW))
    pw = weights if (isinstance(weights, dict) and "w1" in weights) else pack_weights(weights)
    n, c_z = int(z.shape[-2]), int(z.shape[-1])
    c_h = int(pw["c_h"])
    if z.ndim not in (3, 4) or int(z.shape[-3]) != n:
        raise Refused("shape", "z must be [N,N,c_z] or [B,N,N,c_z], got %s" % (tuple(z.shape),))
    if int(pw["c_z"]) != c_z:
        raise Refused("shape", "weights are for c_z=%d, z has c_z=%d" % (int(pw["c_z"]), c_z))
    if mask is not None and tuple(mask.shape) != tuple(z.shape[:-1]):
        raise Refused("shape", "mask %s must match z's token dims %s" % (tuple(mask.shape), tuple(z.shape[:-1])))
    select(cc, z.dtype, c_z, c_h, n, batch=(1 if z.ndim == 3 else int(z.shape[0])))
    f_mask, f_nomask = _guarded(direction == "outgoing", bool(residual), float(eps))
    common = (pw["w1"], pw["wg"], pw["wo"], pw["ln_in_w"], pw["ln_in_b"], pw["ln_out_w"], pw["ln_out_b"])
    out = f_mask(z, mask, *common) if mask is not None else f_nomask(z, *common)
    COUNTS[ROW] += 1
    return (out, ROW) if return_row else out


def forward_with_intermediates(
    z,
    mask=None,
    *,
    weights: Any,
    direction: str,
    residual: bool = False,
    eps: float = EPS_DEFAULT,
    cc: Optional[str] = None,
):
    """Run the forward and also return K1's output and the contraction result."""
    pw = weights if (isinstance(weights, dict) and "w1" in weights) else pack_weights(weights)
    n, c_z = int(z.shape[-2]), int(z.shape[-1])
    select(cc, z.dtype, c_z, int(pw["c_h"]), n)
    save: Dict[str, Any] = {}
    out = _forward(z, mask, pw, direction == "outgoing", bool(residual), float(eps), save=save)
    return out, save


def k3_only(z, x, *, weights: Any, residual: bool = False, eps: float = EPS_DEFAULT):
    pw = weights if (isinstance(weights, dict) and "w1" in weights) else pack_weights(weights)
    n, c_z = int(z.shape[0]), int(z.shape[-1])
    c_h = int(pw["c_h"])
    _k1, k3c = _calls(c_z, c_h, n, _dtype_word(z.dtype) == "f32", False, False, bool(residual), float(eps), z.dtype)
    return k3c(z, x, pw["wg"], pw["wo"], pw["ln_in_w"], pw["ln_in_b"], pw["ln_out_w"], pw["ln_out_b"])[0]


def reference(
    z, mask, weights: Any, *, direction: str, residual: bool = False, eps: float = EPS_DEFAULT, precision="highest"
):
    """Compute the op in fp32 with jnp, as a reference."""
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433

    g = (lambda k: weights[k]) if isinstance(weights, dict) else (lambda k: getattr(weights, k))
    w = {k: jnp.asarray(g(k)).astype(jnp.float32) for k in WEIGHT_KEYS}
    f32 = jnp.float32
    zf = z.astype(f32)

    def ln(v, gam, bet):
        mu = v.mean(-1, keepdims=True)
        var = ((v - mu) ** 2).mean(-1, keepdims=True)
        return (v - mu) / jnp.sqrt(var + eps) * gam + bet

    pr = jax.lax.Precision.HIGHEST if precision == "highest" else None
    x = ln(zf, w["ln_in_w"], w["ln_in_b"])
    mm = lambda t, W: jnp.einsum("...c,hc->...h", t, W, precision=pr)  # noqa: E731
    m = 1.0 if mask is None else mask.astype(f32)[..., None]
    a = m * jax.nn.sigmoid(mm(x, w["w_ag"])) * mm(x, w["w_ap"])
    b = m * jax.nn.sigmoid(mm(x, w["w_bg"])) * mm(x, w["w_bp"])
    if direction == "outgoing":
        X = jnp.einsum("...ikc,...jkc->...ijc", a, b, precision=pr)
    else:
        X = jnp.einsum("...kic,...kjc->...ijc", a, b, precision=pr)
    upd = jax.nn.sigmoid(mm(x, w["w_og"])) * mm(ln(X, w["ln_out_w"], w["ln_out_b"]), w["w_o"])
    return (zf + upd) if residual else upd


def report() -> Dict[str, Any]:
    """Return a status summary including version, bundled cubins, launcher state and counters."""
    out: Dict[str, Any] = {
        "version": __version__,
        "package": PACKAGE,
        "package_version": None,
        "row": ROW,
        "units": {},
        "counts": dict(COUNTS),
        "vmap": _STATE.get("vmap"),
        "loaded": bool(_STATE.get("loaded")),
        "contraction": _STATE.get("contraction"),
        "cublas_selfcheck": _STATE["selfcheck"] if "selfcheck" in _STATE else _STATE.get("selfcheck_note", "not run"),
        "fallback": FALLBACK,
        "forward_only": True,
        "cards": {"9.0": "sm_90a kernels", "8.x": "not supported (arch)"},
    }
    try:
        out["package_version"] = package_version()
    except OSError as e:
        out["package_version"] = "? (%s)" % e
    for u, d in UNITS.items():
        try:
            e = cubin_entry(u)
            out["units"][u] = {
                "cubin": e["path"],
                "sha256": e["sha256"],
                "kernels": len(e["kernels"]),
                "forms": [f for f in ("b", "f") if f in d],
            }
        except Refused as e:
            out["units"][u] = {"refused": str(e)}
    try:
        from ..triattn_xla import _launch as L  # noqa: WPS433

        out["launcher"] = {
            k: v
            for k, v in L.status().items()
            if k in ("loaded", "path", "ffi_api_version", "generic_target", "roots", "refused")
        }
    except (ImportError, RuntimeError, OSError) as e:
        out["launcher"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
    out["measured_rows"] = len(CELLS.get("measured", []))
    return out
