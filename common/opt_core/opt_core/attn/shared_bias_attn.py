"""Fused attention with an additive bias shared across samples.

Computes `softmax(scale * q @ k^T + bias) @ v` with the flash_triattn kernel. `q`, `k` and `v` are
`[groups, samples, heads, length, head_dim]`. Keep this module Python 3.8 compatible, and import
torch and triton only inside functions.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .sdpa_bias import Refused
from ..counters import Ledger

STRATEGY = "F5.flash_attn_dense"
KERNEL = "flash_triattn"
SERVED_HEAD_DIMS = (16, 32, 64, 128)
IP_WORDS = ("tf32", "ieee", "tf32x3")
PER_SAMPLE_WORDS = (None, "rows1")

# Known-good launch settings by (triton major, dtype, padded head dim). On triton 2, untested
# settings are rejected before launch, as they can abort the compiler.
CERTIFIED_CELLS: Dict[Tuple[int, str, int], Dict[str, Any]] = {
    (2, "float32", 64): dict(
        ips=("tf32", "ieee"),
        min_len=216,
        configs=(
            None,
            (64, 32, 1, 4, 2, 0),
            (64, 32, 2, 4, 2, 0),
            (64, 32, 2, 4, 3, 0),
            (64, 32, 4, 4, 2, 0),
            (128, 32, 2, 4, 2, 0),
        ),
        evidence=(
            "H100 torch 2.3.1/triton 2.3.1: S{10,40,80} x L{216,416,616} x H16, D48->64 pad; (64|128,64,..) "
            "configs fail to compile (caught)"
        ),
    ),
    (3, "float32", 64): dict(
        ips=("tf32", "ieee", "tf32x3"),
        min_len=216,
        configs=(
            None, (64, 32, 1, 4, 2, 0), (64, 32, 2, 4, 2, 0), (64, 32, 2, 4, 3, 0), (64, 32, 4, 4, 2, 0),
            (64, 64, 2, 4, 2, 0), (128, 32, 2, 4, 2, 0), (128, 64, 2, 8, 2, 0),
        ),
        evidence="H100 torch 2.7.1/triton 3.3: S{10,40,80} x L{216,416,616} x H16, D48->64 pad",
    ),
    (3, "float32", 32): dict(
        ips=("tf32", "ieee"),
        min_len=32,
        configs=(None, (32, 32, 2, 4, 2, 0), (32, 64, 2, 4, 2, 0), (32, 128, 2, 4, 2, 0), (32, 64, 4, 4, 2, 0)),
        evidence="H100 torch 2.7.1/triton 3.3: G{54,154} x S{10,40} x H4, Lq 32 / Lk 128 (AF3 atom windows)",
    ),
}
# Known-good settings per compute capability, used instead of CERTIFIED_CELLS when present. A100
# settings are single-stage since num_stages >= 2 aborts A100 compilation on triton 2.3.1.
CERTIFIED_CELLS_BY_CC: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {
    "8.0|*": {
        ("float32", 64): dict(
            ips=("tf32",),
            min_len=216,
            configs=(
                None,
                (64, 64, 1, 4, 1, 0),
                (64, 32, 2, 4, 1, 0),
                (64, 64, 2, 4, 1, 0),
                (32, 64, 1, 4, 1, 0),
                (64, 32, 1, 4, 1, 0),
            ),
            evidence=(
                "A100-SXM4-80GB torch 2.3.1/triton 2.3.1: S{5,10} x L{384,448,536,616} (+ S{10,40,80} "
                "x L{216,416,616}, S{1..16} x L{384..2048}) x H16, D48->64 pad, rel-RMS vs float64 < "
                "1.5e-3, run-to-run bitwise"
            ),
        ),
    },
}


def _config_key(config: Optional[Dict[str, int]]):
    if config is None:
        return None
    return (
        int(config["BLOCK_M"]),
        int(config["BLOCK_N"]),
        int(config["ROWS"]),
        int(config["num_warps"]),
        int(config["num_stages"]),
        int(config.get("ORDER", 0)),
    )


def cell_key(triton_major_: Optional[int], dtype_word: str, d_served: int) -> Tuple[int, str, int]:
    return (int(triton_major_ or 0), str(dtype_word), int(d_served))


_CERT_MEMO: Dict[tuple, Any] = {}
_UNVERIFIED_SAID: set = set()
_FAILED: dict = {}  # The error of each kind of call whose kernel failed to build in this process.


def certify(
    triton_major_: Optional[int],
    dtype_word: str,
    d_served: int,
    ip: str,
    lq: int,
    lk: int,
    config: Optional[Dict[str, int]] = None,
) -> str:
    """Return a label for the launch settings.

    On triton 2, raise `Refused` for untested settings.
    """
    # Assumes one GPU type per process.
    memo_key = (triton_major_, dtype_word, d_served, ip, int(lq), int(lk), _config_key(config))
    hit = _CERT_MEMO.get(memo_key)
    if hit is not None:
        if isinstance(hit, Refused):
            raise Refused(hit.event, hit.reason)
        return hit
    try:
        word = _certify(triton_major_, dtype_word, d_served, ip, lq, lk, config)
    except Refused as r:
        if len(_CERT_MEMO) < 4096:
            _CERT_MEMO[memo_key] = r
        raise
    if len(_CERT_MEMO) < 4096:
        _CERT_MEMO[memo_key] = word
    return word


def _current_cc() -> Optional[str]:
    torch = _torch()
    if not torch.cuda.is_available():
        return None
    mj, mn = torch.cuda.get_device_capability(torch.cuda.current_device())
    return "%d.%d" % (int(mj), int(mn))


def _triton_mm() -> str:
    from ..kernels import safe_settings

    return safe_settings.triton_mm()


def cc_row(cc: Optional[str], triton_mm: str, dtype_word: str, d_served: int):
    from ..kernels import safe_settings

    return safe_settings.resolve_cell(CERTIFIED_CELLS_BY_CC, cc, triton_mm, (dtype_word, int(d_served)))


def _certify(triton_major_, dtype_word, d_served, ip, lq, lk, config):
    key = cell_key(triton_major_, dtype_word, d_served)
    word = "t%d:%s:d%d" % key
    cc = _current_cc()
    _, row = cc_row(cc, _triton_mm(), key[1], key[2])
    if row is not None:
        word += ":cc" + cc
    else:
        row = CERTIFIED_CELLS.get(key)
    what, why = None, ""
    if row is None:
        what, why = (
            "cell",
            f"no verified configuration for triton {key[0]}, {key[1]}, D={key[2]}; verified: {sorted(CERTIFIED_CELLS)}",
        )
    elif ip not in row["ips"]:
        what, why = f"ip_{ip}", f"precision {ip} is not verified for configuration {word}; verified: {row['ips']}"
    elif min(int(lq), int(lk)) < int(row["min_len"]):
        what, why = (
            f"len_lt_{row['min_len']}",
            f"Lq={lq} Lk={lk}: lengths below {row['min_len']} are not verified for configuration {word}",
        )
    elif _config_key(config) not in row["configs"]:
        what, why = "config", f"launch configuration {config} is not verified for {word}"
    if what is None:
        return word
    if int(key[0]) >= 3:  # Compile failures are catchable on triton >= 3, so allow untested settings.
        from ..kernels.cell_words import unverified_word

        return word + ":" + unverified_word(what)
    raise Refused(
        f"cell_uncertified:{word}" + ("" if what == "cell" else f":{what}"),
        why + " (not launched, since on triton 2 an untested configuration can abort the process with SIGABRT)",
    )


_SHIM_STATE: Dict[str, Any] = {"installed": False, "word": None}


def _torch():
    try:
        import torch  # noqa: WPS433
    except ImportError as e:  # pragma: no cover
        raise Refused("torch_missing", f"torch is not importable ({e})") from None
    return torch


def triton_major() -> Optional[int]:
    try:
        import triton
    except Exception:
        return None
    try:
        return int(str(triton.__version__).split(".")[0])
    except Exception:
        return None


def triton2_dot_shim() -> str:
    """Patch `tl.dot` on triton < 3 to accept `input_precision`.

    Returns "native" or "t2shim".
    """
    if _SHIM_STATE.get("word") in ("t2shim", "native"):
        return _SHIM_STATE["word"]
    if _SHIM_STATE["installed"]:
        return _SHIM_STATE["word"]
    try:
        import inspect
        import triton
        import triton.language as tl
        from triton.language import core as tlc
    except Exception as e:
        raise Refused("triton_lt_3", f"triton is not importable ({e!r})") from None
    try:
        params = inspect.signature(tl.dot).parameters
    except (TypeError, ValueError):
        params = {}
    if "input_precision" in params or (triton_major() or 0) >= 3:
        _SHIM_STATE.update(installed=True, word="native")
        return "native"
    if "allow_tf32" not in params or not hasattr(tlc, "builtin"):
        raise Refused(
            "triton_lt_3",
            f"triton {getattr(triton, '__version__', '?')}: tl.dot takes neither input_precision nor allow_tf32",
        )
    _orig = tl.dot

    @tlc.builtin
    def dot(
        input,
        other,
        acc=None,
        input_precision=None,
        allow_tf32=None,
        max_num_imprecise_acc=None,
        out_dtype=tl.float32,
        _builder=None,
    ):
        ip = getattr(input_precision, "value", input_precision)
        if ip is not None and str(ip) not in ("tf32", "ieee"):
            raise ValueError(f"tl.dot input_precision={ip!r} is not supported on triton 2 (only tf32 and ieee)")
        if allow_tf32 is None:
            allow_tf32 = (ip is None) or (str(ip) != "ieee")
        else:
            allow_tf32 = getattr(allow_tf32, "value", allow_tf32)
        return _orig(
            input,
            other,
            acc=acc,
            allow_tf32=bool(allow_tf32),
            max_num_imprecise_acc=max_num_imprecise_acc,
            out_dtype=out_dtype,
            _builder=_builder,
        )

    # Triton 2's dependency hasher requires non-JIT callees to be in a `triton.` module.
    dot.__module__ = getattr(_orig, "__module__", "triton.language.core")
    dot.__qualname__ = getattr(_orig, "__qualname__", "dot")
    tl.dot = dot
    tlc.dot = dot
    _SHIM_STATE.update(installed=True, word="t2shim")
    return "t2shim"


def kernel():
    """Return the flash_triattn kernel module, or raise `Refused` if unavailable."""
    from ..kernels import flash_triattn_serve as F1

    try:
        F1.require()
        return F1.kernel_module()
    except F1.Refusal as r:
        raise Refused(f"kernel:{r.kind}", str(r)) from None


def kernel_impl() -> str:
    from ..kernels import flash_triattn_serve as F1

    return F1.kernel_impl()


def shape_key(q) -> str:
    s = tuple(int(x) for x in q.shape)
    if len(s) == 4:
        s = (1,) + s
    return "G%dxS%dxH%dxL%dxD%d" % (s[0], s[1], s[2], s[3], s[4])


def ledger(*, expected: Tuple[str, ...] = (), min_tokens: Optional[int] = None) -> Ledger:
    """Return a `Ledger` of counters for this kernel."""
    try:
        impl = kernel_impl()
    except Exception:
        impl = KERNEL
    return Ledger(STRATEGY, impl=impl, origin=None, min_tokens=min_tokens, expected=tuple(expected))


def canonical(q, k, v, bias):
    """View inputs as q, k, v [G, S, H, L, D] and bias [G, S or 1, H, Lq, Lk]."""
    if q.dim() == 4:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    if q.dim() != 5 or k.dim() != 5 or v.dim() != 5:
        raise Refused(
            "rank",
            f"q/k/v must be rank 4 [S,H,L,D] or rank 5 [G,S,H,L,D]; got {tuple(q.shape)} "
            f"{tuple(k.shape)} {tuple(v.shape)}",
        )
    G, S, H, Lq, D = (int(x) for x in q.shape)
    Lk = int(k.shape[3])
    if tuple(k.shape) != (G, S, H, Lk, D) or tuple(v.shape) != (G, S, H, Lk, D):
        raise Refused(
            "shape:kv", f"k/v must be [G,S,H,Lk,D] = [{G},{S},{H},Lk,{D}]; got {tuple(k.shape)} {tuple(v.shape)}"
        )
    while bias.dim() < 5:
        bias = bias.unsqueeze(0)
    if bias.dim() != 5:
        raise Refused("rank", f"bias must be rank 3..5; got {tuple(bias.shape)}")
    # A stride-0 sample axis means the bias is shared across samples.
    if int(bias.shape[1]) > 1 and bias.stride(1) == 0:
        bias = bias[:, :1]
    if int(bias.shape[0]) == 1 and G > 1 and int(bias.shape[1]) == G:
        bias = bias.transpose(0, 1)
    if int(bias.shape[2]) == 1 and H > 1:
        bias = bias.expand(bias.shape[0], bias.shape[1], H, bias.shape[3], bias.shape[4])
    if int(bias.shape[0]) == 1 and G > 1:
        bias = bias.expand(G, bias.shape[1], H, bias.shape[3], bias.shape[4])
    if tuple(bias.shape[2:]) != (H, Lq, Lk) or int(bias.shape[0]) != G:
        raise Refused(
            "shape:bias", f"bias must broadcast to [G,1,H,Lq,Lk] = [{G},1,{H},{Lq},{Lk}]; got {tuple(bias.shape)}"
        )
    return q, k, v, bias


def attention(
    q,
    k,
    v,
    bias,
    *,
    scale: float = 1.0,
    input_precision: str = "tf32",
    pad_head_dim: bool = True,
    per_sample: Optional[str] = None,
    config: Optional[Dict[str, int]] = None,
    exact_exp: Optional[bool] = None,
    out_dtype=None,
    triton2_shim: bool = True,
    allow_uncertified: bool = False,
):
    """Compute shared-bias attention and return `(out, event)`, or raise `Refused`.

    On triton 2, untested launch settings are rejected before compiling, since they can abort the
    compiler. `allow_uncertified=True` skips that check and should only be used in a subprocess.
    """
    torch = _torch()
    if input_precision not in IP_WORDS:
        raise Refused(f"ip:{input_precision}", f"input_precision must be one of {IP_WORDS}")
    if per_sample not in PER_SAMPLE_WORDS:
        raise Refused(f"per_sample:{per_sample}", f"per_sample must be one of {PER_SAMPLE_WORDS}")
    q, k, v, bias = canonical(q, k, v, bias)
    G, S, H, Lq, D = (int(x) for x in q.shape)
    Lk = int(k.shape[3])
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else q.dtype
    if dt not in (torch.float32, torch.bfloat16, torch.float16):
        raise Refused(f"dtype:{str(dt).replace('torch.', '')}", "supported dtypes are float32, bfloat16 and float16")
    if Lq < 1 or Lk < 1:
        raise Refused("shape:empty", f"Lq={Lq} Lk={Lk}")
    Dk = D
    if D not in SERVED_HEAD_DIMS:
        nxt = [d for d in SERVED_HEAD_DIMS if d > D]
        if not pad_head_dim or not nxt:
            raise Refused(
                f"head_dim:{D}",
                f"head dim {D} is not in the kernel's set {SERVED_HEAD_DIMS}" + ("" if nxt else " and exceeds 128"),
            )
        Dk = nxt[0]
    ip = input_precision
    dtype_word = str(dt).replace("torch.", "")
    words = []
    try:
        cw = certify(triton_major(), dtype_word, Dk, ip, Lq, Lk, config)
    except Refused:
        if not allow_uncertified:
            raise
        cw = None
        words.append("UNCERTIFIED-PROBE")
    if cw is not None and ":unverified(" in cw:
        words.append(cw[cw.index("unverified(") :])
        if cw not in _UNVERIFIED_SAID:
            _UNVERIFIED_SAID.add(cw)
            import sys

            print(
                f"[opt_core/shared_bias_attn] cell={cw}: this kernel configuration has not been "
                "verified, running it anyway.",
                file=sys.stderr,
                flush=True,
            )
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda):
        raise Refused("device:not_cuda", "q, k, v and bias must be CUDA tensors")
    if int(bias.shape[1]) != 1:
        if int(bias.shape[1]) != S:
            raise Refused("shape:bias", f"bias axis 1 must be 1 (shared) or S={S}; got {tuple(bias.shape)}")
        if per_sample != "rows1":
            raise Refused(
                "bias_per_sample",
                "the bias is not shared across samples (pass per_sample='rows1' to run it as G*S groups of one row)",
            )
        q, k, v = q.reshape(G * S, 1, H, Lq, D), k.reshape(G * S, 1, H, Lk, D), v.reshape(G * S, 1, H, Lk, D)
        bias = bias.reshape(G * S, 1, H, Lq, Lk)
        words.insert(0, "rows1")
    if Dk != D:
        pad = (0, Dk - D)
        q = torch.nn.functional.pad(q, pad)
        k = torch.nn.functional.pad(k, pad)
        v = torch.nn.functional.pad(v, pad)
        words.append(f"pad{D}to{Dk}")
    if dt == torch.float32 or ip != "tf32":
        shim = triton2_dot_shim() if triton2_shim else ("native" if (triton_major() or 0) >= 3 else None)
        if shim is None:
            raise Refused("triton_lt_3", "flash_triattn requires triton >= 3 when triton2_shim=False")
        if shim == "t2shim":
            if ip == "tf32x3":
                raise Refused("ip:tf32x3_triton2", "tf32x3 is not supported on triton 2 (only tf32 and ieee)")
            words.append("t2shim")
    mod = kernel()
    kind = dt, ip, q.shape, k.shape, config and str(config)
    if kind in _FAILED:  # Triton would compile a kernel that fails to build again at every call.
        raise Refused(*_FAILED[kind])
    try:
        out = mod.flash_triangle_attention(
            q,
            k,
            v,
            bias,
            mask=None,
            scale=float(scale),
            exact_exp=exact_exp,
            config=config,
            out_dtype=out_dtype,
            input_precision=ip,
        )
    except Exception as e:
        from ..oom import is_oom

        if is_oom(e):
            raise
        from ..kernels.safe_settings import is_build_failure

        error = f"launch:{type(e).__name__}", repr(e)[:400]
        if "build_failed" in str(e) or is_build_failure(e):  # Other errors may be temporary, like a time limit.
            _FAILED[kind] = error
        raise Refused(*error) from None
    if Dk != D:
        out = out[..., :D]
    if "rows1" in words:
        out = out.reshape(G, S, H, Lq, D)
    sw = getattr(mod, "settings_word", None)
    sw = sw() if callable(sw) else None
    if sw:
        words.append("settings=" + sw)
    event = "served:%s:%s" % (KERNEL, ip if dt == torch.float32 else str(dt).replace("torch.", "")) + "".join(
        ":" + w for w in words
    )
    return out, event


def reference(q, k, v, bias, *, scale: float = 1.0, dtype=None):
    """Compute unfused attention in float64 by default, as a reference."""
    torch = _torch()
    q, k, v, bias = canonical(q, k, v, bias)
    dt = torch.float64 if dtype is None else dtype
    qd, kd, vd, bd = q.to(dt), k.to(dt), v.to(dt), bias.to(dt)
    s = torch.matmul(qd, kd.transpose(-1, -2)) * float(scale) + bd
    return torch.matmul(torch.softmax(s, dim=-1), vd)


__all__ = [
    "STRATEGY", "KERNEL", "SERVED_HEAD_DIMS", "IP_WORDS", "CERTIFIED_CELLS", "Refused", "attention",
    "reference", "canonical", "certify", "cell_key", "shape_key", "ledger", "kernel", "kernel_impl",
    "triton2_dot_shim", "triton_major",
]
