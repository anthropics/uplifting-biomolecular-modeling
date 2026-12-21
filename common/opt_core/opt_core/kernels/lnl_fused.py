"""Triton kernels that fuse LayerNorm into the linear layers of pairformer pair ops.

They round to bf16 where upstream does under autocast, but accumulation order differs, so outputs
are not bit-identical.

CUDA only. The last dim C must be a power of two.
"""

import torch, triton, triton.language as tl

_TCFG_ALL = [
    triton.Config({"BM": 128, "BH": 64}, num_warps=8, num_stages=2),
    triton.Config({"BM": 64, "BH": 64}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BH": 128}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BH": 128}, num_warps=8, num_stages=1),
    triton.Config({"BM": 128, "BH": 64}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128, "BH": 128}, num_warps=8, num_stages=2),
    triton.Config({"BM": 256, "BH": 64}, num_warps=8, num_stages=2),
    triton.Config({"BM": 256, "BH": 128}, num_warps=16, num_stages=2),
    triton.Config({"BM": 64, "BH": 64}, num_warps=4, num_stages=3),
]
import json as _json, os as _os

from opt_core.kernels import safe_settings as _safe


def _cc_key():
    try:
        return "%d.%d" % torch.cuda.get_device_capability()
    except Exception:
        return "unknown"


class BuildFailed(RuntimeError):
    """Raised when a kernel fails to build and has no working fallback."""

    kind = "build_failed"


_NET = _safe.SafeNet("lnl_fused", refused=BuildFailed)
_ROW_STATE: dict = {}  # Tile source per kernel: "row" (tile table), "none" (default tile) or "all" (full autotune).
_SAFE_LEVER = {"_fused_transition_kernel": "lnl:transition", "_ln_linear_kernel": "lnl:ln_linear"}


def _safe_config(kernel_name):
    """Return the kernel's fallback Triton config for this GPU."""
    row = _safe.safe_row(_SAFE_LEVER[kernel_name], None if _cc_key() == "unknown" else _cc_key())
    s = dict(row["settings"])
    return triton.Config(
        {k: v for k, v in s.items() if k not in ("num_warps", "num_stages")},
        num_warps=int(s.get("num_warps", 4)),
        num_stages=int(s.get("num_stages", 1)),
    )


def safe_state():
    return _NET.snapshot()


def settings_word():
    return _NET.word()


def cells_note():
    return _NET.note()


def _tile_table():
    """Load the per-GPU tile table, {compute capability: {kernel: {autotune key: config}}}."""
    p = _os.environ.get("PF_LNL_TILES") or _os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)), "lnl_fused.tiles_by_arch.json"
    )
    try:
        with open(p) as fh:
            return _json.load(fh)
    except Exception as e:
        if _TILES_STATE.get("error") is None:
            _TILES_STATE["error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
            import sys

            print(
                "[opt_core/lnl_fused] Could not read the tile table (%s: %s). Using the default tile for all "
                "kernels (tiles=unreadable)" % (p, _TILES_STATE["error"]),
                file=sys.stderr,
                flush=True,
            )
        return {}


_TILES_STATE = {"error": None}


def tiles_state():
    return None if _TILES_STATE.get("error") is None else "unreadable:" + _TILES_STATE["error"]


class _PinnedTiles(dict):
    """Autotuner cache that returns a config for every key without benchmarking."""

    def __init__(self, pins, principal):
        super().__init__(pins)
        self.principal = principal
        self.untabled = []

    def __contains__(self, key):  # Always true so the autotuner never benchmarks.
        return True

    def __missing__(self, key):
        k = str(key)
        if k not in self.untabled:
            self.untabled.append(k)
        return self.principal


_PINS: dict = {}


def _row_pins(row, configs):
    """Return ({autotune key: Config}, most common Config) from a kernel's tuned entries."""
    import ast as _ast
    from collections import Counter

    def sig_of(cfg):
        return (
            tuple(sorted((k, int(v)) for k, v in cfg.items() if k not in ("num_warps", "num_stages"))),
            int(cfg.get("num_warps", 4)),
            int(cfg.get("num_stages", 2)),
        )

    by_sig = {
        (tuple(sorted((k, int(v)) for k, v in dict(c.kwargs).items())), int(c.num_warps), int(c.num_stages)): c
        for c in configs
    }
    pins, count = {}, Counter()
    for key_str, cfg in row.items():
        c = by_sig.get(sig_of(cfg))
        if c is None:
            continue
        count[sig_of(cfg)] += 1
        try:
            key = _ast.literal_eval(key_str)
        except (ValueError, SyntaxError):
            continue
        pins[key if isinstance(key, tuple) else (key,)] = c
    principal = by_sig[count.most_common(1)[0][0]] if count else configs[0]
    return pins, principal


def _configs_for(kernel_name, full):
    """Return this GPU's candidate configs and record which one each autotune key uses."""
    if _os.environ.get("PF_LNL_AUTOTUNE_ALL", "0") == "1":
        _ROW_STATE[kernel_name] = "all"
        return full
    row = _tile_table().get(_cc_key(), {}).get(kernel_name)
    if not row:
        _ROW_STATE[kernel_name] = "none"
        _PINS[kernel_name] = _PinnedTiles({}, full[0])
        return full[:1]
    _ROW_STATE[kernel_name] = "row"
    seen, out = set(), []
    for cfg in row.values():
        kw = {k: v for k, v in cfg.items() if k not in ("num_warps", "num_stages")}
        sig = (tuple(sorted(kw.items())), cfg.get("num_warps"), cfg.get("num_stages"))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(triton.Config(kw, num_warps=int(cfg.get("num_warps", 4)), num_stages=int(cfg.get("num_stages", 2))))
    if not out:
        _PINS[kernel_name] = _PinnedTiles({}, full[0])
        return full[:1]
    pins, principal = _row_pins(row, out)
    _PINS[kernel_name] = _PinnedTiles(pins, principal)
    return out


def _run(kernel_name, autotuner, launch):
    """Launch the kernel, using the fallback config if the tuned configs fail to build."""
    where = _safe.where_word(None if _cc_key() == "unknown" else _cc_key(), _safe.triton_mm())
    safe = [_safe_config(kernel_name)]

    def sig(cfgs):
        return [
            (
                sorted(dict(c.kwargs).items()),
                c.num_warps,
                c.num_stages,
                getattr(c, "num_ctas", None),
                getattr(c, "maxnreg", None),
            )
            for c in cfgs
        ]

    def build(cfgs):
        if sig(autotuner.configs) != sig(cfgs):  # Changing the config list makes cached autotune results stale.
            autotuner.configs = list(cfgs)
            cache = getattr(autotuner, "cache", None)
            if isinstance(cache, dict) and not isinstance(cache, _PinnedTiles):
                cache.clear()
            if sig(cfgs) == sig(safe):
                autotuner.cache = _PinnedTiles({}, cfgs[0])
        elif (
            kernel_name in _PINS
            and not isinstance(getattr(autotuner, "cache", None), _PinnedTiles)
            and _ROW_STATE.get(kernel_name) != "all"
        ):
            autotuner.cache = _PINS[kernel_name]
        return launch()

    if _ROW_STATE.get(kernel_name) == "none" and not _NET.on:
        _NET.inform(
            "no tuned configuration for compute capability %s" % _cc_key(), where, tuned=_safe.table_ccs(_tile_table())
        )
    return _NET.run(build, list(autotuner.configs), safe, where=where)


def pinned_state():
    """Summarize each kernel's use of the tile table."""
    out = {}
    for name in ("_fused_transition_kernel", "_ln_linear_kernel"):
        pc = _PINS.get(name)
        out[name] = {
            "mode": _ROW_STATE.get(name, "-"),
            "pinned_keys": (len(dict.keys(pc)) if pc is not None else 0),
            "untabled": (list(pc.untabled) if pc is not None else []),
        }
    return out


def autotune_report():
    """Return a report of the autotuner's cached configs."""
    rep = {}
    for name, obj in (
        ("_fused_transition_kernel", globals().get("_fused_transition_kernel")),
        ("_ln_linear_kernel", globals().get("_ln_linear_kernel")),
    ):
        cache = getattr(obj, "cache", None) or {}
        r = {}
        for key, cfg in cache.items():
            try:
                r[str(key)] = {
                    **{k: int(v) for k, v in cfg.kwargs.items()},
                    "num_warps": int(cfg.num_warps),
                    "num_stages": int(cfg.num_stages),
                }
            except Exception as e:
                r[str(key)] = {"error": repr(e)[:80]}
        rep[name] = r
    return {"cc": _cc_key(), "triton": triton.__version__, "kernels": rep}


_TCFG = _configs_for("_fused_transition_kernel", _TCFG_ALL)


@triton.autotune(configs=_TCFG, key=["MB", "C", "HID", "RESIDUAL"])
@triton.jit
def _fused_transition_kernel(
    X, Y, LNW, LNB, W1, W2, W3, M, MB, eps,
    C: tl.constexpr,
    HID: tl.constexpr,
    RESIDUAL: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = tl.arange(0, C)
    x = tl.load(X + rows[:, None].to(tl.int64) * C + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / C
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(LNW + cols).to(tl.float32)
    b = tl.load(LNB + cols).to(tl.float32)
    y16 = (xc * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    acc = tl.zeros([BM, C], dtype=tl.float32)
    for h0 in range(0, HID, BH):
        hcols = h0 + tl.arange(0, BH)
        w1t = tl.load(W1 + hcols[None, :] * C + cols[:, None])
        w2t = tl.load(W2 + hcols[None, :] * C + cols[:, None])
        a = tl.dot(y16, w1t)
        g = tl.dot(y16, w2t)
        a16 = a.to(tl.bfloat16).to(tl.float32)  # Round to bf16 where upstream does.
        g16 = g.to(tl.bfloat16).to(tl.float32)
        s16 = (a16 / (1.0 + tl.exp(-a16))).to(tl.bfloat16).to(tl.float32)
        h16 = (s16 * g16).to(tl.bfloat16)
        w3t = tl.load(W3 + cols[None, :] * HID + hcols[:, None])
        acc += tl.dot(h16, w3t)
    if RESIDUAL:
        outv = (x + acc.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    else:
        outv = acc.to(tl.bfloat16)
    tl.store(Y + rows[:, None].to(tl.int64) * C + cols[None, :], outv, mask=rmask[:, None])


def fused_transition(x, ln_w, ln_b, W1, W2, W3, eps=1e-5, residual=False):
    """Compute linear_3(silu(linear_1(LN(x))) * linear_2(LN(x))), optionally plus x.

    x is [..., C], W1 and W2 are [HID, C], W3 is [C, HID]. Residual requires bf16 x.
    """
    C = x.shape[-1]
    HID = W1.shape[0]
    assert W1.shape == (HID, C) and W2.shape == (HID, C) and W3.shape == (C, HID)
    xs = x.contiguous().view(-1, C)
    M = xs.shape[0]
    y = torch.empty((M, C), device=x.device, dtype=torch.bfloat16)
    MB = 0 if M < 65536 else (1 if M < 400000 else 2)  # Bucket the row count for the autotune key.
    grid = lambda meta: (triton.cdiv(M, meta["BM"]),)
    _run("_fused_transition_kernel", _fused_transition_kernel, lambda: _fused_transition_kernel[grid](xs, y, ln_w, ln_b, W1, W2, W3, M, MB, eps, C=C, HID=HID, RESIDUAL=bool(residual)))
    return y.view(x.shape)


_LCFG_ALL = [
    triton.Config({"BM": 64}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128}, num_warps=8, num_stages=2),
    triton.Config({"BM": 256}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64}, num_warps=2, num_stages=3),
]
_LCFG = _configs_for("_ln_linear_kernel", _LCFG_ALL)


@triton.autotune(configs=_LCFG, key=["MB", "C", "NOUT", "WRITE_Y", "TRANSPOSE"])
@triton.jit
def _ln_linear_kernel(
    X, Y, OUT, LNW, LNB, W, M, MB, I, J, eps,
    C: tl.constexpr,
    NOUT: tl.constexpr,
    WRITE_Y: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = tl.arange(0, C)
    r64 = rows.to(tl.int64)
    x = tl.load(X + r64[:, None] * C + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / C
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(LNW + cols).to(tl.float32)
    b = tl.load(LNB + cols).to(tl.float32)
    y16 = (xc * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    if WRITE_Y:
        if TRANSPOSE:
            bidx = r64 // (I * J)
            rem = r64 - bidx * (I * J)
            ii = rem // J
            jj = rem - ii * J
            dst = bidx * (I * J) + jj * I + ii
        else:
            dst = r64
        tl.store(Y + dst[:, None] * C + cols[None, :], y16, mask=rmask[:, None])
    ncols = tl.arange(0, NOUT)
    wt = tl.load(W + ncols[None, :] * C + cols[:, None])
    o = tl.dot(y16, wt)
    tl.store(OUT + r64[:, None] * NOUT + ncols[None, :], o.to(tl.bfloat16), mask=rmask[:, None])


def ln_linear(x, ln_w, ln_b, W, eps=1e-5, write_y=False, transpose=False):
    """Return (LN(x) if write_y else None, LN(x) @ W.T) in bf16.

    x is [B, I, J, C] or [I, J, C]. W is [NOUT, C] with NOUT a power of two >= 16. With transpose,
    the returned LN(x) has I and J swapped.
    """
    squeeze = x.dim() == 3
    x4 = x.unsqueeze(0) if squeeze else x
    B, I, J, C = x4.shape
    NOUT = W.shape[0]
    xs = x4.contiguous().view(-1, C)
    M = xs.shape[0]
    out = torch.empty((B, I, J, NOUT), device=x.device, dtype=torch.bfloat16)
    y = (
        torch.empty((B, J, I, C) if transpose else (B, I, J, C), device=x.device, dtype=torch.bfloat16)
        if write_y
        else out
    )
    MB = 0 if M < 65536 else (1 if M < 400000 else 2)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]),)
    _run("_ln_linear_kernel", _ln_linear_kernel, lambda: _ln_linear_kernel[grid](xs, y, out, ln_w, ln_b, W, M, MB, I, J, eps, C=C, NOUT=NOUT, WRITE_Y=bool(write_y), TRANSPOSE=bool(transpose)))
    if squeeze:
        out = out[0]
        y = y[0] if write_y else None
    return (y if write_y else None), out


@triton.jit
def _gate_transpose_kernel(
    O, G, Y, I, J, ldg, goff, H: tl.constexpr, D: tl.constexpr, BR: tl.constexpr, TRANSPOSE: tl.constexpr
):
    pid = tl.program_id(0)
    nj = tl.cdiv(J, BR)
    bi = pid // nj
    jb = pid - bi * nj
    b = bi // I
    i = bi - b * I
    js = jb * BR + tl.arange(0, BR)
    jm = js < J
    cs = tl.arange(0, H * D)
    h = cs // D
    d = cs - h * D
    bi64 = bi.to(tl.int64)
    o_ptr = O + ((bi64 * H + h[None, :]) * J + js[:, None]) * D + d[None, :]
    o = tl.load(o_ptr, mask=jm[:, None], other=0.0).to(tl.float32)
    g_ptr = G + (bi64 * J + js[:, None]) * ldg + goff + cs[None, :]
    g = tl.load(g_ptr, mask=jm[:, None], other=0.0).to(tl.float32)
    s16 = (1.0 / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    y = (o * s16).to(tl.bfloat16)
    if TRANSPOSE:
        y_ptr = Y + ((b.to(tl.int64) * J + js[:, None]) * I + i) * (H * D) + cs[None, :]
    else:
        y_ptr = Y + (bi64 * J + js[:, None]) * (H * D) + cs[None, :]
    tl.store(y_ptr, y, mask=jm[:, None])


def gate_transpose(o, g_src, goff, transpose):
    """Apply sigmoid gates to the attention output, optionally swapping I and J.

    o is [B, I, H, J, D]. Gate logits are g_src[..., goff:goff + H*D].
    """
    B, I, H, J, D = o.shape
    ldg = g_src.shape[-1]
    assert o.is_contiguous() and g_src.is_contiguous() and g_src.shape[:3] == (B, I, J)
    y = torch.empty((B, J, I, H * D) if transpose else (B, I, J, H * D), device=o.device, dtype=torch.bfloat16)
    BR = 64
    grid = (B * I * triton.cdiv(J, BR),)
    try:
        _gate_transpose_kernel[grid](
            o, g_src, y, I, J, ldg, goff, H=H, D=D, BR=BR, TRANSPOSE=bool(transpose), num_warps=4
        )
    except _safe.catchable() as e:  # This kernel has no fallback config.
        if not _safe.is_build_failure(e):
            raise
        raise BuildFailed(
            "lnl_fused: the gate/transpose kernel failed to build (%s): %s: %s. Run with `--mode off` or "
            "disable this optimization."
            % (
                _safe.where_word(None if _cc_key() == "unknown" else _cc_key(), _safe.triton_mm()),
                type(e).__name__,
                str(e)[:200],
            )
        ) from e
    return y
