"""Rebuild Protenix's fast LayerNorm extension to launch on the current CUDA stream.

Upstream launches on the legacy default stream, which CUDA graph capture misses. The rebuild only
adds the stream argument, with compiler flags as in protenix/model/layer_norm/torch_ext_compile.py.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import os
import re
import shutil
import time
from typing import Any, Dict, List

import torch

_LAUNCH_RE = re.compile(r"<<<\s*([^<>]*?)\s*>>>\s*\(")


def _patch_launch_sites(src: str) -> tuple[str, int]:
    """Add the current CUDA stream to every `<<<grid, block>>>` launch."""
    n = 0

    def repl(m):
        nonlocal n
        args = m.group(1)
        # Count top-level commas only, since dim3(a, b) contains commas.
        depth = 0
        top_commas = 0
        for ch in args:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                top_commas += 1
        if top_commas == 1:
            n += 1
            return f"<<<{args}, 0, at::cuda::getCurrentCUDAStream()>>>("
        return m.group(0)

    out = _LAUNCH_RE.sub(repl, src)
    return out, n


def build_stream_correct_fastln(build_dir: str, verbose: bool = False) -> Dict[str, Any]:
    import protenix.model.layer_norm as LNPKG
    from protenix.model.layer_norm.torch_ext_compile import compile as ptx_compile

    kdir = os.path.join(os.path.dirname(LNPKG.__file__), "kernel")
    os.makedirs(build_dir, exist_ok=True)
    rep: Dict[str, Any] = {"kernel_dir": kdir, "build_dir": build_dir, "source_sha256": {}, "patched_launches": {}}
    srcs: List[str] = []
    for fn in sorted(os.listdir(kdir)):
        p = os.path.join(kdir, fn)
        if not os.path.isfile(p):
            continue
        raw = open(p, "rb").read()
        rep["source_sha256"][fn] = hashlib.sha256(raw).hexdigest()
        text = raw.decode()
        if fn.endswith(".cu"):
            if "ATen/cuda/CUDAContext.h" not in text:
                text = "#include <ATen/cuda/CUDAContext.h>\n" + text
            text, n = _patch_launch_sites(text)
            rep["patched_launches"][fn] = n
        dst = os.path.join(build_dir, fn)
        # Rewrite only changed files so the cached build is reused.
        if not (os.path.isfile(dst) and open(dst).read() == text):
            open(dst, "w").write(text)
        if fn.endswith((".cu", ".cpp")):
            srcs.append(dst)
    rep["patched_source_sha256"] = {
        fn: hashlib.sha256(open(os.path.join(build_dir, fn), "rb").read()).hexdigest() for fn in rep["source_sha256"]
    }
    t0 = time.time()
    with open(os.path.join(build_dir, "building"), "a") as held:
        with contextlib.suppress(OSError):  # Clear a killed build's stale lock, or torch waits forever.
            fcntl.lockf(held, fcntl.LOCK_EX), os.remove(os.path.join(build_dir, "lock"))
        mod = ptx_compile(
            name="fast_layer_norm_cuda_v2_stream",
            sources=srcs,
            extra_include_paths=[build_dir],
            build_directory=build_dir,
        )
    rep["build_s"] = round(time.time() - t0, 1)
    rep["module"] = mod
    return rep


def default_build_dir() -> str:
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if root:
        return os.path.join(root, "fastln_stream")
    try:
        from torch.utils.cpp_extension import _get_build_directory

        return _get_build_directory("fastln_stream", False)
    except Exception:
        return os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions", "fastln_stream")


def _own_randn(device):
    """Return a seeded `torch.randn` that leaves the global RNG state alone."""
    return functools.partial(torch.randn, device=device, generator=torch.Generator(device).manual_seed(0))


def check_equal(orig, patched, device="cuda") -> Dict[str, Any]:
    """Check that the rebuilt extension matches the original bitwise."""
    randn = _own_randn(device)
    cases = []
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for rows, cols in ((1302, 128), (167, 384), (167 * 167, 128), (4096, 768), (33, 449), (7, 16), (1, 384)):
            x = randn(rows, cols, dtype=dtype) * 3
            w = randn(cols, dtype=dtype)
            b = randn(cols, dtype=dtype)
            eps = 1e-5
            o1 = orig.forward_with_both_affine(x, (cols,), w, b, eps)
            o2 = patched.forward_with_both_affine(x, (cols,), w, b, eps)
            torch.cuda.synchronize()
            eq = [bool(torch.equal(a, c)) for a, c in zip(o1, o2)]
            o3 = orig.forward_none_affine(x, (cols,), eps)
            o4 = patched.forward_none_affine(x, (cols,), eps)
            torch.cuda.synchronize()
            eq2 = [bool(torch.equal(a, c)) for a, c in zip(o3, o4)]
            cases.append(
                {
                    "dtype": str(dtype),
                    "rows": rows,
                    "cols": cols,
                    "both_affine_equal": eq,
                    "none_affine_equal": eq2,
                    "finite": bool(torch.isfinite(o2[0]).all()),
                }
            )
    ok = all(all(c["both_affine_equal"]) and all(c["none_affine_equal"]) and c["finite"] for c in cases)
    return {"all_bitwise_equal": ok, "n_cases": len(cases), "cases": cases}


def check_side_stream(patched, device="cuda") -> Dict[str, Any]:
    """Check the rebuilt extension on a side stream and under CUDA graph replay."""
    randn = _own_randn(device)
    x = randn(1302, 128) * 3
    w = randn(128)
    b = randn(128)
    ref = patched.forward_with_both_affine(x, (128,), w, b, 1e-5)[0].clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        y = x * 1.0  # Compute the input on the side stream to check stream ordering.
        out = patched.forward_with_both_affine(y, (128,), w, b, 1e-5)[0]
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    xs = x.clone()
    with torch.cuda.graph(g):
        og = patched.forward_with_both_affine(xs, (128,), w, b, 1e-5)[0]
    g.replay()
    torch.cuda.synchronize()
    return {
        "side_stream_equal": bool(torch.equal(out, ref)),
        "graph_replay_equal": bool(torch.equal(og, ref)),
        "graph_replay_finite": bool(torch.isfinite(og).all()),
    }


def install_stream_correct_fastln(build_dir: str = None, require_bitwise: bool = True) -> Dict[str, Any]:
    """Build, check and install the patched LayerNorm extension, and return a report."""
    import protenix.model.layer_norm.layer_norm as LN

    if getattr(LN, "_infopt_stream_patched", False):
        cached = getattr(LN, "_infopt_fastln_report", None)
        if isinstance(cached, dict) and cached.get("installed"):
            rep = dict(cached)
            rep["reason"] = (
                "already installed (cached equality report of the first install: " + str(cached.get("reason")) + ")"
            )
            rep["cached_report"] = True
            return rep
        return {"installed": True, "reason": "already installed (no cached equality report)", "cached_report": False}
    orig = LN.fast_layer_norm_cuda_v2
    build_dir = build_dir or default_build_dir()
    rep = build_stream_correct_fastln(build_dir)
    mod = rep.pop("module")
    rep["bitwise"] = check_equal(orig, mod)
    rep["side_stream"] = check_side_stream(mod)
    if require_bitwise and not rep["bitwise"]["all_bitwise_equal"]:
        raise RuntimeError(
            "output of the rebuilt fast LayerNorm extension is not bitwise equal to the original "
            f"output: {rep['bitwise']}"
        )
    LN.fast_layer_norm_cuda_v2 = mod
    LN._infopt_stream_patched = True
    LN._infopt_fastln_orig = orig
    rep["installed"] = True
    rep["cached_report"] = False
    if "reason" not in rep:
        rep["reason"] = "source rebuild loaded and checked (bitwise + side-stream)"
    LN._infopt_fastln_report = dict(rep)
    return rep


def uninstall_stream_correct_fastln():
    import protenix.model.layer_norm.layer_norm as LN

    if getattr(LN, "_infopt_stream_patched", False):
        LN.fast_layer_norm_cuda_v2 = LN._infopt_fastln_orig
        LN._infopt_stream_patched = False
        LN._infopt_fastln_report = None
