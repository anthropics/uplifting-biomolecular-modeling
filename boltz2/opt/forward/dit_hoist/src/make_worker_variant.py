#!/usr/bin/env python3
"""Write a copy of a Boltz-2 worker script that can also use the diffusion sampler optimizations.

usage: python make_worker_variant.py BASE OUT

  BASE   One of the kit's bz_worker_lev*.py scripts.
  OUT    The script to write. An existing file is overwritten.

The new script logs the time spent in AtomDiffusion.sample. It applies an optimization only if its variable is set:
  BOLTZ_GRAPH_DIFFUSION=graph|predraw   Apply boltz_graph_patch. With graph, each denoiser step runs as a CUDA graph.
  BOLTZ_DIT_HOIST=1|2                   Apply boltz_dit_hoist, which reuses values that are the same at every step.

Exit codes: 0 success, 1 failure or wrong number of arguments, 2 BASE does not have the expected lines.
"""

import sys, hashlib, re

BLOCK1 = '''# BZ2DIT: optional diffusion sampler optimizations. The CUDA graph patch goes first, so that the hoist wraps it.
_gd_mode = os.environ.get("BOLTZ_GRAPH_DIFFUSION", "0").lower()
_BGP = _DH = None
if _gd_mode not in ("0", "off", ""):
    import boltz_graph_patch as _BGP; LOG["env"]["graph_diffusion"] = _BGP.apply(_gd_mode); ev("graph_patch", mode=LOG["env"]["graph_diffusion"])
if os.environ.get("BOLTZ_DIT_HOIST", "0").lower() not in ("0", "off", "", "false"):
    import boltz_dit_hoist as _DH; LOG["env"]["dit_hoist"] = _DH.apply(); ev("dit_hoist", level=LOG["env"]["dit_hoist"])
from boltz.model.modules.diffusionv2 import AtomDiffusion as _AD
_SAMP = {"s": None}; _AD._bz2dit_timed_inner = _AD.sample
def _bz2dit_timed_sample(self, *a, **k):
    torch.cuda.synchronize(); _t = time.time(); r = _AD._bz2dit_timed_inner(self, *a, **k); torch.cuda.synchronize(); _SAMP["s"] = round(time.time() - _t, 4); return r
_bz2dit_timed_sample._dit_hoist = getattr(_AD.sample, "_dit_hoist", False); _bz2dit_timed_sample._bgp_patched = getattr(_AD.sample, "_bgp_patched", False)
_AD.sample = _bz2dit_timed_sample
'''
BLOCK2 = '''    d["sampler_s"] = _SAMP["s"]
    if _BGP is not None: d.update({"graph_" + k: v for k, v in (_BGP.STATS.get("last") or {}).items() if k in ("sampler_mode", "n_replay", "n_capture", "captures_total", "capture_s_last", "capture_pool_gb_last", "n_tokens", "release_min_tokens", "released", "headroom_gated", "projected_gib", "transient_gib", "need_gib", "free_gib")})
    else: d["graph_sampler_mode"] = "stock"
    if _DH is not None: d.update({"hoist_" + k: v for k, v in (_DH.STATS.get("last") or {}).items() if k in ("hoist_level", "net_calls", "cache_builds", "cache_refreshes", "captured_with_cache", "capture_stock_fallbacks", "cache_mb", "n_caches", "cache_released", "headroom_gated", "projected_cache_gib", "free_gib", "token_gated", "max_tokens")})
'''


def main(base, out):
    src = open(base).read().split("\n")
    # Insert BLOCK1 after the trunk optimizations are applied, else after the `imports_done` event.
    a1 = [i for i, l in enumerate(src) if "list(_LEV.apply())" in l]
    if a1:
        i1 = a1[0] + (1 if a1[0] + 1 < len(src) and src[a1[0] + 1].startswith("import atexit as _ax") else 0)
    else:
        a1 = [i for i, l in enumerate(src) if l.startswith('ev("imports_done"')]
        if not a1:
            print("anchor 1 (the imports_done event line) not found in", base)
            sys.exit(2)
        i1 = a1[0]
    a2 = [i for i, l in enumerate(src) if re.match(r'\s+d\["model_s"\] = round\(time\.time\(\) - t, 3\)', l)]
    if len(a2) != 1:
        print("anchor 2 (the model_s line in the predict_step wrapper) must appear exactly once in", base, a2)
        sys.exit(2)
    i2 = a2[0]
    assert i1 < i2
    out_lines = (
        src[: i1 + 1]
        + BLOCK1.rstrip("\n").split("\n")
        + src[i1 + 1 : i2 + 1]
        + BLOCK2.rstrip("\n").split("\n")
        + src[i2 + 1 :]
    )
    txt = "\n".join(out_lines)
    compile(txt, out, "exec")
    open(out, "w").write(txt)
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    print(
        f"worker variant written: {out} (sha256 {h(out)}), based on {base} (sha256 {h(base)}) with "
        f"sampler code inserted after lines {i1 + 1} and {i2 + 1}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
