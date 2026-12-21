"""Check the fpf_apb kernels against recorded output hashes for this GPU and library stack.

Inputs come from an integer hash, so they are bit-reproducible on any machine.

    python -m opt_core.kernels.apb.fpf_apb.loadcheck
"""

from __future__ import annotations
import hashlib, json, math, os, sys
import torch
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
VEC = os.path.join(HERE, "VECTORS.json")


def det(shape, scale=1.0, salt=0, dtype=torch.float32, device="cuda"):
    """Return a deterministic tensor in [-scale, scale) built from an integer hash."""
    n = 1
    for s in shape:
        n *= s
    i = torch.arange(n, dtype=torch.int64, device=device)
    u = (i * 2654435761 + salt * 40503) % (1 << 32)
    x = (u.to(torch.float64) / float(1 << 32) - 0.5) * (2.0 * scale)  # fp64 represents 32-bit integers exactly.
    return x.to(dtype).reshape(shape)


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        if t.dtype != torch.bfloat16
        else t.detach().contiguous().cpu().view(torch.int16).numpy().tobytes()
    ).hexdigest()


def cases():
    from .apb_triton import apb_views, precast16
    from .atom_triton import atom_apb
    from .pf_triton import pf_bias

    out = {}
    # N=72 is deliberately not a multiple of the tile size, 64.
    S, N, H, D = 5, 72, 16, 48
    q = det((S, N, H, D), 2.0, 1)
    k = det((S, N, H, D), 2.0, 2)
    v = det((S, N, H, D), 2.0, 3)
    g = det((S, N, H, D), 4.0, 4)
    b = det((H, N, N), 3.0, 5)
    out["dit_tf32x3_N72"] = apb_views(q, k, v, b, g, scale=1 / math.sqrt(D), out_dtype=torch.float32, opd="tf32x3")
    q16, k16, v16 = precast16(q, k, v)
    out["dit_fp16precast_N72"] = apb_views(q16, k16, v16, b, g, scale=1 / math.sqrt(D), out_dtype=torch.float32)
    out["dit_bf16in_N72"] = apb_views(
        q.bfloat16(), k.bfloat16(), v.bfloat16(), b, g.bfloat16(), scale=1 / math.sqrt(D), out_dtype=torch.bfloat16
    )
    S, N, H, D = 2, 333, 4, 32
    T = math.ceil(N / 32)
    q = det((S, N, H, D), 2.0, 11)
    k = det((S, N, H, D), 2.0, 12)
    v = det((S, N, H, D), 2.0, 13)
    g = det((S, N, H, D), 4.0, 14)
    b = det((1, H, T, 32, 128), 3.0, 15)
    out["atom_tf32rn_N333"] = atom_apb(q, k, v, b, g, out_dtype=torch.float32, opd="tf32rn")
    N, C, Hh = 52, 256, 16
    z = det((N, N, C), 3.0, 21, dtype=torch.bfloat16)
    lnw = det((C,), 0.5, 22) + 1.0
    lnb = det((C,), 0.2, 23)
    Wz = det((Hh, C), 0.1, 24)
    out["pf_bias_N52"] = pf_bias(z, lnw, lnb, Wz, 1e-5, out_dtype=torch.float32)[:, :, :N].contiguous()
    q = det((1, N, Hh, 24), 2.0, 25, dtype=torch.bfloat16)
    k = det((1, N, Hh, 24), 2.0, 26, dtype=torch.bfloat16)
    v = det((1, N, Hh, 24), 2.0, 27, dtype=torch.bfloat16)
    g = det((1, N, Hh, 24), 4.0, 28, dtype=torch.bfloat16)
    out["pf_core_bf16_N52"] = apb_views(
        q, k, v, out["pf_bias_N52"], g, scale=1 / math.sqrt(24), out_dtype=torch.bfloat16
    )
    torch.cuda.synchronize()
    return out


def key():
    import triton

    return (
        f"cc{'%d%d' % torch.cuda.get_device_capability()}|triton{triton.__version__}|torch"
        f"{torch.__version__.split('+')[0]}"
    )


def compute():
    """Run the test cases and return {name: {sha256, shape, dtype, finite}}."""
    res = cases()
    return {
        name: {
            "sha256": sha(t),
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
            "finite": bool(torch.isfinite(t.float()).all()),
        }
        for name, t in res.items()
    }


def main(argv):
    got = compute()
    k = key()
    db = (
        json.loads(Path(VEC).read_text())
        if os.path.exists(VEC)
        else {"schema": "fpf_vectors/v1", "generator": "protenix_fpf_apb.loadcheck.det", "expected": {}}
    )
    exp = db["expected"].get(k)
    if exp is None:
        print(
            f"loadcheck: no expected vectors for {k} (available: {sorted(db['expected'])}). Outputs were computed but "
            f"not compared, finite={all(v['finite'] for v in got.values())}"
        )
        return 2
    bad = [n for n in exp if got.get(n, {}).get("sha256") != exp[n]["sha256"]]
    for n in sorted(got):
        print(
            ("OK   " if n not in bad else "DIFF ")
            + f"{n:24s} {got[n]['dtype']:8s} {got[n]['shape']} {got[n]['sha256'][:16]}"
        )
    print("loadcheck:", "PASS" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
