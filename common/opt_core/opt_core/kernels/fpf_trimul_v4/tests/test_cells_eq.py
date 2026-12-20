"""Check that the TMA-descriptor trimul kernels match the kernels they replace bit for bit."""

import argparse, sys
import torch

from .. import kernels as K, kdesc as KD, generic as G

SERVED_GATE = KD.N_MIN_DESC

NEW = {
    "k1": {"impl": "tma2", "BM": 128, "BN": 32, "num_warps": 4, "num_stages": 3},
    "k3": {"impl": "tma", "BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
    "overrides": {},
}
OLD = (
    {
        "k1": {"impl": "tma", "BM": 128, "BN": 32, "num_warps": 4, "num_stages": 3},
        "k3": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
        "overrides": {},
    },
    {
        "k1": {"impl": "tma", "BM": 64, "BN": 32, "num_warps": 4, "num_stages": 3},
        "k3": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
        "overrides": {},
    },
)


def weights(dev, C=128, D=128, seed=0):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=g) * scale).to(dev)
    return G.pack_weights(
        ln_in_w=1 + 0.1 * r(C),
        ln_in_b=0.1 * r(C),
        ln_out_w=1 + 0.1 * r(D),
        ln_out_b=0.1 * r(D),
        w_ag=r(D, C, scale=C**-0.5),
        w_ap=r(D, C, scale=C**-0.5),
        w_bg=r(D, C, scale=C**-0.5),
        w_bp=r(D, C, scale=C**-0.5),
        w_o=r(C, D, scale=D**-0.5),
        w_og=r(C, C, scale=C**-0.5),
    )


def synthetic(dev, N, B, mask_kind, seed, C=128):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    z = (
        (torch.randn(B, N, N, C, generator=g) * (1 + torch.rand(C, generator=g)) + 2 * torch.randn(C, generator=g))
        .to(dev)
        .to(torch.bfloat16)
    )
    if mask_kind == "none":
        return z, None
    if mask_kind == "pad":
        m = torch.ones(B, N, N)
        k = max(1, int(0.07 * N))
        m[:, -k:, :] = 0
        m[:, :, -k:] = 0
    elif mask_kind == "rand":
        m = (torch.rand(B, N, N, generator=g) < 0.9).float()
    else:
        m = (torch.rand(N, N, generator=g) < 0.9).float()
    return z, m.to(dev)


def one(tag, z, mask, w, fails):
    for outgoing in (True, False):
        for residual in (False, True):
            a = K.trimul_v4_forward(z, outgoing, mask, w, NEW, residual=residual)
            outs = [K.trimul_v4_forward(z, outgoing, mask, w, old, residual=residual) for old in OLD]
            torch.cuda.synchronize()
            for k, b in enumerate(outs):
                eq = torch.equal(a, b)
                line = "%s %s %s residual=%d vs old%d" % (
                    "EQUAL" if eq else "DIFF ",
                    tag,
                    "out" if outgoing else "in ",
                    int(residual),
                    k,
                )
                if not eq:
                    line += "  n_diff=%d max|diff|=%.3g" % (
                        int((a != b).sum()),
                        float((a.float() - b.float()).abs().max()),
                    )
                    fails.append(line)
                print(line, flush=True)
            del a, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="128,200,257,384,512,1023")
    ap.add_argument("--large", action="store_true")
    a = ap.parse_args()
    KD.N_MIN_DESC = 128  # Lower the descriptor-kernel threshold to 128 so sizes below the default one are tested too.
    dev = torch.device("cuda")
    import triton

    print(
        "env torch %s triton %s device %s cc %s HAS_TD %s"
        % (
            torch.__version__,
            triton.__version__,
            torch.cuda.get_device_name(),
            torch.cuda.get_device_capability(),
            KD.HAS_TD,
        ),
        flush=True,
    )
    if not (KD.HAS_TD and K.HAS_DESC and torch.cuda.get_device_capability()[0] >= 9):
        print("RESULT SKIPPED (the descriptor cells do not build on this stack)")
        sys.exit(0)
    w = weights(dev)
    fails = []
    sizes = [int(s) for s in a.sizes.split(",")] + ([2000] if a.large else [])
    for N in sizes:
        for B in (1, 2) if N <= 384 else (1,):
            for mk in ("none", "pad", "rand", "shared"):
                z, m = synthetic(dev, N, B, mk, seed=N + B)
                one("synthetic:N%d:B%d:%s" % (N, B, mk), z, m, w, fails)
                del z, m
        torch.cuda.empty_cache()
    print(
        "served gate: plane extent Np >= %d take the descriptor cells (kdesc.N_MIN_DESC); compared here from Np >= 128"
        % SERVED_GATE,
        flush=True,
    )
    print("RESULT", "EQUAL" if not fails else "DIFFERENT (%d cases)" % len(fails), flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
