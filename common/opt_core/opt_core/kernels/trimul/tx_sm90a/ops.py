# SPDX-License-Identifier: Apache-2.0
"""Fused SM90 triangle multiplication: custom kernels around a cuBLAS bmm."""

import hashlib, importlib.util, json, math, os, sys
import torch
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
C = 256
_EXT = None
_STATE = {"loaded": None, "loadcheck": None}


class TrimulTxUnavailable(RuntimeError):
    def __init__(self, reason):
        super().__init__("protenix_fpf_trimul_tx cannot run: " + reason)
        self.reason = reason


def abi_tag():
    import sysconfig

    return "torch%s-%s-sm90" % (torch.__version__, sysconfig.get_config_var("SOABI"))


def legacy_abi_tag():
    tv = torch.__version__.split("+")[0].split(".")
    return "torch%s%s_cu%s_sm90" % (tv[0], tv[1], (torch.version.cuda or "none").replace(".", ""))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load():
    """Load and verify the prebuilt extension for this ABI."""
    global _EXT
    if _EXT is not None:
        return _EXT
    man_path = os.path.join(HERE, "prebuilt", "manifest.json")
    if not os.path.exists(man_path):
        raise TrimulTxUnavailable("prebuilt/manifest.json not found")
    man = json.loads(Path(man_path).read_text())
    tag = abi_tag()
    ent = man.get("binaries", {}).get(tag)
    if ent is None and legacy_abi_tag() in man.get("binaries", {}):
        tag = legacy_abi_tag()
        ent = man["binaries"][tag]
    if ent is None:
        raise TrimulTxUnavailable(
            "no prebuilt binary for ABI tag %s (available: %s)" % (tag, sorted(man.get("binaries", {})))
        )
    so = os.path.join(HERE, "prebuilt", ent["file"])
    if not os.path.exists(so):
        raise TrimulTxUnavailable("binary %s listed in the manifest is absent" % ent["file"])
    from opt_core.gates import binary_refusal  # noqa: PLC0415

    why = binary_refusal(so)
    if why:
        raise TrimulTxUnavailable("binary %s cannot be used: %s" % (ent["file"], why))
    got = _sha256(so)
    if got != ent["sha256"]:
        raise TrimulTxUnavailable(
            "binary sha256 %s.. does not match the manifest checksum %s.. (%s)"
            % (got[:12], ent["sha256"][:12], ent["file"])
        )
    spec = importlib.util.spec_from_file_location(ent["module"], so)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    _EXT = ext
    _STATE["loaded"] = {"tag": tag, "file": ent["file"], "sha256": got[:16], "toolchain": ent.get("toolchain")}
    _loadcheck(man)
    return _EXT


def _closed_form_inputs(N, dev):
    i = torch.arange(N, dtype=torch.float64, device=dev)
    c = torch.arange(C, dtype=torch.float64, device=dev)
    z = (
        (
            torch.sin(0.37 * i[:, None, None] + 0.11 * c[None, None, :]) * 3.0
            + torch.cos(0.23 * i[None, :, None] - 0.07 * c[None, None, :]) * 2.0
            + 0.5 * torch.sin(0.013 * (i[:, None, None] * i[None, :, None]) + 0.5 * c[None, None, :])
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    mask = ((i[:, None] * 7 + i[None, :] * 3) % 11 != 0).to(torch.float32).contiguous()
    o = torch.arange(2 * C, dtype=torch.float64, device=dev)

    def mat(rows, a, b):
        r = torch.arange(rows, dtype=torch.float64, device=dev)
        return (torch.sin(a * r[:, None] + b * c[None, :]) * 0.0625).float()

    class M:
        pass

    m = M()
    lin = lambda rows, a, b: type("L", (), {"weight": mat(rows, a, b)})()
    m.linear_a_g, m.linear_b_g = lin(C, 0.31, 0.17), lin(C, 0.29, 0.19)
    m.linear_a_p, m.linear_b_p = lin(C, 0.23, 0.13), lin(C, 0.21, 0.11)
    m.linear_z, m.linear_g = lin(C, 0.37, 0.07), lin(C, 0.41, 0.05)
    ln = lambda a: type(
        "LN", (), {"weight": (1.0 + 0.25 * torch.sin(a * c)).float(), "bias": (0.1 * torch.cos(a * c)).float()}
    )()
    m.layer_norm_in, m.layer_norm_out = ln(0.09), ln(0.07)
    return z, mask, pack_weights(m)


def _digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:32]


def _loadcheck(man):
    """Load-time numerical fingerprint on closed-form inputs (N = 160: two token tiles + a ragged edge): digests of the K1 planes and of the K3 output
    given fixed planes, for the fast-tier entry points (own LayerNorm order, padded planes) and for the exact-tier ones (stock LayerNorm order: K1 ->
    unpadded planes; K3 with either LN_out summation tree, N % 4 == 0 and N % 4 != 0), must equal the manifest's (these are this package's kernels: a
    mismatch means a broken binary -> refused by name); the cuBLAS contraction digest is recorded and compared for information only (cuBLAS may pick
    another kernel on another library version)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    N = 160
    z, mask, w = _closed_form_inputs(N, dev)
    ab = k1(z, mask, w)
    x_fixed = (ab[:C].float() * 0.5 + ab[C:].float().flip(0) * 0.25).to(torch.bfloat16).contiguous()
    out = k3(x_fixed, z, w, residual=True)
    x = bmm(ab, True)
    abs_ = k1_stock_order(z, mask, w)  # exact tier: [512, 160, 160] unpadded planes, stock LayerNorm order
    xs_fixed = x_fixed[:, :N, :N].contiguous()
    outs2 = k3(xs_fixed, z, w, residual=True, lnmode=2)  # stock order, the N % 4 == 0 tree of the transposing LayerNorm
    # stock order, the N % 4 != 0 tree (numerically valid at any N; selected by N at run time)
    outs3 = k3(xs_fixed, z, w, residual=True, lnmode=3)
    torch.cuda.synchronize(dev)
    got = {
        "k1": _digest(ab),
        "k3": _digest(out),
        "bmm": _digest(x),
        "k1s": _digest(abs_),
        "k3s2": _digest(outs2),
        "k3s3": _digest(outs3),
    }
    want = man.get("loadcheck", {})
    _STATE["loadcheck"] = {"got": got, "want": want}
    bad = [k for k in ("k1", "k3", "k1s", "k3s2", "k3s3") if want.get(k) is not None and want[k] != got[k]]
    if bad:
        raise TrimulTxUnavailable(
            "load-time fingerprint mismatch for %s: the binary does not reproduce the recorded kernel output"
            % ",".join(bad)
        )
    if not want:
        sys.stderr.write(
            "[protenix_fpf_trimul_tx] loadcheck: the manifest contains no fingerprint, computed %s\n" % json.dumps(got)
        )
    elif want.get("bmm") not in (None, got["bmm"]):
        sys.stderr.write(
            "[protenix_fpf_trimul_tx] loadcheck: kernels OK. The cuBLAS contraction checksum differs from the "
            "recorded one with these library versions (informational).\n"
        )


def describe():
    st = _STATE["loaded"]
    return "protenix_fpf_trimul_tx %s [%s %s]" % (
        sys.modules[__package__].__version__ if __package__ in sys.modules else "?",
        st["tag"] if st else "not loaded",
        st["sha256"] if st else "",
    )


def pack_weights(m):
    with torch.no_grad():
        wg = torch.cat([m.linear_a_g.weight, m.linear_b_g.weight], 0).float()
        wp = torch.cat([m.linear_a_p.weight, m.linear_b_p.weight], 0).float()
        blocks = []
        for b in range(16):
            blocks.append(wg[32 * b : 32 * b + 32])
            blocks.append(wp[32 * b : 32 * b + 32])
        return dict(
            wgp=torch.cat(blocks, 0).to(torch.bfloat16).contiguous(),
            ln_in_w=m.layer_norm_in.weight.detach().float().contiguous(),
            ln_in_b=m.layer_norm_in.bias.detach().float().contiguous(),
            ln_out_w=m.layer_norm_out.weight.detach().float().contiguous(),
            ln_out_b=m.layer_norm_out.bias.detach().float().contiguous(),
            wgz=torch.cat([m.linear_g.weight, m.linear_z.weight], 0).detach().to(torch.bfloat16).contiguous(),
        )


def ceil16(n):
    return (n + 15) // 16 * 16


def k1(z, mask, w):
    N = z.shape[0]
    Np = ceil16(N)
    ab = torch.empty((2 * C, Np, Np), dtype=torch.bfloat16, device=z.device)
    load().k1_forward(z, mask, w["ln_in_w"], w["ln_in_b"], w["wgp"], ab, 1e-5, 0, 0, 1, 1)
    return ab


def bmm(ab, outgoing):
    a, b = ab[:C], ab[C:]
    return torch.bmm(a, b.transpose(1, 2)) if outgoing else torch.bmm(a.transpose(1, 2), b)


def k3(x, z, w, residual=True, out=None, lnmode=1):
    out = torch.empty_like(z) if out is None else out
    load().k3_forward(
        x, z, w["ln_out_w"], w["ln_out_b"], w["ln_in_w"], w["ln_in_b"], w["wgz"], out, 1e-5, int(residual), 0, 0, lnmode
    )
    return out


def trimul(z, outgoing, mask, w, residual=True):
    """Apply triangle multiplication to z, a contiguous [N, N, 256] bf16 tensor.

    `mask` must be None or a contiguous [N, N] float32 tensor.
    """
    ab = k1(z, mask, w)
    x = bmm(ab, outgoing)
    return k3(x, z, w, residual=residual)


# Exact-mode path, which matches the upstream cuEquivariance pipeline bit for bit.
#
# Both LayerNorms run INSIDE K1 / K3 in the summation order whose bf16 outputs equal the stock op's
# LayerNorm outputs bit for bit (csrc: ln_cueq);
# the planes are unpadded [512, N, N] so that the contraction is the stock cuBLAS problem;
# the contraction is the stock expression.
def k1_stock_order(z, mask, w):
    """K1 with LayerNorm in the stock order -> UNPADDED planes [512, N, N] bf16.  N % 8 == 0: written directly (16-byte plane rows); otherwise written
    into 16-token-padded planes and packed by one strided copy (bitwise-neutral; faster than 2-byte plane stores)."""
    N = z.shape[0]
    if N % 8 == 0:
        ab = torch.empty((2 * C, N, N), dtype=torch.bfloat16, device=z.device)
        load().k1_forward(z, mask, w["ln_in_w"], w["ln_in_b"], w["wgp"], ab, 1e-5, 0, 0, 1, 3)
        return ab
    Np = ceil16(N)
    ab = torch.empty((2 * C, Np, Np), dtype=torch.bfloat16, device=z.device)
    load().k1_forward(z, mask, w["ln_in_w"], w["ln_in_b"], w["wgp"], ab, 1e-5, 0, 0, 1, 3)
    return ab[:, :N, :N].contiguous()


def contract_stock(ab, outgoing):
    """The stock contraction expression on [256, 1, N, N] chunk views of the unpadded planes (hence the stock cuBLAS problem, kernel and bits);
    returns x [256, N, N] contiguous."""
    N = ab.shape[-1]
    a, b = torch.chunk(ab.reshape(2 * C, 1, N, N), 2, dim=0)
    x = torch.einsum("dbik,dbjk->dbij", a, b) if outgoing else torch.einsum("dbki,dbkj->dbij", a, b)
    return x.reshape(C, N, N)


def trimul_exact(z, outgoing, mask, w, residual=True):
    """z [N, N, 256] bf16 contiguous; mask None | [N, N] fp32 holding 0/1; returns [N, N, 256] bf16 == the stock module output bit for bit
    (z + update with the module's separate residual add when residual, else the update)."""
    N = z.shape[0]
    x = contract_stock(k1_stock_order(z, mask, w), outgoing)
    if N % 8:  # K3's TMA loads need 16-byte-aligned rows, so pad N to a multiple of 8.
        Np = (N + 7) // 8 * 8
        xp = torch.empty((C, Np, Np), dtype=torch.bfloat16, device=z.device)
        xp[:, :N, :N].copy_(x)
        x = xp
    # the stock transposing LayerNorm sums in another order when N % 4 != 0
    return k3(x, z, w, residual=residual, lnmode=2 if N % 4 == 0 else 3)
