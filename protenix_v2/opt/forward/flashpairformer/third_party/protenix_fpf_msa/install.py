"""Fused forward replacements for the MSA module's outer product mean and pair averaging.

The replacement for OuterProductMean.forward fuses LayerNorm with linear_1 and linear_2, reuses
upstream's own einsum call on the same transposed views, and applies linear_out with bias in the
epilogue. Its normalization is upstream's own einsum(mask, mask) + eps code. The replacement for
MSAPairWeightedAveraging.forward computes the weighted average as one bmm. Outputs differ slightly
from upstream's, and unsupported calls raise.
"""

from __future__ import annotations
import functools
import torch

CELLS = {
    "opm_fused": {"9.0": dict(ln_rows=64, td=64, cg=2, num_warps=4, num_stages=2)},
    "pwa_fused": {"9.0": dict(mb=8, nb=16, ln_warps=8, out_mb=8, out_nb=8)},
}
STATE = {
    "opm_fused": {
        "installed_on": 0,
        "calls": 0,
        "chunks": 0,
        "cell": None,
        "cell_key": None,
        "named": None,
        "left_alone": [],
        "error": None,
    },
    "pwa_fused": {
        "installed_on": 0,
        "calls": 0,
        "zcache_hits": 0,
        "cell": None,
        "cell_key": None,
        "named": None,
        "left_alone": [],
        "error": None,
    },
}


def _cell(lever: str) -> dict:
    """Return the kernel config for this GPU, defaulting to the sm_90 config."""
    cc = "%d.%d" % torch.cuda.get_device_capability() if torch.cuda.is_available() else "cpu"
    table = CELLS[lever]
    key = cc if cc in table else "9.0"
    STATE[lever]["cell_key"] = key
    if key != cc:
        STATE[lever]["named"] = (
            f"untested GPU architecture sm_{cc.replace('.', '')}: using the configuration tuned for sm_90"
        )
    STATE[lever]["cell"] = dict(table[key])
    return dict(table[key])


def _msa_module(model):
    import protenix.model.modules.pairformer as PF

    mm = [x for x in model.modules() if isinstance(x, PF.MSAModule)]
    if len(mm) != 1:
        raise RuntimeError(f"expected one MSAModule in the model, found {len(mm)}")
    return mm[0]


def _opm_forward(self, cell, m, mask=None, chunk_size=None, inplace_safe=False):
    from opt_core.ops.msa_fused.msa_triton import ln_linear, opm_out
    from protenix_ptx_ln_core import stock_values

    st = STATE["opm_fused"]
    if self.training or mask is not None or m.dim() != 3:
        raise RuntimeError(
            f"opm_fused: unsupported call (training={self.training}, mask given={mask is not None}, m.dim={m.dim()}). "
            "Only calls from MSABlock in eval mode are supported."
        )
    from protenix.model.utils import is_fp16_enabled

    if is_fp16_enabled():
        raise RuntimeError("opm_fused: fp16 autocast is not supported (the kit uses bf16 autocast)")
    st["calls"] += 1
    S, N, C = m.shape
    ln = self.layer_norm
    a, b = ln_linear(
        m if m.is_contiguous() else m.contiguous(),
        *stock_values(ln, m.dtype),
        (self.linear_1.weight, self.linear_2.weight),
        getattr(ln, "eps", 1e-5),
        R=cell["ln_rows"],
    )
    # Match upstream's unmasked path: mask = ones -> a, b unchanged; norm below is upstream's code, verbatim.
    mask1 = m.new_ones(m.shape[:-1]).unsqueeze(-1)
    norm = torch.einsum("...abc,...adc->...bdc", mask1, mask1) + self.eps  # [N, N, 1]
    at = a.transpose(-2, -3)
    bt = b.transpose(-2, -3)
    wt = getattr(self, "_fpf_msa_wout_t", None)
    if wt is None or wt.device != m.device:
        wt = self.linear_out.weight.detach().t().contiguous().to(torch.bfloat16)
        self._fpf_msa_wout_t = wt
    bias = self.linear_out.bias
    bias_b = None if bias is None else bias.detach().to(torch.bfloat16)
    cz = wt.shape[1]
    out = torch.empty((N, N, cz), device=m.device, dtype=torch.bfloat16)
    step = N if chunk_size is None else max(1, int(chunk_size))
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        # Outer product as in upstream's GEMM call (cuBLAS), with the result laid out in memory as [b, c, d, e].
        outer = torch.einsum("...bac,...dae->...bdce", at[r0:r1], bt)
        opm_out(
            outer,
            wt,
            bias_b,
            norm[r0:r1],
            out[r0:r1],
            TD=cell["td"],
            CG=cell["cg"],
            num_warps=cell["num_warps"],
            num_stages=cell["num_stages"],
        )
        st["chunks"] += 1
        del outer
    return out


def install_opm_fused(model) -> dict:
    st = STATE["opm_fused"]
    try:
        from opt_core.ops.msa_fused import msa_triton  # noqa: F401

        cell = _cell("opm_fused")
        mm = _msa_module(model)
        n = 0
        for i, blk in enumerate(mm.blocks):
            opm = blk.outer_product_mean_msa
            if "forward" in opm.__dict__:
                st["left_alone"].append(f"block{i}:{getattr(opm.forward, '__name__', type(opm.forward).__name__)}")
                continue
            if (
                opm.linear_out.weight.shape[1] != opm.c_hidden**2
                or opm.c_hidden & (opm.c_hidden - 1)
                or opm.layer_norm.weight.numel() & (opm.layer_norm.weight.numel() - 1)
            ):
                raise RuntimeError(
                    f"opm_fused: MSA block {i} has unsupported sizes c_hidden={opm.c_hidden} "
                    f"c_m={opm.layer_norm.weight.numel()} linear_out={tuple(opm.linear_out.weight.shape)} (c_m and "
                    "c_hidden must be powers of two)"
                )
            fwd = functools.partial(_opm_forward, opm, cell)
            fwd.__wrapped__ = type(opm).forward
            fwd._fpf_msa = "opm_fused"
            opm.forward = fwd
            n += 1
        st["installed_on"] = n
        if st["left_alone"]:
            st["named"] = (
                (st["named"] + "; ") if st["named"] else ""
            ) + f"{len(st['left_alone'])} module(s) left unchanged because another optimization already patched them"
        return dict(st)
    except Exception as e:
        st["error"] = repr(e)
        raise


def _pwa_forward(self, cell, m, z):
    from opt_core.ops.msa_fused.msa_triton import pwa_ln_vg, pwa_out2
    from protenix_ptx_ln_core import stock_values

    st = STATE["pwa_fused"]
    if self.training or m.dim() != 3 or z.dim() != 3:
        raise RuntimeError(
            f"pwa_fused: unsupported call (training={self.training}, m.dim={m.dim()}, z.dim={z.dim()}). Only calls "
            "from MSAStack in eval mode are supported."
        )
    st["calls"] += 1
    H, CC = self.n_heads, self.c
    ln = self.layernorm_m
    v_hm, g = pwa_ln_vg(
        m if m.is_contiguous() else m.contiguous(),
        *stock_values(ln, m.dtype),
        self.linear_no_bias_mv.weight,
        self.linear_no_bias_mg.weight,
        getattr(ln, "eps", 1e-5),
        H=H,
        CC=CC,
        MB=cell["mb"],
        NB=cell["nb"],
        num_warps=cell["ln_warps"],
    )
    M, N = m.shape[0], m.shape[1]
    w = getattr(self, "_fpf_zcache_w", None)  # Softmax weights cached by the pwa_zcache optimization, if set.
    if w is None:
        import opt_core.kernels.apb.fpf_apb.pf_triton as _pf

        lz = self.layernorm_z
        logits = _pf.pf_bias(
            z if z.is_contiguous() else z.contiguous(),
            *stock_values(lz, z.dtype),
            self.linear_no_bias_z.weight,
            getattr(lz, "eps", 1e-5),
            out_dtype=torch.float32,
        )
        # Cast to bf16, the dtype of upstream's autocast einsum.
        w8 = torch.softmax(logits, dim=-1).to(torch.bfloat16).contiguous()
    else:
        st["zcache_hits"] += 1
        w8 = w.permute(2, 0, 1).to(torch.bfloat16).contiguous()  # Permute [N, N, H] to [H, N, N] and cast to bf16.
    # Pair-weighted average as one bmm with fp32 accumulation.
    wv = torch.matmul(w8, v_hm.view(H, N, M * CC)).view(H, N, M, CC)
    wt = getattr(self, "_fpf_msa_wout_t", None)
    if wt is None or wt.device != m.device:
        wt = self.linear_no_bias_out.weight.detach().t().contiguous().to(torch.bfloat16)
        self._fpf_msa_wout_t = wt
    return pwa_out2(g, wv, wt, MB=cell["out_mb"], NB=cell["out_nb"])


def install_pwa_fused(model) -> dict:
    st = STATE["pwa_fused"]
    try:
        from opt_core.ops.msa_fused import msa_triton  # noqa: F401
        import opt_core.kernels.apb.fpf_apb.pf_triton  # noqa: F401

        cell = _cell("pwa_fused")
        mm = _msa_module(model)
        n = 0
        for i, blk in enumerate(mm.blocks):
            if not hasattr(blk, "msa_stack"):
                continue
            pwa = blk.msa_stack.msa_pair_weighted_averaging
            if "forward" in pwa.__dict__:
                st["left_alone"].append(f"block{i}:{getattr(pwa.forward, '__name__', type(pwa.forward).__name__)}")
                continue
            hc = pwa.n_heads * pwa.c
            c_m = pwa.layernorm_m.weight.numel()
            c_z = pwa.linear_no_bias_z.in_features
            if (
                pwa.linear_no_bias_mv.weight.shape != (hc, c_m)
                or hc & (hc - 1)
                or c_m & (c_m - 1)
                or c_z & (c_z - 1)
                or c_z < 16
            ):
                raise RuntimeError(
                    f"pwa_fused: MSA block {i} has unsupported sizes heads={pwa.n_heads} c={pwa.c} c_m={c_m} "
                    f"c_z={c_z} (expected powers of two)"
                )
            fwd = functools.partial(_pwa_forward, pwa, cell)
            fwd.__wrapped__ = type(pwa).forward
            fwd._fpf_msa = "pwa_fused"
            pwa.forward = fwd
            n += 1
        st["installed_on"] = n
        if st["left_alone"]:
            st["named"] = (
                (st["named"] + "; ") if st["named"] else ""
            ) + f"{len(st['left_alone'])} module(s) left unchanged because another optimization already patched them"
        return dict(st)
    except Exception as e:
        st["error"] = repr(e)
        raise


def report() -> dict:
    return {k: dict(v) for k, v in STATE.items()}
