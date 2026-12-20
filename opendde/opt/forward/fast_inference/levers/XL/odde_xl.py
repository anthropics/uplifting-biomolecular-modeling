# Memory optimization for OpenDDE that recomputes TriangleAttention's LayerNorm per chunk.
import os, sys, json
import torch

__version__ = "0.1.2"
_STATS = {"tri_ln_calls": 0, "tri_ln_chunked_calls": 0, "crosscheck_fail": 0, "crosscheck_ok": 0}
KNOWN = {"tri_ln"}


def requested():
    v = os.environ.get("ODDE_XL", "").strip()
    if not v or v in ("0", "off"):
        return set()
    if v in ("1", "all"):
        return {"tri_ln"}
    return {x.strip() for x in v.split(",") if x.strip()}


def log(msg):
    print(f"[odde_xl] {msg}", file=sys.stderr, flush=True)


def _install_tri_ln():
    from opendde.model.triangular import triangular as T
    from opendde.model.utils import chunk_layer, permute_final_dims
    from functools import partial

    crosscheck = os.environ.get("ODDE_XL_CROSSCHECK", "0") == "1"
    stock_forward = T.TriangleAttention.forward

    def forward_xl(self, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
        _STATS["tri_ln_calls"] += 1
        if chunk_size is None:
            # Unchunked calls save nothing without changing GEMM shapes, so use upstream's code verbatim.
            return stock_forward(
                self,
                x,
                mask=mask,
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
            )
        _STATS["tri_ln_chunked_calls"] += 1
        if mask is None:
            mask = x.new_ones(x.shape[:-1])
        if not self.starting:
            x = x.transpose(-2, -3)
            mask = mask.transpose(-1, -2)
        # Compute the bias from the full LayerNorm as upstream does, then free the LayerNorm output.
        x_ln = self.layer_norm(x)
        mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]
        triangle_bias = permute_final_dims(self.linear(x_ln), (2, 0, 1))
        triangle_bias = triangle_bias.unsqueeze(-4)  # [*, 1, H, I, J]
        keep = x_ln[..., :2, :, :].clone() if crosscheck else None
        del x_ln
        biases = [mask_bias, triangle_bias]
        ln = self.layer_norm
        mha = self.mha

        def mha_ln(q_x, kv_x, biases, triangle_attention="torch"):
            xc = ln(q_x)
            return mha(q_x=xc, kv_x=xc, biases=biases, triangle_attention=triangle_attention)

        if crosscheck:
            chk = ln(x[..., :2, :, :])
            ok = torch.equal(chk, keep)
            _STATS["crosscheck_ok" if ok else "crosscheck_fail"] += 1
            if not ok:
                log(
                    "CROSSCHECK FAIL tri_ln: per-chunk LN != full LN (max abs diff "
                    f"{(chk - keep).abs().max().item():.3e})"
                )
            del chk, keep
        # Chunk as in upstream's _chunk method, so GEMM shapes match.
        out = chunk_layer(
            partial(mha_ln, triangle_attention=triangle_attention),
            {"q_x": x, "kv_x": x, "biases": biases},
            chunk_size=chunk_size,
            no_batch_dims=len(x.shape[:-2]),
        )
        if not self.starting:
            out = out.transpose(-2, -3)
        return out

    T.TriangleAttention.forward = forward_xl
    log("tri_ln installed (reduces triangle attention memory use)")
    return True


_INSTALLED = set()


def install():
    req = requested()
    if not req:
        return
    unknown = req - KNOWN
    if unknown:
        log(f"Ignoring unknown optimizations in ODDE_XL: {sorted(unknown)}")
    if "tri_ln" in req and "tri_ln" not in _INSTALLED and _install_tri_ln():
        _INSTALLED.add("tri_ln")
    log(
        f"version {__version__}; installed={sorted(_INSTALLED)}; "
        f"alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')!r}"
    )
    import atexit

    atexit.register(lambda: print(f"[odde_xl] STATS@exit {json.dumps(_STATS)}", file=sys.stderr, flush=True))
