# Memory-saving patches for BoltzGen, configured by environment variables.
#
# Setting `SZ_TD_CHUNK` computes TokenDistanceModule pair features in chunks of that many rows. CUDA
# OOMs in `Boltz.forward` are logged and re-raised.
STATS = {
    "td_enabled": False,
    "td_calls": 0,
    "td_rows": None,
    "td_site": None,
    "oom_trace_enabled": False,
    "oom_trace_site": None,
    "oom_hit": False,
}
_INSTALLED = False  # Prevents double-wrapping if `install()` is called again.

import functools, json, os, traceback
import torch
from boltzgen_opt import print_if_shown as print


def _require(cls, attr, where):
    """Raise if `cls` lacks `attr`, so a patch cannot silently add it."""
    if not hasattr(cls, attr):
        raise AttributeError(
            f"sz_levers: cannot patch {where}: attribute {attr!r} not found. The installed BoltzGen "
            "version may not be supported"
        )


def _td_forward_chunked(CH, row_getter=None):
    from torch.nn.functional import one_hot

    def forward(self, z, feats, pair_mask, relative_position_encoding, use_kernels=False):
        STATS["td_calls"] += 1
        STATS["td_rows"] = CH
        token_distance_mask = feats["token_distance_mask"]
        token_coords = feats["center_coords"]
        rows = row_getter(z) if row_getter is not None else None
        with torch.autocast(device_type="cuda", enabled=False):
            dists = torch.cdist(token_coords, token_coords)
            boundaries = torch.linspace(self.min_dist, self.max_dist, self.num_bins - 1).to(dists.device)
            B, N = dists.shape[0], dists.shape[1]
            R0, R1 = rows if rows is not None else (0, N)
            enc = self.token_distance_encoder if self.use_token_distance_feats else None
            if enc is not None:
                r = feats["coords"]
                t2b = feats["token_to_bb4_atoms"]
                # [B, 4, N, 3]
                r_repr = (
                    torch.bmm(t2b.float().view(B, N * 4, -1), r.view(B, -1, 3)).reshape(B, N, 4, 3).permute(0, 2, 1, 3)
                )
            a_ij = None
            for i0 in range(R0, R1, CH):
                i1 = min(R1, i0 + CH)
                dg = (dists[:, i0:i1, :, None] > boundaries).sum(dim=-1).long()
                dg = one_hot(dg, num_classes=self.num_bins)
                if enc is not None:
                    # [B, 4, i1 - i0, N, 1]
                    d = (r_repr[:, :, i0:i1, None, :] - r_repr[:, :, None, :, :]).norm(dim=-1).unsqueeze(-1)
                    dgau = enc.distance_gaussian_smearing(d)
                    ro = i0 - R0 if relative_position_encoding.shape[1] != N else i0
                    rel = (
                        relative_position_encoding[:, ro : ro + (i1 - i0)]
                        .reshape(B, 1, i1 - i0, N, -1)
                        .expand(-1, 4, -1, -1, -1)
                    )
                    inp = torch.cat((dgau, d, rel), dim=-1)
                    feat = enc.distance_token_bias_trans(inp).permute(0, 2, 3, 4, 1).reshape(B, i1 - i0, N, -1)
                    a = torch.cat([dg, feat], dim=-1)
                    del inp, feat, dgau, d
                else:
                    a = dg
                a = a * token_distance_mask[:, i0:i1].unsqueeze(-1)
                a = self.a_proj(a)
                if a_ij is None:
                    a_ij = torch.empty(B, R1 - R0, N, a.shape[-1], dtype=a.dtype, device=a.device)
                a_ij[:, i0 - R0 : i1 - R0] = a
                del a, dg
        (B,) = a_ij.shape[:1]
        v = self.z_proj(self.z_norm(z)) + a_ij
        del a_ij
        v = v.view(B, *v.shape[1:])
        v = v + self.pairformer(v, pair_mask, use_kernels=use_kernels)
        v = self.v_norm(v)
        v = v.view(B, *v.shape[1:])
        u = self.u_proj(self.relu(v))
        return u

    return forward


def install():
    """Patch Boltz.forward, and TokenDistanceModule if `SZ_TD_CHUNK` > 0."""
    global _INSTALLED
    if _INSTALLED:
        return
    td = int(os.environ.get("SZ_TD_CHUNK", "0") or 0)
    if td > 0:
        from boltzgen.model.modules.trunk import TokenDistanceModule

        _require(TokenDistanceModule, "forward", "boltzgen.model.modules.trunk.TokenDistanceModule")
        TokenDistanceModule.forward = _td_forward_chunked(td)
        STATS["td_enabled"] = True
        STATS["td_site"] = "boltzgen.model.modules.trunk.TokenDistanceModule.forward"
        print(f"[levers] TokenDistanceModule row-chunked, rows/block={td}", flush=True)
    import boltzgen.model.models.boltz as _bz

    _require(_bz.Boltz, "forward", "boltzgen.model.models.boltz.Boltz")
    _of = _bz.Boltz.forward

    @functools.wraps(_of)
    def _fwd(self, *a, **k):
        try:
            return _of(self, *a, **k)
        except torch.cuda.OutOfMemoryError as e:
            tb = traceback.extract_tb(e.__traceback__)
            fr = [
                f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
                for f in tb
                if any(s in f.filename for s in ("boltzgen", "bg_", "xa_", "sz_", "cuequivariance"))
            ]
            STATS["oom_hit"] = True
            STATS["oom_events"] = STATS.get("oom_events", 0) + 1
            print(
                "[sz] "
                + json.dumps(
                    {
                        "event": "oom",
                        "where": " <- ".join(fr[-6:][::-1]),
                        "msg": str(e).split("\n")[0][:300],
                        "max_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    }
                ),
                flush=True,
            )
            raise  # Re-raise so upstream's predict_step can skip the batch.

    _bz.Boltz.forward = _fwd
    STATS["oom_trace_enabled"] = True
    STATS["oom_trace_site"] = "boltzgen.model.models.boltz.Boltz.forward"
    _INSTALLED = True


def report() -> dict:
    return dict(STATS)


# Importing this module applies the patches.
install()
