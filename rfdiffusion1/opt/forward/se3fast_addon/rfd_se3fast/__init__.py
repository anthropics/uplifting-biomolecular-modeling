"""Replace the DGL SE(3)-Transformer in RFdiffusion's Str2Str with a dense version.

Set RFD_SE3FAST to `t2` (Triton) or `t2torch`, then call apply() before the model runs. Outputs
differ slightly from upstream's.
"""

import os, sys, types, functools
import torch

__version__ = "0.3.0"
STATS = dict(mode=None, scope=None, applied=False, triton=None, n_calls=0, n_full=0, n_topk=0, fallback_reason=None)
_ORIG = {}


def _mode():
    m = os.environ.get("RFD_SE3FAST", "0").strip().lower()
    return m if m in ("0", "exact", "t2", "t2torch") else "0"


def apply(mode=None, scope=None, verbose=True):
    """Patch Str2Str.forward to use the dense path."""
    mode = mode or _mode()
    scope = (scope or os.environ.get("RFD_SE3FAST_SCOPE", "all")).lower()
    STATS['mode'] = mode
    STATS['scope'] = scope
    if mode in ("0", "exact"):
        if mode == "exact" and verbose:
            print("[rfd_se3fast] RFD_SE3FAST=exact has no effect. Using the original SE(3) layer.", flush=True)
        return dict(STATS)
    import rfdiffusion.Track_module as TM
    from . import dense_torch as DT

    se3_fn = DT.se3_dense_forward
    if mode == "t2":
        try:
            import triton  # noqa
            from . import kernels  # noqa

            se3_fn = DT.se3_dense_forward_triton
            STATS['triton'] = triton.__version__
        except Exception as e:  # pragma: no cover
            STATS['fallback_reason'] = f"triton unavailable: {e!r}"
            se3_fn = DT.se3_dense_forward
            print("[rfd_se3fast] WARNING:", STATS['fallback_reason'], "(using the PyTorch version instead)", flush=True)
    if 'Str2Str.forward' not in _ORIG:
        _ORIG['Str2Str.forward'] = TM.Str2Str.forward
    stock_forward = _ORIG['Str2Str.forward']

    @functools.wraps(stock_forward)
    def forward(self, msa, pair, R_in, T_in, xyz, state, idx, motif_mask, top_k=64, eps=1e-5, cyclic_reses=None):
        use = (msa.shape[0] == 1) and (scope == "all" or top_k == 0)
        if not use:
            return stock_forward(
                self, msa, pair, R_in, T_in, xyz, state, idx, motif_mask,
                top_k=top_k,
                eps=eps,
                cyclic_reses=cyclic_reses,
            )
        STATS['n_calls'] += 1
        if top_k == 0:
            STATS['n_full'] += 1
        else:
            STATS['n_topk'] += 1
        out = DT.str2str_forward_dense(
            self, msa, pair, R_in, T_in, xyz, state, idx, motif_mask,
            top_k=top_k,
            eps=eps,
            cyclic_reses=cyclic_reses,
            se3_fn=se3_fn,
        )
        return out

    TM.Str2Str.forward = forward
    STATS['applied'] = True
    if verbose:
        print(
            f"Optimization T2 (Triton SE3 layer) enabled: mode={mode} scope={scope} se3_fn={se3_fn.__name__} "
            f"triton={STATS['triton']}",
            flush=True,
        )
    return dict(STATS)


def unapply():
    import rfdiffusion.Track_module as TM

    if 'Str2Str.forward' in _ORIG:
        TM.Str2Str.forward = _ORIG['Str2Str.forward']
    STATS['applied'] = False


def stats():
    from .dense_torch import STATS as DS

    return dict(STATS, **{f"dense_{k}": v for k, v in DS.items()})
