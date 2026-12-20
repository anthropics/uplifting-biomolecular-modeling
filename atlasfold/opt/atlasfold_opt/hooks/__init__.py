"""Runtime patches that rebind upstream AtlasFold attributes in this process only.

Wrappers store the callable they replace as `__wrapped_stock__`, which nested patches rely on.
"""

import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class LeverAborted(RuntimeError):
    """Raised when an optimization fails and cannot fall back."""

    def __init__(self, lever: str, reason: str, message: str, hint: str = ""):
        super().__init__(message)
        self.lever, self.reason, self.hint = lever, reason, hint


@dataclass
class Installed:
    lever: str
    applied: bool
    reason: Optional[str] = None
    lines: List[Callable[[], str]] = field(default_factory=list)
    gates: List[Callable[[], Any]] = field(default_factory=list)
    facts: Dict[str, Any] = field(default_factory=dict)


def rebind(owner, attr: str, wrapper, stock) -> None:
    try:
        wrapper.__wrapped_stock__ = stock
    except Exception:  # noqa: BLE001
        pass
    setattr(owner, attr, wrapper)


def unwrap(function):
    while hasattr(function, "__wrapped_stock__"):
        function = function.__wrapped_stock__
    return function


def step_aside(ledger, tag: str, reason: str, why: str) -> None:
    if reason not in ledger.fallbacks:
        print(
            f"[{tag}] WARNING: optimization {ledger.name.split('.')[-1]} skipped, falling back to "
            f"slower code: {why} ({reason})",
            file=sys.stderr,
            flush=True,
        )
    ledger.fallback(reason)


_TRYING, _FAILED = {}, set()


def trying(lever: str, shape) -> None:
    """Raise if `lever` already failed at this shape, since failing builds can be slow."""
    _TRYING[lever] = shape
    if _FAILED and (lever, shape) in _FAILED:
        raise RuntimeError(f"{lever} has already failed at this shape")


def kernel_error(lever: str, e: Exception) -> str:
    """Record a kernel error and return its type name."""
    import torch
    from opt_core.lost import raise_if_from_a_signal
    from opt_core.oom import is_oom
    from ..stack import lose, status

    try:
        raise_if_from_a_signal(e)
    except BaseException:
        e = None  # Break a cycle that would keep the interrupted fold's tensors alive.
        raise
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        torch.ones(1, device="cuda")  # Raises if the graph capture is spoiled, which is no fault of this kernel.
    lose({lever: e})
    if status().get("active") and not is_oom(e):
        _FAILED.add((lever, _TRYING.get(lever)))
    return type(e).__name__


def installers():
    """Map each optimization name to its install function."""
    from . import (
        trimul as H_trimul,
        triatt as H_triatt,
        triatt_block as H_tab,
        triattn_core as H_tcore,
        triattn_exact as H_tex,
        triatt_block_exact as H_tabx,
        pair_block_residual as H_pbr,
        lm as H_lm,
        diffusion as H_diff,
        atom_sdpa as H_asd,
        atom_tf32 as H_atf,
        denoiser_graph as H_dg,
        graph_reuse as H_gr,
        ln_bf16 as H_ln,
        pae as H_pae,
        distogram as H_dist,
        relpos as H_relpos,
        pae_multimer as H_paem,
        transition_chunk as H_trc,
        pair_transition_fused as H_ptf,
        alloc_expandable as H_alloc,
        transition_exact as H_trx,
    )
    from . import sampler_hoist as H_sh
    from . import sampler_hostsync as H_shs
    from . import output_overlap as H_oo
    from . import triatt_block_exact as H_tria
    from . import transition_exact as H_tran
    from . import dit_apb as H_dit_
    from . import exactln as H_xln
    from . import atom_kdedup as H_akd
    from . import atom_bf16 as H_abf
    from . import atom_rows as H_arw

    return {
        "alloc_expandable": H_alloc.install,
        "trimul_exact": H_trimul.install,
        "trimul_v4": H_trimul.install,
        "flash_triattn": H_triatt.install,
        "triatt_block": H_tab.install,
        "triattn_core": H_tcore.install,
        "triattn_exact": H_tex.install,
        "triatt_block_exact": H_tabx.install,
        "lm_sdpa": H_lm.install,
        "diffusion_fp16": H_diff.install_fp16,
        "atom_sdpa": H_asd.install,
        "atom_tf32": H_atf.install,
        "denoiser_graph": H_dg.install,
        "graph_reuse": H_gr.install,
        "ln_bf16": H_ln.install,
        "pae_stream": H_pae.install,
        "pae_stream_m": H_paem.install,
        "conf_transition_chunk": H_trc.install,
        "pair_transition_chunk": H_trc.install_pair,
        "transition_exact": H_trx.install,
        "pair_transition": H_ptf.install,
        "pair_block_residual": H_pbr.install,
        "distogram_offload": H_dist.install,
        "relpos_lazy": H_relpos.install,
        "sampler_hostsync": H_shs.install,
        "sampler_hoist": H_sh.install,
        "output_overlap": H_oo.install,
        "exactln": H_xln.install,
        "atom_kdedup": H_akd.install,
        "dit_apb": H_dit_.install,
        "atom_bf16": H_abf.install,
        "atom_rows": H_arw.install,
        "transition_exact": H_tran.install,
        "triatt_block_exact": H_tria.install,
    }


def graph_context(t) -> bool:
    """Return True during CUDA graph capture or on a non-default stream.

    This lets graph warm-up, which runs on a side stream, select the same kernels as capture.
    """
    import torch

    if not t.is_cuda:
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    dev = t.device
    return torch.cuda.current_stream(dev).cuda_stream != torch.cuda.default_stream(dev).cuda_stream


def lost_workspace(stream) -> bool:
    """Return whether cuBLAS allocates a new workspace for `stream`.

    CUDA graphs captured earlier would still use the old workspace.
    """
    import torch

    before = torch.cuda.memory_allocated(stream.device)
    with torch.cuda.stream(stream):
        torch.cuda.current_blas_handle()
    return torch.cuda.memory_allocated(stream.device) != before


def size_gated(ledger):
    """Return a check that passes even if every call took an expected fallback."""

    def gate():
        return ledger.gate(require_served=False)

    return gate
