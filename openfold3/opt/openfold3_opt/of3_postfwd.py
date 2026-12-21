# Parts are from OpenFold3's aggregate_confidence_ranking.py, metrics/confidence.py and atomize_utils.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): computes the confidence scores in
# blocks of rows, to save memory.
"""Memory-saving confidence scoring for OpenFold3, with outputs identical to upstream's.

It covers the scoring done by `aggregate_confidence_ranking.get_confidence_scores` after the model
forward. Softmaxes over bins and pairwise atom distances are computed per (sample, row block), so no
[S, N, N, bins] or [S, N_atom, N_atom, 3] temporary is materialized.

Three upstream functions are re-stated:
  * `_get_confidence_scores`: pde, pae and contact probabilities are built blockwise (the last with
    upstream's own masked bin sum), and gpde's two `sum(dim=[-2, -1])` statements then run verbatim.
  * `compute_ptm`: upstream's preamble, verbatim, comes first. The function then builds `ptm_ij`
    blockwise and runs upstream's tail (`(ptm_ij * pair_mask).sum(-1) / …`, `masked_fill`, `max`)
    verbatim on the assembled tensor.
  * `get_token_frame_atoms`: the top-3 nearest atoms are found blockwise and copied into an
    [S, N_atom, 3] index tensor, with everything after it verbatim.

`topk` may break exact ties differently, but only among masked atom pairs, whose frames are rejected
anyway. `ENV_MIB` sets the per-block budget in MiB, and 0 runs upstream's code.
"""

from __future__ import annotations

import atexit
import hashlib
import inspect
import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

from opt_core.of3_users_code import in_scores, own

PREFIX = "[openfold3-opt/postfwd_mem]"
ENV: Optional[str] = None  # Name of the environment variable that enables this module.
ENV_MIB: Optional[str] = None
VALUES = ("1",)
BLOCK_MIB = 256
MIN_ROWS = 16  # Minimum rows per block, so reductions use the same thread-block shape as upstream.
MIN_TOKENS = 64
MIN_ATOMS = 64
M_ACR: Optional[str] = None
M_SR: Optional[str] = None
M_CONF: Optional[str] = None
M_ATOMIZE: Optional[str] = None
# Accepted source hashes by function name. A missing or empty entry skips the check.
DIGESTS: Dict[str, Tuple[str, ...]] = {}
CONFIGURABLE = ("PREFIX", "ENV", "ENV_MIB", "BLOCK_MIB", "M_ACR", "M_SR", "M_CONF", "M_ATOMIZE", "DIGESTS")

STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "block_mib": None,
    "items": 0,
    "lean": {},
    "fallback": {},
    "fwd_peak_mib": [],
    "post_growth_mib": [],
    "post_alloc_mib": [],
    "digest": {},
}
ORIG: Dict[str, Any] = {}  # Saved upstream functions, used by uninstall().
_CUR: Dict[str, int] = {"alloc": 0}


def configure(**kw) -> None:
    """Override module settings before install. Unknown names raise KeyError."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def block_mib(environ=None) -> int:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_MIB) or "").strip() if ENV_MIB else ""
    if not v:
        return int(BLOCK_MIB)
    try:
        n = int(v)
    except ValueError:
        raise ValueError(f"{ENV_MIB}={v!r} must be a non-negative integer in MiB (0 uses the original code)") from None
    if n < 0:
        raise ValueError(f"{ENV_MIB}={v!r} must not be negative (MiB, 0 uses the original code)")
    return n


def serving() -> bool:
    return STATE["state"] == "on"


def census_line() -> str:
    j = lambda xs: ",".join(str(int(x)) for x in xs) or "-"  # noqa: E731
    kv = lambda d: ",".join("%s:%d" % kv for kv in sorted(d.items())) or "none"  # noqa: E731
    return (
        f"{PREFIX} LEVER name=postfwd_mem state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" block_mib={STATE['block_mib']} items={STATE['items']} fwd_peak_mib={j(STATE['fwd_peak_mib'])} "
        f"post_growth_mib={j(STATE['post_growth_mib'])} post_alloc_mib={j(STATE['post_alloc_mib'])} "
        f"lean={kv(STATE['lean'])} fallback={kv(STATE['fallback'])}"
    )


def digest(fn) -> str:
    """Return a short SHA-256 of a function's source.

    Used to detect changes in the upstream code this optimization re-states.
    """
    if hasattr(fn, "__wrapped__") and not own(fn, set()):
        return "wrapped"
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return "unreadable"
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


def _rows(n_rows: int, row_bytes: int) -> int:
    budget = int(STATE["block_mib"] or BLOCK_MIB) << 20
    return max(MIN_ROWS, min(n_rows, budget // max(1, row_bytes)))


def _blocks(n: int, r: int):
    """Split range(n) into row blocks, merging a short tail into the previous block."""
    out = []
    r0 = 0
    while r0 < n:
        r1 = min(n, r0 + r)
        if n - r1 < MIN_ROWS and r1 < n:
            r1 = n
        out.append((r0, r1))
        r0 = r1
    return out


def _sample(t=None) -> None:
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            _CUR["alloc"] = max(_CUR["alloc"], int(torch.cuda.memory_allocated() >> 20))
    except Exception:  # noqa: BLE001
        pass


def expected_error_lean(logits, probs_to_expected_error, cfg: dict):
    """Compute `probs_to_expected_error(torch.softmax(logits, -1), **cfg)` per row block.

    logits: [*, N1, N2, B]. Returns [*, N1, N2] without materializing the probabilities.
    """
    import torch

    *lead, n1, n2, nb = logits.shape
    x = logits.reshape(-1, n1, n2, nb)
    r = _rows(n1, n2 * nb * 4 * 3)  # Bytes per row: fp32 upcast, probs and product.
    out = None
    for s in range(x.shape[0]):
        for r0, r1 in _blocks(n1, r):
            # e is [rows, N2], computed by upstream's code on the block.
            e = probs_to_expected_error(torch.softmax(x[s, r0:r1], dim=-1), **cfg)
            if out is None:
                out = torch.empty((x.shape[0], n1, n2), dtype=e.dtype, device=e.device)
            out[s, r0:r1].copy_(e)
            del e
        _sample()
    return out.reshape(*lead, n1, n2)


def gpde_lean(pde, logits, bin_min, bin_max, no_bins, eps=1e-8, orig=None, **kwargs):
    """Blockwise `compute_global_predicted_distance_error`, returning (gpde, contact_probs).

    Builds contact probabilities per row block, then repeats OpenFold3's two gpde sums verbatim on
    the full tensors.
    """
    import torch

    device = logits.device
    *lead, n1, n2, nb = logits.shape
    x = logits.reshape(-1, n1, n2, nb)
    distogram_bin_ends = torch.linspace(bin_min, bin_max, no_bins + 1, device=device)[1:]  # Verbatim from upstream.
    distogram_bins_8A = distogram_bin_ends <= 8.0  # Verbatim from upstream.
    r = _rows(n1, n2 * nb * 4 * 3)
    contact_probs = None
    for s in range(x.shape[0]):
        for r0, r1 in _blocks(n1, r):
            probs = torch.softmax(x[s, r0:r1], dim=-1)
            c = torch.sum(probs[..., distogram_bins_8A], dim=-1)  # Verbatim from upstream, on the block.
            if contact_probs is None:
                contact_probs = torch.empty((x.shape[0], n1, n2), dtype=c.dtype, device=c.device)
            contact_probs[s, r0:r1].copy_(c)
            del probs, c
        _sample()
    contact_probs = contact_probs.reshape(*lead, n1, n2)
    gpde = torch.sum(contact_probs * pde, dim=[-2, -1]) / (  # Verbatim from upstream, on full tensors.
        torch.sum(contact_probs, dim=[-2, -1]) + eps
    )
    _sample()
    return gpde, contact_probs


def make_compute_ptm(get_bin_centers, orig):
    """Upstream's `compute_ptm` with `ptm_ij` built per row block, preamble and tail verbatim."""
    import torch

    def compute_ptm(logits, has_frame, bin_min, bin_max, no_bins, mask_i, asym_id=None, interface=False, eps=1e-8):
        if logits.dim() != 4 or not STATE["block_mib"]:
            if STATE["block_mib"]:
                _count(STATE["fallback"], "ptm_rank")
            return orig(
                logits, has_frame, bin_min, bin_max, no_bins, mask_i, asym_id=asym_id, interface=interface, eps=eps
            )
        device, dtype = logits.device, logits.dtype
        mask_i = mask_i.to(device=device, dtype=torch.bool)

        if interface and asym_id is None:
            raise ValueError("asym_id is required when interface=True")

        n_all = int(mask_i.shape[0])
        n = int(mask_i.sum())
        if n < MIN_TOKENS:
            _count(STATE["fallback"], "ptm_lt_min_tokens")
            return orig(
                logits, has_frame, bin_min, bin_max, no_bins, mask_i, asym_id=asym_id, interface=interface, eps=eps
            )

        if asym_id is not None:
            asym_id = asym_id[mask_i].to(device=device)

        # Compute bin weights, verbatim from upstream.
        num_tokens_considered = mask_i.sum().clamp_min(1).to(dtype)
        clipped = torch.maximum(
            num_tokens_considered, torch.tensor(19.0, device=device, dtype=dtype)
        )
        d0 = 1.24 * (clipped - 15.0).clamp_min(0).pow(1.0 / 3.0) - 1.8

        bin_centers = get_bin_centers(bin_min, bin_max, no_bins, device, dtype)
        bin_weight = 1.0 / (1.0 + (bin_centers / d0) ** 2)

        # Subset to token mask. ptm_ij [S, n, n] is built per (sample, row block).
        has_frame = has_frame[:, mask_i].bool()
        full = n == n_all
        idx = None if full else torch.nonzero(mask_i, as_tuple=False).squeeze(1)
        S, nb = int(logits.shape[0]), int(logits.shape[-1])
        r = _rows(n, n * nb * 4 * 3 + (0 if full else n * nb * logits.element_size()))
        ptm_ij = None
        for s in range(S):
            ls = logits[s]
            for r0, r1 in _blocks(n, r):
                # Logits for this block, [rows, n, bins].
                blk = ls[r0:r1] if full else ls[idx[r0:r1].unsqueeze(1), idx.unsqueeze(0)]
                probs = torch.softmax(blk, dim=-1)
                pij = torch.sum(probs * bin_weight, dim=-1)  # Verbatim from upstream, on the block.
                if ptm_ij is None:
                    ptm_ij = torch.empty((S, n, n), dtype=pij.dtype, device=pij.device)
                ptm_ij[s, r0:r1].copy_(pij)
                del blk, probs, pij
            _sample()
        _count(STATE["lean"], "ptm")

        # Subset tokens j to different chain from i if interface=True (verbatim tail).
        if interface:
            pair_mask = asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2)
            tm_i = (ptm_ij * pair_mask).sum(dim=-1) / pair_mask.sum(dim=-1).clamp_min(eps)
        else:
            tm_i = ptm_ij.sum(dim=-1) / num_tokens_considered

        tm_i = tm_i.masked_fill(~has_frame, 0.0)
        return tm_i.max(dim=-1).values

    compute_ptm.__wrapped__ = orig
    compute_ptm._of3opt_postfwd_mem = True
    return compute_ptm


def make_token_frame_atoms(A, orig):
    """Repeat OpenFold3's `get_token_frame_atoms` verbatim, but find top-3 atoms per row block.

    `A` is OpenFold3's atomize_utils module.
    """
    import torch

    def get_token_frame_atoms(batch, x, atom_mask, angle_threshold=25.0, eps=1e-8, inf=1e9):
        if not STATE["block_mib"]:
            return orig(batch, x, atom_mask, angle_threshold=angle_threshold, eps=eps, inf=inf)
        n_atom = int(x.shape[-2])
        # Upstream's code, verbatim, hoisted because the blockwise loop needs its result.
        atom_asym_id = A.broadcast_token_feat_to_atoms(
            token_mask=batch["token_mask"],
            num_atoms_per_token=batch["num_atoms_per_token"],
            token_feat=batch["asym_id"],
        )
        lead = tuple(x.shape[:-2])
        # The blockwise path requires one atom mask and one chain ID vector for all samples.
        ok = (
            x.dim() >= 2
            and x.shape[-1] == 3
            and n_atom >= MIN_ATOMS
            and atom_mask.shape[-1] == n_atom
            and atom_asym_id.shape[-1] == n_atom
            and atom_mask.numel() == n_atom
            and atom_asym_id.numel() == n_atom
        )
        if not ok:
            _count(STATE["fallback"], "frames_shape" if n_atom >= MIN_ATOMS else "frames_lt_min_atoms")
            return orig(batch, x, atom_mask, angle_threshold=angle_threshold, eps=eps, inf=inf)
        am = atom_mask.reshape(n_atom)
        aid = atom_asym_id.reshape(n_atom)
        xs = x.reshape(-1, n_atom, 3)
        r = _rows(n_atom, n_atom * (3 * 4 * 3 + 4 * 4))  # Bytes per row for diff, square, sum, distances and masks.
        closest = torch.empty((xs.shape[0], n_atom, 3), dtype=torch.long, device=x.device)
        for s in range(xs.shape[0]):
            for r0, r1 in _blocks(n_atom, r):
                # Create pairwise atom mask, restricted to atoms within the same chain (upstream's code, on rows r0:r1).
                pair_mask = am[r0:r1][..., None] * am[..., None, :]
                atom_asym_id_mask = aid[r0:r1][..., None] == aid[..., None, :]
                pair_mask = pair_mask * atom_asym_id_mask
                # Compute distance matrix rows [rows, N_atom]
                d = torch.sum(eps + (xs[s, r0:r1][..., None, :] - xs[s][..., None, :, :]) ** 2, dim=-1) ** 0.5
                d = d * pair_mask + inf * (1 - pair_mask)
                _, ci = torch.topk(d, k=3, dim=-1, largest=False)
                closest[s, r0:r1].copy_(ci)
                del pair_mask, atom_asym_id_mask, d, ci
            _sample()
        closest_atom_index = closest.reshape(*lead, n_atom, 3)
        _count(STATE["lean"], "frames")

        # OpenFold3's code from here on, verbatim.
        # Find indices of two closest atoms for start atoms
        # [*, N_token]
        start_atom_index = batch["start_atom_index"].long()
        start_atom_index = start_atom_index.expand(
            *x.shape[:-2], start_atom_index.shape[-1]
        )
        # In this version, OpenFold3's `_, closest_atom_index = torch.topk(d, k=3, dim=-1,
        # largest=False)` is the blockwise loop above.
        a_index = torch.gather(closest_atom_index[..., 1], dim=-1, index=start_atom_index)
        c_index = torch.gather(closest_atom_index[..., 2], dim=-1, index=start_atom_index)

        # Construct indices of atoms used for frame construction
        # [*, N_token]
        is_standard_protein = batch["is_protein"] * (1 - batch["is_atomized"])
        is_standard_nucleotide = (batch["is_dna"] + batch["is_rna"]) * (
            1 - batch["is_atomized"]
        )

        restype = batch["restype"]
        n_atom_index_offset, n_atom_mask = A.get_token_atom_index_offset(
            atom_name="N", restype=restype
        )
        ca_atom_index_offset, ca_atom_mask = A.get_token_atom_index_offset(
            atom_name="CA", restype=restype
        )
        c_atom_index_offset, c_atom_mask = A.get_token_atom_index_offset(
            atom_name="C", restype=restype
        )
        c3p_atom_index_offset, c3p_atom_mask = A.get_token_atom_index_offset(
            atom_name="C3'", restype=restype
        )
        c1p_atom_index_offset, c1p_atom_mask = A.get_token_atom_index_offset(
            atom_name="C1'", restype=restype
        )
        c4p_atom_index_offset, c4p_atom_mask = A.get_token_atom_index_offset(
            atom_name="C4'", restype=restype
        )
        frame_atoms = {
            "a": {
                "index": (
                    a_index * batch["is_atomized"]
                    + (start_atom_index + n_atom_index_offset) * is_standard_protein
                    + (start_atom_index + c3p_atom_index_offset) * is_standard_nucleotide
                ),
                "token_atom_mask": (
                    batch["is_atomized"]
                    + n_atom_mask * is_standard_protein
                    + c3p_atom_mask * is_standard_nucleotide
                ),
            },
            "b": {
                "index": (
                    start_atom_index * batch["is_atomized"]
                    + (start_atom_index + ca_atom_index_offset) * is_standard_protein
                    + (start_atom_index + c1p_atom_index_offset) * is_standard_nucleotide
                ),
                "token_atom_mask": (
                    batch["is_atomized"]
                    + ca_atom_mask * is_standard_protein
                    + c1p_atom_mask * is_standard_nucleotide
                ),
            },
            "c": {
                "index": (
                    c_index * batch["is_atomized"]
                    + (start_atom_index + c_atom_index_offset) * is_standard_protein
                    + (start_atom_index + c4p_atom_index_offset) * is_standard_nucleotide
                ),
                "token_atom_mask": (
                    batch["is_atomized"]
                    + c_atom_mask * is_standard_protein
                    + c4p_atom_mask * is_standard_nucleotide
                ),
            },
        }

        # Extract coordinates
        for key in frame_atoms:
            frame_atoms[key].update(
                {
                    "atom_positions": torch.gather(
                        x,
                        dim=-2,
                        index=frame_atoms[key]["index"]
                        .unsqueeze(-1)
                        .expand(*(x.shape[:-2] + (frame_atoms[key]["index"].shape[-1], 3)))
                        .long(),
                    ),
                    "asym_id": torch.gather(
                        atom_asym_id.expand(*x.shape[:-2], atom_asym_id.shape[-1]),
                        dim=-1,
                        index=frame_atoms[key]["index"].long(),
                    ),
                    "atom_mask": torch.gather(
                        atom_mask.expand(*x.shape[:-2], atom_mask.shape[-1]),
                        dim=-1,
                        index=frame_atoms[key]["index"].long(),
                    )
                    * batch["token_mask"]
                    * frame_atoms[key]["token_atom_mask"],
                }
            )

        # Compute cosine of angles
        u = frame_atoms["a"]["atom_positions"] - frame_atoms["b"]["atom_positions"]
        v = frame_atoms["c"]["atom_positions"] - frame_atoms["b"]["atom_positions"]
        uv = torch.einsum("...i,...i->...", u, v)
        u_norm = (eps + torch.sum(u**2, dim=-1)) ** 0.5
        v_norm = (eps + torch.sum(v**2, dim=-1)) ** 0.5
        cos_angle = uv / (u_norm * v_norm)

        # Compute valid frame mask from angle constraints
        # (for ligand and non-standard residues)
        cos_angle_min_bound = math.cos((180 - angle_threshold) * math.pi / 180)
        cos_angle_max_bound = math.cos(angle_threshold * math.pi / 180)
        valid_frame_mask_angle = (cos_angle < cos_angle_max_bound) * (
            cos_angle > cos_angle_min_bound
        )
        valid_frame_mask_angle = (
            valid_frame_mask_angle * batch["is_atomized"]
            + torch.ones_like(valid_frame_mask_angle) * (1 - batch["is_atomized"])
        ) * batch["token_mask"]

        # Compute valid frame mask from atom mask constraints
        valid_frame_mask_atom = (
            frame_atoms["a"]["atom_mask"]
            * frame_atoms["b"]["atom_mask"]
            * frame_atoms["c"]["atom_mask"]
        )

        # Compute valid frame mask from chain constraints
        valid_frame_mask_asym_id = (
            frame_atoms["a"]["asym_id"] == frame_atoms["b"]["asym_id"]
        ) * (frame_atoms["b"]["asym_id"] == frame_atoms["c"]["asym_id"])

        # Compute final valid frame mask
        valid_frame_mask = (
            valid_frame_mask_angle * valid_frame_mask_atom * valid_frame_mask_asym_id
        )
        phi = (
            frame_atoms["a"]["atom_positions"],
            frame_atoms["b"]["atom_positions"],
            frame_atoms["c"]["atom_positions"],
        )

        return phi, valid_frame_mask

    get_token_frame_atoms.__wrapped__ = orig
    get_token_frame_atoms._of3opt_postfwd_mem = True
    return get_token_frame_atoms


def make_get_confidence_scores(acr, orig):
    """Upstream's `_get_confidence_scores` with pde, pae and contact probabilities computed
    blockwise, the rest verbatim.

    `acr` is the upstream module that defines it.
    """
    import torch

    def _get_confidence_scores(batch: dict, outputs: dict, config) -> dict:
        if not STATE["block_mib"]:
            _count(STATE["fallback"], "mib_0")
            return orig(batch=batch, outputs=outputs, config=config)
        if in_scores():  # Run upstream's own scoring, which calls the user's code.
            mib, STATE["block_mib"] = STATE["block_mib"], 0
            try:
                return orig(batch=batch, outputs=outputs, config=config)
            finally:
                STATE["block_mib"] = mib
        pae = outputs.get("pae_logits")
        ref = pae if pae is not None else outputs["pde_logits"]
        n_tok = int(ref.shape[-2])
        if ref.dim() < 3 or n_tok < MIN_TOKENS:
            _count(STATE["fallback"], "scores_lt_min_tokens" if ref.dim() >= 3 else "scores_rank")
            return orig(batch=batch, outputs=outputs, config=config)
        cuda = ref.is_cuda
        if cuda:
            entry_peak = int(torch.cuda.max_memory_allocated(ref.device) >> 20)
            _CUR["alloc"] = int(torch.cuda.memory_allocated(ref.device) >> 20)
        confidence_scores = {}
        confidence_scores["plddt"] = (
            acr.probs_to_expected_error(
                torch.softmax(outputs["plddt_logits"], dim=-1), **config.confidence.plddt
            )
            * 100.0
        )

        if config.confidence.pde.return_probs:
            pde_probs = torch.softmax(outputs["pde_logits"], dim=-1)
            confidence_scores["pde"] = acr.probs_to_expected_error(
                pde_probs, **config.confidence.pde
            )
            confidence_scores["pde_probs"] = pde_probs
            _count(STATE["fallback"], "pde_return_probs")
        else:
            confidence_scores["pde"] = expected_error_lean(
                outputs["pde_logits"], acr.probs_to_expected_error, dict(**config.confidence.pde)
            )
            _count(STATE["lean"], "pde")

        if config.confidence.distogram.return_contact_probs:
            confidence_scores["gpde"], contact_probs = acr.compute_global_predicted_distance_error(
                pde=confidence_scores["pde"],
                logits=outputs["distogram_logits"],
                **config.confidence.distogram,
            )
            confidence_scores["contact_probs"] = contact_probs
            _count(STATE["fallback"], "contact_return_probs")
        else:
            confidence_scores["gpde"], contact_probs = gpde_lean(
                pde=confidence_scores["pde"],
                logits=outputs["distogram_logits"],
                **config.confidence.distogram,
            )
            del contact_probs
            _count(STATE["lean"], "contact")

        if config.architecture.heads.pae.enabled:
            if config.confidence.pae.return_probs:
                pae_probs = torch.softmax(outputs["pae_logits"], dim=-1)
                confidence_scores["pae"] = acr.probs_to_expected_error(
                    pae_probs, **config.confidence.pae
                )
                confidence_scores["pae_probs"] = pae_probs
                _count(STATE["fallback"], "pae_return_probs")
            else:
                confidence_scores["pae"] = expected_error_lean(
                    outputs["pae_logits"], acr.probs_to_expected_error, dict(**config.confidence.pae)
                )
                _count(STATE["lean"], "pae")

            # Look up through the module so the patched version is used.
            _, valid_frame_mask = acr.get_token_frame_atoms(
                batch=batch,
                x=outputs["atom_positions_predicted"],
                atom_mask=batch["atom_mask"],
            )

            valid_frame_mask = valid_frame_mask.bool()

            confidence_scores.update(
                acr.full_complex_sample_ranking_metric(
                    batch=batch,
                    output=outputs,
                    has_frame=valid_frame_mask,
                    **config.confidence.sample_ranking.full_complex,
                    **config.confidence.ptm,
                )
            )
            _sample()

            if config.confidence.sample_ranking.chain_pair_iptm.enabled:
                confidence_scores.update(
                    acr.compute_chain_pair_iptm(
                        batch=batch,
                        logits=outputs["pae_logits"],
                        has_frame=valid_frame_mask,
                        **config.confidence.ptm,
                    )
                )
                _sample()

            if config.confidence.sample_ranking.chain_ptm.enabled:
                confidence_scores.update(
                    acr.compute_chain_ptm(
                        batch=batch,
                        outputs=outputs,
                        has_frame=valid_frame_mask,
                        **config.confidence.ptm,
                    )
                )
                _sample()

        STATE["items"] += 1
        if cuda:
            _sample()
            exit_peak = int(torch.cuda.max_memory_allocated(ref.device) >> 20)
            STATE["fwd_peak_mib"].append(entry_peak)
            STATE["post_growth_mib"].append(max(0, exit_peak - entry_peak))
            STATE["post_alloc_mib"].append(_CUR["alloc"])
        return confidence_scores

    _get_confidence_scores.__wrapped__ = orig
    _get_confidence_scores._of3opt_postfwd_mem = True
    return _get_confidence_scores


def install(environ=None) -> dict:
    """Patch upstream's confidence scoring functions if requested, idempotently.

    Leave them unpatched if any are missing or their source hashes don't match the accepted ones.
    """
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not (M_ACR and M_SR and M_CONF and M_ATOMIZE):
        raise RuntimeError(
            f"{PREFIX} is not configured: the kit adapter must call configure(M_ACR=, M_SR=, M_CONF=, "
            "M_ATOMIZE=) before install"
        )
    mib = block_mib(environ)
    STATE["block_mib"] = mib
    import importlib

    try:
        acr = importlib.import_module(M_ACR)
        sr = importlib.import_module(M_SR)
        conf = importlib.import_module(M_CONF)
        A = importlib.import_module(M_ATOMIZE)
        found = {
            "_get_confidence_scores": acr._get_confidence_scores,
            "compute_ptm": conf.compute_ptm,
            "get_token_frame_atoms": A.get_token_frame_atoms,
            "probs_to_expected_error": conf.probs_to_expected_error,
            "compute_global_predicted_distance_error": conf.compute_global_predicted_distance_error,
        }
        assert (
            sr.compute_ptm is conf.compute_ptm
            and acr.get_token_frame_atoms is A.get_token_frame_atoms
            and acr.probs_to_expected_error is conf.probs_to_expected_error
        )
        _ = (
            conf.get_bin_centers,
            A.broadcast_token_feat_to_atoms,
            A.get_token_atom_index_offset,
            acr.full_complex_sample_ranking_metric,
        )
    except Exception as e:  # noqa: BLE001
        STATE.update(installed=True, state="refused", reason=f"engine_surface:{type(e).__name__}")
        _log(
            f"The OpenFold3 confidence scoring functions do not match the expected version ({type(e).__name__}: "
            f"{str(e)[:160]}). Falling back to the original code."
        )
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    for name, fn in found.items():
        d = digest(fn)
        STATE["digest"][name] = d
        acc = DIGESTS.get(name) or ()
        if acc and d not in acc:
            STATE.update(installed=True, state="refused", reason=f"engine_source:{name}:{d}")
            _log(
                f"Could not verify the source code of {name} (checksum {d}, expected "
                f"{'|'.join(acc)}). Falling back to the original code."
            )
            atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
            return STATE
    if not getattr(acr._get_confidence_scores, "_of3opt_postfwd_mem", False):
        ORIG.update(found)
        ptm = make_compute_ptm(conf.get_bin_centers, conf.compute_ptm)
        conf.compute_ptm = ptm
        sr.compute_ptm = ptm
        frames = make_token_frame_atoms(A, A.get_token_frame_atoms)
        acr.get_token_frame_atoms = frames  # Rebind only in `acr`, so the loss module keeps upstream's version.
        acr._get_confidence_scores = make_get_confidence_scores(acr, acr._get_confidence_scores)
    STATE.update(installed=True, state="on", reason="mib_0" if mib == 0 else "")
    if mib == 0:
        _log(f"installed with {ENV_MIB}=0, using the original scoring code for every call")
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: confidence scores are computed in blocks of up to {mib} MiB (checksums "
            f"{','.join('%s=%s' % kv for kv in sorted(STATE['digest'].items()))})"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE


def uninstall() -> None:
    """Restore upstream's `_get_confidence_scores`, `get_token_frame_atoms` and `compute_ptm`."""
    if not ORIG:
        return
    import importlib

    acr = importlib.import_module(M_ACR)
    sr = importlib.import_module(M_SR)
    conf = importlib.import_module(M_CONF)
    acr._get_confidence_scores = ORIG["_get_confidence_scores"]
    acr.get_token_frame_atoms = ORIG["get_token_frame_atoms"]
    conf.compute_ptm = ORIG["compute_ptm"]
    sr.compute_ptm = ORIG["compute_ptm"]
    ORIG.clear()
    STATE.update(installed=False, state="off", reason="")
