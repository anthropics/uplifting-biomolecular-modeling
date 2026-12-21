"""Row-sharded versions of the AlphaFold 2 heads that read the pair representation.

When `rows_active()` is true, each of P devices runs the patched function bodies on its row block
[N/P, N, c_z]. Otherwise upstream's code runs. `install_heads` accepts only the upstream files
pinned in `HEADS_PIN`, because the bodies transcribe those bytes.

Keep this module Python 3.8 compatible, and import jax only through `_lazy`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List, Tuple

from .. import MemLeverRefused
from . import LEVER as FAMILY_LEVER
from . import _lazy
from . import haiku as _hk
from . import shard as _shard
from . import transition as _tr
from .alphafold import PIN_FILES, PIN_TREE, TREE_CF, TREE_DL, file_sha

__all__ = [
    "install_heads", "confidence_module", "file_sha", "rows_gate", "describe_heads", "HEADS_PIN", "PIN_MODULES",
    "PIN_CONFIDENCE", "CONFIDENCE_IN_GRAPH", "HEADS_BODIES", "HEADS_HAZARDS", "REQUIRED", "REQUIRED_CONFIDENCE",
    "OUTPUTS_ROWS", "SITES",
]

TREE_A, TREE_B = TREE_CF, TREE_DL
PIN_MODULES: Dict[str, str] = PIN_FILES["modules"]
PIN_CONFIDENCE: Dict[str, str] = PIN_FILES["confidence"]
# Maps the SHA-256 of each upstream file whose code is transcribed here to its label.
HEADS_PIN: Dict[str, str] = {**PIN_MODULES, **PIN_CONFIDENCE}
CONFIDENCE_IN_GRAPH: Dict[str, bool] = {sha: PIN_TREE[sha] == TREE_CF for sha in PIN_MODULES}
REQUIRED = (
    "DistogramHead",
    "PredictedAlignedErrorHead",
    "MaskedMsaHead",
    "PredictedLDDTHead",
    "ExperimentallyResolvedHead",
    "common_modules",
    "utils",
)
REQUIRED_CONFIDENCE = (
    "get_confidence_metrics",
    "compute_predicted_aligned_error",
    "predicted_tm_score",
    "compute_plddt",
    "_calculate_bin_centers",
)
MODULES_SUFFIX = ".model.modules"
SITES = (
    "DistogramHead.__call__",
    "PredictedAlignedErrorHead.__call__",
    "confidence.compute_predicted_aligned_error",
    "confidence.predicted_tm_score",
)
HEADS_BODIES: Dict[str, Tuple[str, str]] = {  # Maps each site to its sharding class and a description.
    "DistogramHead.__call__": (
        "row_local+moves_bytes(symmetrize:all_to_all)",
        (
            "Computes the distogram logits on this device's pair rows and symmetrizes them with one all_to_all, "
            "without gathering the full pair."
        ),
    ),
    "PredictedAlignedErrorHead.__call__": (
        "row_local(stock_body,rows_gate)",
        "Runs the original PredictedAlignedErrorHead on this device's pair rows, without gathering the full pair.",
    ),
    "confidence.compute_predicted_aligned_error": (
        "row_local(stock_body,rows_gate)",
        (
            "Runs the original compute_predicted_aligned_error on this device's rows of the logits, only when "
            "confidence is computed inside the program."
        ),
    ),
    "confidence.predicted_tm_score": (
        "row_local+moves_bytes(gather:[N])",
        (
            "Computes the pTM and ipTM terms on this device's rows and gathers the per-row scores before the final "
            "max, only when confidence is computed inside the program."
        ),
    ),
    "MaskedMsaHead/PredictedLDDTHead/ExperimentallyResolvedHead/confidence.compute_plddt": (
        "replicated_by_design(stock,untouched)",
        "Left unchanged and replicated, since these heads do not read the pair representation.",
    ),
}
HEADS_HAZARDS = (
    "dispatch_on_rows_flag_only(caller_raises_it_inside_its_region;never_under_hk_init)",
    "rows_gate(n_loc*P==N_at_trace;whole_pair_under_flag_refused)",
    "ptm_default_residue_weights_over_keys(N=logits.shape[1])",
    "host_confidence_untouched(use_jnp=False_is_stock)",
    "confidence_rebound_on_module_object(modules.confidence_name_is_the_callers)",
    "closure_state_per_install(patches.restore()_is_the_uninstall)",
)
OUTPUTS_ROWS: Dict[str, Tuple[str, ...]] = {
    "in_graph": (
        "distogram/logits",
        "aligned_confidence_probs",
        "predicted_aligned_error",
        "pae_matrix_with_logits/logits",
    ),
    "host": ("distogram/logits", "predicted_aligned_error/logits"),
}
_MARK = "_rowpair_af2_heads_body"  # Marks the replacement functions so that a second install is rejected.
_LAST: Dict[str, Any] = {"sites": [], "confidence": "not_installed", "library": {}, "n_gpu": 1, "axis": None}


def confidence_module(modules: Any, lever: str = FAMILY_LEVER) -> Any:
    """Import the `common.confidence` module of the package that `modules` belongs to."""
    name = str(getattr(modules, "__name__", ""))
    if not name.endswith(MODULES_SUFFIX):
        raise MemLeverRefused(
            lever,
            f"install_heads: expected a '<package>{MODULES_SUFFIX}' module, got {name or modules!r}, so its "
            "common.confidence module cannot be found",
        )
    target = name[: -len(MODULES_SUFFIX)] + ".common.confidence"
    try:
        mod = importlib.import_module(target)
    except ImportError as e:
        raise MemLeverRefused(lever, f"install_heads: failed to import {target} ({e})") from None
    bound = vars(modules).get("confidence")
    if bound is not None and str(getattr(bound, "__name__", target)) != target:
        raise MemLeverRefused(
            lever,
            f"install_heads: {name}.confidence is {getattr(bound, '__name__', bound)!s}, expected {target} "
            "(unsupported AlphaFold version)",
        )
    return mod


def rows_gate(block: Any, n_gpu: int, lever: str, site: str) -> int:
    """Return N/P for a pair row block [N/P, N, ...], or raise for any other shape.

    Without this check, every device could silently process the full pair tensor.
    """
    shp = tuple(int(s) for s in getattr(block, "shape", ()))
    if len(shp) < 2 or shp[0] * int(n_gpu) != shp[1]:
        raise MemLeverRefused(
            lever, f"{site}: expected a pair block of shape [N/P, N, ...] for n_gpu={int(n_gpu)}, got {shp}"
        )
    return shp[0]


def describe_heads() -> Dict[str, Any]:
    """Return a summary of the last install."""
    where = _LAST["confidence"]
    return {
        "conf_sites": ",".join(_LAST["sites"]) or "none",
        "confidence": where,
        "outputs_rows": ",".join(OUTPUTS_ROWS.get(where, ())) or "none",
        "heads_library": ",".join(f"{k}:{v[:8]}" for k, v in sorted(_LAST["library"].items())) or "none",
    }


def install_heads(
    patches: Any, modules: Any, *, lever: str, rows_active: Callable[[], bool], axis: str, n_gpu: int
) -> List[str]:
    """Patch the pair-reading heads to run on row shards and return the patched names.

    `patches.restore()` undoes the install.
    """
    lv = str(lever or FAMILY_LEVER)
    n = int(n_gpu)
    ax = str(axis)
    if n < 1:
        raise MemLeverRefused(lv, f"install_heads: n_gpu must be >= 1, got {n}")
    if not callable(rows_active):
        raise MemLeverRefused(lv, "install_heads: rows_active must be callable")
    mname = str(getattr(modules, "__name__", modules))
    missing = [nm for nm in REQUIRED if not hasattr(modules, nm)]
    if missing:
        raise MemLeverRefused(lv, f"install_heads: {mname} is missing {','.join(missing)}")
    sha = file_sha(modules, lv)
    if sha not in PIN_MODULES:
        raise MemLeverRefused(
            lv,
            f"install_heads: unsupported version of {mname} (sha256 {sha[:12]}). Supported: "
            f"{'; '.join(sorted(set(PIN_MODULES.values())))}",
        )
    if getattr(_hk.stock_body(modules.DistogramHead, "__call__"), _MARK, False):
        raise MemLeverRefused(
            lv, f"install_heads: {mname} heads are already patched, restore the PatchSet that installed them first"
        )
    in_graph = bool(CONFIDENCE_IN_GRAPH[sha])
    imports_confidence = "confidence" in vars(modules)
    if imports_confidence != in_graph:
        raise MemLeverRefused(
            lv,
            f"install_heads: {mname} ({sha[:12]}) {'binds' if imports_confidence else 'does not bind'} the name "
            "'confidence', but the supported version computes confidence "
            f"{'in the program' if in_graph else 'on the host'} (unsupported AlphaFold version)",
        )
    library = {"modules": sha}
    conf_mod = None
    if in_graph:
        conf_mod = confidence_module(modules, lv)
        csha = file_sha(conf_mod, lv)
        if csha not in PIN_CONFIDENCE:
            raise MemLeverRefused(
                lv,
                f"install_heads: unsupported version of {conf_mod.__name__} (sha256 {csha[:12]}). Supported: "
                f"{'; '.join(sorted(set(PIN_CONFIDENCE.values())))}",
            )
        cmissing = [nm for nm in REQUIRED_CONFIDENCE if not hasattr(conf_mod, nm)]
        if cmissing:
            raise MemLeverRefused(lv, f"install_heads: {conf_mod.__name__} is missing {','.join(cmissing)}")
        library["confidence"] = csha
    M = modules
    stock: Dict[str, Any] = {}
    sites: List[str] = []

    # Row-sharded DistogramHead.__call__ (2.3.x modules.py:1526-1549 = dl_binder_design modules.py:1367-1391).
    def distogram_call(self, representations, batch, is_training):
        """Compute this device's rows [N/P, N, bins] of the symmetric distogram logits."""
        if not rows_active():
            return stock["DistogramHead"](self, representations, batch, is_training)
        jnp = _lazy.jnp(lv)
        pair = representations["pair"]
        rows_gate(pair, n, lv, "DistogramHead.__call__")
        half_logits = M.common_modules.Linear(
            self.config.num_bins, initializer=M.utils.final_init(self.global_config), name="half_logits"
        )(pair)
        logits = _tr.symmetrize(half_logits, ax)  # Transposed rows are fetched with all_to_all.
        breaks = jnp.linspace(self.config.first_break, self.config.last_break, self.config.num_bins - 1)
        return dict(logits=logits, bin_edges=breaks)

    setattr(distogram_call, _MARK, True)

    # PredictedAlignedErrorHead.__call__ (2.3.x modules.py:1225-1250 = dl_binder_design
    # modules.py:1138-1163), which is already row-local.
    def aligned_error_call(self, representations, batch, is_training):
        if rows_active():
            rows_gate(representations["pair"], n, lv, "PredictedAlignedErrorHead.__call__")
        return stock["PredictedAlignedErrorHead"](self, representations, batch, is_training)

    setattr(aligned_error_call, _MARK, True)

    try:
        stock["DistogramHead"] = _hk.rebind(patches, M.DistogramHead, "__call__", distogram_call, lv)
        sites.append("DistogramHead.__call__")
        stock["PredictedAlignedErrorHead"] = _hk.rebind(
            patches, M.PredictedAlignedErrorHead, "__call__", aligned_error_call, lv
        )
        sites.append("PredictedAlignedErrorHead.__call__")
        if conf_mod is not None:
            C = conf_mod
            stock_cpae = C.compute_predicted_aligned_error
            stock_ptm = C.predicted_tm_score

            # Shape-checked confidence.compute_predicted_aligned_error (2.3.x confidence.py:89-112).
            def compute_predicted_aligned_error(logits, breaks, use_jnp=False):
                if use_jnp and rows_active():
                    rows_gate(logits, n, lv, "confidence.compute_predicted_aligned_error")
                return stock_cpae(logits, breaks, use_jnp=use_jnp)

            setattr(compute_predicted_aligned_error, _MARK, True)

            # Row-sharded confidence.predicted_tm_score (2.3.x confidence.py:114-170).
            def predicted_tm_score(logits, breaks, residue_weights=None, asym_id=None, use_jnp=False):
                """Compute pTM or ipTM from logits rows [N/P, N, bins] as a replicated scalar."""
                if not (use_jnp and rows_active()):
                    return stock_ptm(logits, breaks, residue_weights=residue_weights, asym_id=asym_id, use_jnp=use_jnp)
                jax = _lazy.jax(lv)
                jnp = _lazy.jnp(lv)
                n_loc = rows_gate(logits, n, lv, "confidence.predicted_tm_score")
                num_keys = int(logits.shape[1])  # Upstream uses logits.shape[0], which is only N/P here.
                if residue_weights is None:
                    residue_weights = jnp.ones(num_keys)
                if int(residue_weights.shape[0]) != num_keys:
                    raise MemLeverRefused(
                        lv,
                        f"confidence.predicted_tm_score: residue_weights has {int(residue_weights.shape[0])} "
                        f"entries, expected N={num_keys}",
                    )
                mine = _shard.local_block(residue_weights, ax, n_loc, dim=0)
                bin_centers = C._calculate_bin_centers(breaks, use_jnp=True)
                clipped_num_res = jnp.maximum(residue_weights.sum(), 19)
                d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
                probs = jax.nn.softmax(logits, axis=-1)
                tm_per_bin = 1.0 / (1 + jnp.square(bin_centers) / jnp.square(d0))
                predicted_tm_term = (probs * tm_per_bin).sum(-1)
                if asym_id is None:
                    pair_mask = jnp.full((n_loc, num_keys), True)
                else:
                    if int(asym_id.shape[0]) != num_keys:
                        raise MemLeverRefused(
                            lv,
                            f"confidence.predicted_tm_score: asym_id has {int(asym_id.shape[0])} "
                            f"entries, expected N={num_keys}",
                        )
                    pair_mask = _shard.local_block(asym_id, ax, n_loc, dim=0)[:, None] != asym_id[None, :]
                predicted_tm_term *= pair_mask
                pair_residue_weights = pair_mask * (residue_weights[None, :] * mine[:, None])
                normed_residue_mask = pair_residue_weights / (1e-8 + pair_residue_weights.sum(-1, keepdims=True))
                per_alignment = (predicted_tm_term * normed_residue_mask).sum(-1)
                per_alignment = _shard.gather(per_alignment, ax, dim=0)  # [N] on every device.
                return (per_alignment * residue_weights).max()

            setattr(predicted_tm_score, _MARK, True)

            patches.replace(C, "compute_predicted_aligned_error", compute_predicted_aligned_error)
            sites.append("confidence.compute_predicted_aligned_error")
            patches.replace(C, "predicted_tm_score", predicted_tm_score)
            sites.append("confidence.predicted_tm_score")
    except Exception:
        patches.restore()
        raise
    _LAST.update(sites=list(sites), confidence="in_graph" if in_graph else "host", library=library, n_gpu=n, axis=ax)
    return sites
