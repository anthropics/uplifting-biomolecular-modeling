# Parts are from AlphaFold 2's modules.py, modules_multimer.py, folding.py and folding_multimer.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-12): splits the pair representation by
# rows across several devices.
"""Row-sharded AlphaFold 2 pair stack in Haiku, run across P > 1 GPUs.

Patches upstream's pair layers so that each GPU runs them on its row block [N/P, N, C] of the pair
representation, with collectives inserted. Results are not bit-identical to a single-GPU run.

The unfused `TriangleMultiplication` branch transcribes `modules.py` `_triangle_multiplication`
(2.3.x) = the earlier library's `TriangleMultiplication.__call__` body.
"""

from __future__ import annotations

import contextlib as _contextlib
import hashlib
import threading as _threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .. import MemLeverRefused
from . import LEVER as FAMILY_LEVER
from . import haiku as _hk
from . import shard as _shard
from . import transition as _transition
from . import triatt as _triatt
from . import trimul as _trimul

TREE_CF = "alphafold-colabfold 2.3.13"  # AlphaFold 2.3.x library, including the multimer modules.
TREE_DL = "dl_binder_design cafa3853"  # Monomer library used by dl_binder_design's af2_initial_guess.
PIN_FILES: Dict[str, Dict[str, str]] = {  # Labels of the pinned upstream files, keyed by module and sha256.
    "modules": {
        "fec9f1210f865dbdd049c50359baed97146a97b1306dc37d335b22f79c261ea0": TREE_CF + " alphafold/model/modules.py",
        "f4a8229bd130d1376d5e61540e47217012ed60a1460cb8f19d09f28dc38f94c4": TREE_DL + " alphafold/model/modules.py",
        "88021383e6541da2c9ac69a8054a99de089f47642ca07b9bca0123d325bb4140": TREE_DL
        + " alphafold/model/modules.py with the kit's patch to Attention.__call__",
    },
    "modules_multimer": {
        "d07d0a4e00bbaa1f4c2d080507d6908ef6d5a96f4cfa6edfe9c673e1b75d4345": TREE_CF
        + " alphafold/model/modules_multimer.py"
    },
    "folding": {
        "85295f2ca8fa9b7ff7a369e645ee4e948e33132f246d509cf002dbf9ff75c1ac": TREE_CF + " alphafold/model/folding.py",
        "63e943be2e57b5da47fe0ee13a41fbd21f497fa2bdc9e7b67941b14df648a06e": TREE_DL + " alphafold/model/folding.py",
    },
    "folding_multimer": {
        "6eb571fba2812c54ae65c465bc1c1f8bdb92131e2a635dabd7834cefe6f028d5": TREE_CF
        + " alphafold/model/folding_multimer.py"
    },
    "confidence": {
        "36b4b6df974d2186b24b2ae82e53395ce4a7c98cf46991cf8c8a0287c2ba75d5": TREE_CF
        + " alphafold/common/confidence.py (computed in the program with jax.numpy, use_jnp=True)"
    },
}
# All pinned hashes. By default, `install` rejects any other.
PIN: Dict[str, str] = {sha: label for group in PIN_FILES.values() for sha, label in group.items()}
PIN_TREE: Dict[str, str] = {sha: (TREE_CF if label.startswith(TREE_CF) else TREE_DL) for sha, label in PIN.items()}
HAZARDS = (
    "col_attention_mask_from_gathered_mask(no_symmetry_assumed)",
    "rngless_body_frame(apply;safe_key_explicit)",
    "dropout=stock(is_training)",
    "module_state_trace_flags(thread_local)",
    "prologue_interceptor(module_names_pinned)",
    "hk_name_proxy(while_loop,fori_loop,scan;carry_by_name)",
    "structure_key_drawn_outside_region(stock_position)",
    "multimer_structure_outside_region_when_replicated",
)
SOURCE = "colabfold_opt"
CF, DL, MM = (
    "alphafold-colabfold 2.3.13 modules.py",
    "dl_binder_design cafa3853 modules.py",
    "alphafold-colabfold 2.3.13 modules_multimer.py",
)
BODIES = {
    "EvoformerIteration.__call__": ("moves_bytes", SOURCE),
    "TemplateEmbeddingIteration.__call__": ("moves_bytes", SOURCE),
    "TemplatePairStack.__call__": ("moves_bytes", "this module (same region form as the template iteration)"),
    "TriangleMultiplication.__call__": (
        "complete_contraction",
        SOURCE + " (fused); modules.py _triangle_multiplication (unfused)",
    ),
    "TriangleAttention.__call__": ("row_local", SOURCE),
    "OuterProductMean.__call__": ("row_local", SOURCE),
    "MSARowAttentionWithPairBias.__call__": ("row_local", SOURCE),
    "EmbeddingsAndEvoformer.__call__": (
        "moves_bytes",
        (
            f"original body with prev_pair and the output pair constrained to rows ({CF}:1871-2095, "
            f"{DL}:1701-1928, {MM}:628-775)"
        ),
    ),
    "prologue(prev_pos_linear,prev_pair_norm,pair_activiations,position_activations)": (
        "moves_bytes",
        f"{CF}:1911,1925,1940; {DL}:1739,1758,1775; {MM}:561,620,635 (operand and output constrained to rows)",
    ),
    "hk.while_loop/hk.scan(carry prev_pair,pair)": (
        "moves_bytes",
        f"{DL}:388-391 (recycle), {CF}:298-301 / {DL}:191-195 (ensemble), {MM}:334-335 (ensemble scan)",
    ),
    "AlphaFoldIteration.__call__(heads region)": (
        "moves_bytes",
        f"{CF}:236-368 = {DL}:143-268; {MM}:295-403 (original heads loop in one region over the pair rows)",
    ),
    "confidence.get_confidence_metrics(region)": (
        "moves_bytes",
        (
            f"{CF}:466-476, {MM}:467-478 call alphafold/common/confidence.py:172-213 in the program (region over the "
            "aligned-error logits rows)"
        ),
    ),
}

# Row-sharded distogram head, aligned-error head and confidence metrics.
HEADS_MODULE = "opt_core.mem.rowpair_jax.alphafold_heads"
TEMPLATE_MODULE = "opt_core.mem.rowpair_jax.alphafold_template"  # Row-sharded template embedding.
PAIR_HEADS = ("distogram", "predicted_aligned_error")  # Heads besides the structure module that read the pair.
TEMPLATE_ITERATION = "TemplateEmbeddingIteration"
TEMPLATE_PAIR_STACK = "TemplatePairStack"
SITE_GROUPS = ("trunk", "model", "heads")  # Each group of patches requires the previous ones.
TRIMUL_DEFAULT = _trimul.DEFAULT
HEAD_WORDS = ("sharded", "replicated")
EVOFORMER_SCOPE = "evoformer"  # Haiku scope name of EmbeddingsAndEvoformer.
# Embedding modules before the Evoformer that produce [N, N, c] pair tensors.
PROLOGUE_PAIR_MODULES = ("prev_pos_linear", "prev_pair_norm", "pair_activiations", "position_activations")
PROLOGUE_SINGLE_MODULES = ("left_single", "right_single")  # Projections whose broadcast sum creates the pair.
PAIR_CARRY_KEYS = ("prev_pair", "pair")  # Loop carry keys that hold the pair representation.
# Non-pair carry leaves, left unconstrained whatever their shape.
KNOWN_CARRY_KEYS = ("prev_pos", "prev_msa_first_row", "msa", "msa_first_row", "single", "structure_module")
ROW_LEAVES_IN = (("prev", "prev_pair"), ("prev_pair",))  # Key path suffixes of the row-sharded jit inputs.
# Outputs that stay row-sharded if their shape is [N, N, ...].
ROW_LEAVES_OUT = (
    ("pair",),
    ("prev", "prev_pair"),
    ("distogram", "logits"),
    ("predicted_aligned_error", "logits"),
    ("predicted_aligned_error",),
    ("aligned_confidence_probs",),
    ("pae_matrix_with_logits", "logits"),
)

_PLAN_EMPTY: Dict[str, Any] = {
    "rmesh": None,
    "axis": None,
    "n_gpu": 1,
    "modules": None,
    "multimer": None,
    "patches": None,
    "stock": {},
    "schedule": "gather",
    "lever": FAMILY_LEVER,
    "regions_built": 0,
    "padded_calls": 0,
    "shas": {},
    "sites": (),
    "model": False,
    "heads_on": False,
    "heads": "not_installed",
    "conf": "not_installed",
    "structure": "not_installed",
    "structure_reason": "none",
    "conf_reason": "none",
    "template": "replicated",
    "template_reason": "none",
    "library": {},
    "outputs_rows": [],
    "inputs_rows": [],
    "runner_wrapped": "none",
    "heads_sites": [],
    "template_sites": [],
    "structure_sites": [],
}
_TREE: Dict[str, Any] = {"pae_asym_id": False}
_PLAN: Dict[str, Any] = dict(_PLAN_EMPTY)


def installed() -> bool:
    return _PLAN["patches"] is not None


class _TraceState(_threading.local):
    """Thread-local flags used while tracing the heads region."""

    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.heads = 0
        self.heads_rows, self.heads_rows_conf = False, False


_S = _TraceState()


def in_manual_region() -> bool:
    """Return whether tracing is inside a shard_map region from this package.

    Code inside a region sees local blocks and must not add sharding constraints or nested regions.
    """
    return _hk.in_region()


def in_sharded_region() -> bool:
    """Return True inside a trunk or template region, where pair layers see local rows."""
    return _hk.in_region() and int(_S.heads) == 0


def heads_rows() -> bool:
    """Return whether the structure module sees local pair rows [N/P, N, c_z]."""
    return bool(_S.heads_rows)


def heads_rows_conf() -> bool:
    """Return whether the distogram head, PAE head and confidence metrics see local rows."""
    return bool(_S.heads_rows_conf)


@_contextlib.contextmanager
def _manual_body(rng: Any, lever: str):
    """Enter a Haiku frame with `rng` for running the heads inside shard_map."""
    _S.heads += 1
    try:
        with _hk.body_frame(rng, lever):
            yield
    finally:
        _S.heads -= 1


def _region(body, rmesh, in_specs, out_specs):
    """Build a trunk or template shard_map region around `body`."""
    _PLAN["regions_built"] += 1
    return _hk.region(body, rmesh, in_specs=in_specs, out_specs=out_specs, lever=_PLAN["lever"])


def _site_word(name: str) -> str:
    """Shorten a PatchSet name to `Owner.attr`."""
    head, attr = name.rsplit(".", 1) if "." in name else (name, "")
    return f"{head.rsplit('.', 1)[-1]}.{attr}" if attr else head


def describe() -> Dict[str, Any]:
    """Return the installed plan's settings and counters."""
    p = _PLAN["patches"]
    model = bool(_PLAN["model"])
    lib = _PLAN.get("library") or {}
    heads_words: Dict[str, Any] = {
        "conf_sites": ",".join(_PLAN.get("heads_sites") or []) or "none",
        "confidence": ("in_graph" if lib.get("confidence") is not None else "host")
        if _PLAN["heads_on"]
        else "not_installed",
        "structure_sites": ",".join(_PLAN.get("structure_sites") or []) or "none",
        "template_sites": ",".join(_PLAN.get("template_sites") or []) or "none",
    }
    if _PLAN["conf"] == "sharded":
        mod = _optional_module(HEADS_MODULE)
        described = getattr(mod, "describe_heads", None)
        if described is not None:
            for k, v in dict(described() or {}).items():
                if k == "outputs_rows":
                    continue  # Use the output leaves recorded by apply_shardings instead.
                heads_words[k] = ",".join(v) if isinstance(v, (list, tuple)) else v
    return {
        "sites": ",".join(sorted(set(_site_word(n) for n in p.names()))) if p else "none",
        "schedule": _PLAN["schedule"],
        "kernel": "jnp",
        "kernel_reason": "xla_path_under_rowpair",
        "regions_built": _PLAN["regions_built"],
        "padded_calls": _PLAN.get("padded_calls", 0),
        "msa": "replicated",
        "heads": _PLAN["heads"],
        "conf": _PLAN["conf"],
        "conf_reason": _PLAN.get("conf_reason", "none"),
        "structure": _PLAN["structure"],
        "structure_reason": _PLAN["structure_reason"],
        "recycle": "rows" if model else "replicated",
        "template": _PLAN.get("template", "replicated"),
        "template_reason": _PLAN.get("template_reason", "none"),
        "masks": "replicated",
        "outputs_rows": ",".join(_PLAN["outputs_rows"]) or "none",
        "inputs_rows": ",".join(_PLAN["inputs_rows"]) or "none",
        "library": ",".join(f"{k.rsplit('.', 1)[-1]}:{v[:8]}" for k, v in sorted(_PLAN["shas"].items())) or "none",
        "hazards": ",".join(HAZARDS),
        **heads_words,
    }


LIBRARY = ("alphafold.model.modules", "alphafold.model.modules_multimer")


def library(lever: str = FAMILY_LEVER, multimer: bool = True):
    """Return (modules, modules_multimer | None), raising MemLeverRefused if not importable."""
    import importlib  # noqa: PLC0415

    out = []
    for name in LIBRARY[: 2 if multimer else 1]:
        try:
            out.append(importlib.import_module(name))
        except ImportError as e:
            raise MemLeverRefused(lever, f"{name} not importable ({e})") from None
    return (out[0], out[1] if multimer else None)


def file_sha(module: Any, lever: str = FAMILY_LEVER) -> str:
    """Return the sha256 of a module's source file."""
    path = getattr(module, "__file__", None)
    if not path:
        raise MemLeverRefused(
            lever, f"{getattr(module, '__name__', module)!s} has no __file__, so its checksum cannot be verified"
        )
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_pin(
    modules: Any,
    multimer: Any = None,
    pin: Optional[Dict[str, str]] = None,
    lever: str = FAMILY_LEVER,
    extra: Sequence[Any] = (),
) -> Dict[str, str]:
    """Check that each given module's sha256 is in `pin` and return {name: sha}."""
    want = PIN if pin is None else pin
    out = {}
    for m in (modules, multimer, *extra):
        if m is None:
            continue
        sha = file_sha(m, lever)
        if sha not in want:
            raise MemLeverRefused(
                lever,
                f"install: {getattr(m, '__name__', m)!s} has sha256 {sha[:12]}, which is not a supported version "
                f"(expected one of: {'; '.join(sorted(set(want.values())))})",
            )
        out[str(getattr(m, "__name__", m))] = sha
    return out


def model_library(modules: Any, multimer: Any = None, lever: str = FAMILY_LEVER) -> Dict[str, Any]:
    """Return upstream's folding and confidence modules, keyed by name."""
    lib: Dict[str, Any] = {
        "folding": getattr(modules, "folding", None),
        "folding_multimer": None,
        "confidence": getattr(modules, "confidence", None),
        "confidence_multimer": None,
    }
    if multimer is not None:
        lib["folding_multimer"] = getattr(multimer, "folding_multimer", None)
        lib["confidence_multimer"] = getattr(multimer, "confidence", None)
    return lib


def install(
    rmesh: Any,
    modules: Any,
    multimer: Any = None,
    *,
    heads: str = "sharded",
    conf: str = "sharded",
    sites: Sequence[str] = SITE_GROUPS,
    schedule: str = TRIMUL_DEFAULT,
    lever: Optional[str] = None,
    pin: Optional[Dict[str, str]] = None,
    patches: Any = None,
    _test_single_device_mesh: bool = False,
):
    """Patch the pair layers for row sharding on `rmesh` and return the PatchSet.

    `sites` controls whether the embeddings, loops and templates ("model") and the output heads
    ("heads") are also patched. Raises if a source file is not pinned.
    """
    lv = str(lever or FAMILY_LEVER)
    n = int(getattr(rmesh, "n_gpu", 0) or 0)
    sites = tuple(str(s) for s in (sites or ()))
    want_model, want_heads = "model" in sites, "heads" in sites
    lib: Dict[str, Any] = {}
    extra: List[Any] = []
    if want_model:
        lib = model_library(modules, multimer, lv)
        extra = [lib["folding"], lib["folding_multimer"], lib["confidence"]]
    shas = check_pin(modules, multimer, pin, lv, extra=extra)
    patches = patches if patches is not None else _hk.PatchSet(lv)
    stock: Dict[str, Any] = {}
    structure, structure_reason, conf_state, conf_reason = "not_installed", "none", "not_installed", "none"
    template_state, template_reason = "replicated", ("trunk_only" if not want_model else "none")
    heads_sites: List[str] = []
    template_sites: List[str] = []
    structure_sites: List[str] = []
    try:
        stock["EvoformerIteration"] = _hk.rebind(
            patches, modules.EvoformerIteration, "__call__", _evoformer_iteration_call, lv
        )
        stock["TriangleMultiplication"] = _hk.rebind(
            patches, modules.TriangleMultiplication, "__call__", _triangle_multiplication_call, lv
        )
        stock["TriangleAttention"] = _hk.rebind(
            patches, modules.TriangleAttention, "__call__", _triangle_attention_call, lv
        )
        stock["OuterProductMean"] = _hk.rebind(
            patches, modules.OuterProductMean, "__call__", _outer_product_mean_call, lv
        )
        stock["MSARowAttentionWithPairBias"] = _hk.rebind(
            patches, modules.MSARowAttentionWithPairBias, "__call__", _msa_row_attention_call, lv
        )
        if multimer is not None:
            stock[TEMPLATE_ITERATION] = _hk.rebind(
                patches, getattr(multimer, TEMPLATE_ITERATION), "__call__", _template_iteration_call, lv
            )
        if hasattr(modules, TEMPLATE_PAIR_STACK):
            stock[TEMPLATE_PAIR_STACK] = _hk.rebind(
                patches, getattr(modules, TEMPLATE_PAIR_STACK), "__call__", _template_pair_stack_call, lv
            )
        if want_model:
            stock["EmbeddingsAndEvoformer"] = _hk.rebind(
                patches, modules.EmbeddingsAndEvoformer, "__call__", _make_embeddings_call("EmbeddingsAndEvoformer"), lv
            )
            patches.replace(modules, "hk", _HKProxy(modules.hk))
            if multimer is not None:
                stock["multimer.EmbeddingsAndEvoformer"] = _hk.rebind(
                    patches,
                    multimer.EmbeddingsAndEvoformer,
                    "__call__",
                    _make_embeddings_call("multimer.EmbeddingsAndEvoformer"),
                    lv,
                )
                patches.replace(multimer, "hk", _HKProxy(multimer.hk))
            templ_mod = _optional_module(TEMPLATE_MODULE)
            if templ_mod is not None:
                hook = {"_test_single_device_mesh": True} if _test_single_device_mesh else {}
                template_sites = list(
                    templ_mod.install_template(
                        patches,
                        modules,
                        multimer,
                        lever=lv,
                        rmesh=rmesh,
                        axis=str(rmesh.axis),
                        n_gpu=n,
                        active=_model_here,
                        in_region=in_manual_region,
                        region=_region,
                        **hook,
                    )
                    or []
                )
                template_state = "rows"
            else:
                template_state, template_reason = "replicated", "alphafold_template_absent"
        if want_heads:
            _TREE.update(_tree_facts(modules, multimer))
            stock["AlphaFoldIteration"] = _hk.rebind(
                patches, modules.AlphaFoldIteration, "__call__", _alphafold_iteration_call, lv
            )
            if multimer is not None:
                stock["multimer.AlphaFoldIteration"] = _hk.rebind(
                    patches, multimer.AlphaFoldIteration, "__call__", _alphafold_iteration_multimer_call, lv
                )
            # In-graph confidence metrics get their own region if `conf` is sharded.
            if lib.get("confidence") is not None:
                patches.replace(modules, "confidence", _ConfidenceProxy(lib["confidence"]))
            if lib.get("confidence_multimer") is not None:
                patches.replace(multimer, "confidence", _ConfidenceProxy(lib["confidence_multimer"]))
            if conf == "sharded":
                heads_mod = _optional_module(HEADS_MODULE)
                if heads_mod is not None:
                    heads_sites = list(
                        heads_mod.install_heads(
                            patches, modules, lever=lv, rows_active=heads_rows_conf, axis=str(rmesh.axis), n_gpu=n
                        )
                        or []
                    )
                    conf_state = "sharded"
                else:
                    conf_state, conf_reason = "replicated", "alphafold_heads_absent"
            else:
                conf_state, conf_reason = "replicated", "requested"
            if heads == "sharded":
                # Shard the structure module's InvariantPointAttention by rows.
                installer = globals().get("_install_structure")
                if installer is not None:
                    structure_sites = list(
                        installer(
                            patches, {"folding": lib["folding"], "folding_multimer": lib.get("folding_multimer")}, lv
                        )
                        or []
                    )
                    structure = "sharded"
                else:
                    structure, structure_reason = "replicated", "ipa_row_bodies_absent"
            else:
                structure, structure_reason = "replicated", "requested"
    except Exception:
        patches.restore()
        for mod_name in (TEMPLATE_MODULE, HEADS_MODULE):
            mod = _optional_module(mod_name)
            forget = getattr(mod, "forget", None) if mod is not None else None
            if callable(forget):
                forget()
        raise
    if want_heads and structure == "replicated" and multimer is not None:
        # A replicated multimer structure module runs before the heads region.
        structure_reason = f"{structure_reason}+multimer_stock_outside_region"
    heads_eff = ("sharded" if "sharded" in (structure, conf_state) else "replicated") if want_heads else "not_installed"
    _S.reset()
    _PLAN.update(
        rmesh=rmesh,
        axis=str(rmesh.axis),
        n_gpu=n,
        modules=modules,
        multimer=multimer,
        patches=patches,
        stock=stock,
        schedule=str(schedule),
        lever=lv,
        regions_built=0,
        shas=shas,
        padded_calls=0,
        sites=sites,
        model=want_model,
        heads_on=want_heads,
        heads=heads_eff,
        conf=conf_state,
        conf_reason=conf_reason,
        structure=structure,
        structure_reason=structure_reason,
        template=template_state,
        template_reason=template_reason,
        library=lib,
        outputs_rows=[],
        inputs_rows=[],
        runner_wrapped="none",
        heads_sites=heads_sites,
        template_sites=template_sites,
        structure_sites=structure_sites,
    )
    return patches


def uninstall() -> List[str]:
    """Restore the patched upstream attributes and return their names."""
    p = _PLAN["patches"]
    names = p.restore() if p is not None else []
    for mod_name in (TEMPLATE_MODULE, HEADS_MODULE):
        mod = _optional_module(mod_name)
        forget = getattr(mod, "forget", None) if mod is not None else None
        if callable(forget):
            forget()
    _PLAN.clear()
    _PLAN.update(dict(_PLAN_EMPTY))
    _PLAN["stock"], _PLAN["library"], _PLAN["outputs_rows"], _PLAN["inputs_rows"] = {}, {}, [], []
    _S.reset()
    return names


def pad_multiple() -> int:
    """Return the number that the row count must be divisible by."""
    return int(_PLAN["n_gpu"]) if installed() else 1


def _path_keys(path) -> Tuple[str, ...]:
    """Return the dict keys of a jax key path."""
    out = []
    for entry in path:
        key = getattr(entry, "key", None)
        if key is not None and not hasattr(entry, "idx"):
            out.append(str(key))
    return tuple(out)


def _row_leaf(
    keys: Tuple[str, ...], shape: Sequence[int], table: Sequence[Tuple[str, ...]], n_gpu: int, lever: str
) -> bool:
    """Return whether a leaf has shape [N, N, ...] and a key path ending in an entry of `table`.

    Raises if such a leaf's N is not a multiple of `n_gpu`.
    """
    if not any(len(keys) >= len(t) and tuple(keys[len(keys) - len(t) :]) == tuple(t) for t in table):
        return False
    if len(shape) < 2 or int(shape[0]) != int(shape[1]):
        return False
    try:
        _shard.local_extent(int(shape[0]), int(n_gpu), lever)
    except MemLeverRefused as e:
        raise MemLeverRefused(
            lever,
            f"{e.reason}; pair-shaped leaf {'.'.join(keys)} is row-sharded, so the input must be padded to a "
            f"multiple of n_gpu={int(n_gpu)}",
        ) from None
    return True


def apply_shardings(
    rmesh: Any, in_tree_shapes: Any, out_tree_shapes: Any, lever: Optional[str] = None
) -> Tuple[Any, Any]:
    """Return (in_shardings, out_shardings) for jitting the model's apply.

    Pair-shaped leaves named in ROW_LEAVES_IN and ROW_LEAVES_OUT are row-sharded if the `model`
    patches are installed. All other leaves are replicated.
    """
    from ._lazy import jax as _lazy_jax  # noqa: PLC0415

    lv = str(lever or _PLAN["lever"])
    jax = _lazy_jax(lv)
    axis = str(getattr(rmesh, "axis", None) or _PLAN["axis"])
    n_gpu = int(getattr(rmesh, "n_gpu", 0) or _PLAN["n_gpu"])
    rep = _shard.named(rmesh, _shard.replicated_spec())
    model = installed() and bool(_PLAN["model"])
    chosen: Dict[str, List[str]] = {"in": [], "out": []}

    def build(tree, table, which):
        def leaf(path, x):
            shape = getattr(x, "shape", None)
            if not model or shape is None:
                return rep
            keys = _path_keys(path)
            if _row_leaf(keys, tuple(shape), table, n_gpu, lv):
                chosen[which].append(".".join(keys[-2:]) if len(keys) >= 2 else ".".join(keys))
                return _shard.named(rmesh, _shard.rows_spec(axis, len(shape), 0))
            return rep

        return jax.tree_util.tree_map_with_path(leaf, tree)

    ins = build(in_tree_shapes, ROW_LEAVES_IN, "in")
    outs = build(out_tree_shapes, ROW_LEAVES_OUT, "out")
    if installed():
        _PLAN["inputs_rows"] = sorted(set(chosen["in"]))
        _PLAN["outputs_rows"] = sorted(set(chosen["out"]))
    return ins, outs


class _RowJit:
    """Jit `fn` with row shardings, cached per argument structure, shapes and dtypes."""

    def __init__(self, fn: Callable, rmesh: Any, n_args: int, lever: str, jit_kwargs: Dict[str, Any]):
        self._fn, self._rmesh, self._n_args, self._lever, self._jit_kwargs = (
            fn,
            rmesh,
            int(n_args),
            lever,
            dict(jit_kwargs),
        )
        self._cache: Dict[Any, Callable] = {}
        self.__wrapped__ = fn

    def _key(self, jax, args, kwargs):
        def sig(x):
            return (tuple(getattr(x, "shape", ()) or ()), str(getattr(x, "dtype", type(x).__name__)))

        return (
            jax.tree_util.tree_structure((args, kwargs)),
            tuple(sig(x) for x in jax.tree_util.tree_leaves((args, kwargs))),
        )

    def __call__(self, *args, **kwargs):
        from ._lazy import jax as _lazy_jax  # noqa: PLC0415

        jax = _lazy_jax(self._lever)
        key = self._key(jax, args, kwargs)
        jitted = self._cache.get(key)
        if jitted is None:
            rep = _shard.named(self._rmesh, _shard.replicated_spec())
            out_shapes = jax.eval_shape(self._fn, *args, **kwargs)
            head = tuple(args[: self._n_args])
            ins_head, outs = apply_shardings(self._rmesh, head, out_shapes, self._lever)
            ins = tuple(ins_head) + tuple(jax.tree_util.tree_map(lambda _: rep, a) for a in args[self._n_args :])
            jitted = (jax.jit(self._fn, in_shardings=ins, out_shardings=outs, **self._jit_kwargs), ins)
            self._cache[key] = jitted
        fn, ins = jitted
        # Put each argument in its expected layout, resharding if needed.
        args = tuple(jax.device_put(a, s) for a, s in zip(args, ins))
        return fn(*args, **kwargs)


def jit_sharded(fn: Callable, rmesh: Any, n_args: int = 3, lever: Optional[str] = None, **jit_kwargs) -> Callable:
    """Wrap `fn` so that it is jitted with shardings from apply_shardings.

    Only the first `n_args` positional arguments can be row-sharded. The rest are replicated.
    """
    lv = str(lever or _PLAN["lever"])
    return _RowJit(fn, rmesh, int(n_args), lv, jit_kwargs)


def wrap_runner(
    runner: Any, rmesh: Any, attr: str = "apply", n_args: int = 3, lever: Optional[str] = None, **jit_kwargs
) -> Any:
    """Replace `runner.<attr>` with a row-sharded jit of it and return the runner."""
    lv = str(lever or _PLAN["lever"])
    fn = getattr(runner, attr, None)
    setattr(runner, attr, jit_sharded(fn, rmesh, n_args=n_args, lever=lv, **jit_kwargs))
    _PLAN["runner_wrapped"] = f"{type(runner).__name__}.{attr}"
    return runner


def _rows_extent(n_rows: int) -> int:
    """Return the per-GPU row count, raising unless the GPU count divides `n_rows`."""
    lv, p = str(_PLAN["lever"] or FAMILY_LEVER), int(_PLAN["n_gpu"])
    try:
        return _shard.local_extent(int(n_rows), p, lv)
    except MemLeverRefused as e:
        raise MemLeverRefused(
            lv, f"{e.reason}; with sites=model/heads the input must be padded to a multiple of n_gpu={p}"
        ) from None


def _model_here() -> bool:
    return installed() and bool(_PLAN["model"]) and not in_manual_region()


def _heads_here() -> bool:
    return installed() and bool(_PLAN["heads_on"]) and not in_manual_region()


def _optional_module(name: str):
    import importlib  # noqa: PLC0415

    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _tree_facts(modules: Any, multimer: Any = None) -> Dict[str, Any]:
    import inspect  # noqa: PLC0415

    src = inspect.getsource(modules.AlphaFoldIteration.__call__)
    return {"pae_asym_id": "ret[name]['asym_id'] = batch['asym_id']" in src}


def _haiku(lever: str):
    try:
        import haiku as hk  # noqa: PLC0415
    except ImportError as e:
        raise MemLeverRefused(lever, f"haiku not importable ({e})") from None
    return hk


def _intercept_methods(hk: Any):
    fn = getattr(hk, "intercept_methods", None)
    return fn if fn is not None else hk.experimental.intercept_methods


def _prologue_interceptor(next_f, args, kwargs, context):
    """Constrain the inputs and outputs of PROLOGUE_PAIR_MODULES to row sharding."""
    if not _model_here() or getattr(context, "method_name", "__call__") != "__call__":
        return next_f(*args, **kwargs)
    parts = str(getattr(getattr(context, "module", None), "module_name", "") or "").split("/")
    name = parts[-1] if len(parts) >= 2 and EVOFORMER_SCOPE in parts[:-1] else None
    rmesh = _PLAN["rmesh"]
    if name in PROLOGUE_SINGLE_MODULES:
        out = next_f(*args, **kwargs)
        if getattr(out, "ndim", 0) != 2:
            return out
        return _shard.constrain(out, rmesh) if name == PROLOGUE_SINGLE_MODULES[0] else _shard.replicate(out, rmesh)
    if name not in PROLOGUE_PAIR_MODULES:
        return next_f(*args, **kwargs)
    if args and getattr(args[0], "ndim", 0) == 3:
        args = (_shard.constrain(args[0], rmesh),) + tuple(args[1:])
    out = next_f(*args, **kwargs)
    return _shard.constrain(out, rmesh) if getattr(out, "ndim", 0) == 3 else out


def _make_embeddings_call(key: str):
    """Build an `EmbeddingsAndEvoformer.__call__` that keeps the pair row-sharded."""

    def _embeddings_call(self, batch, is_training, safe_key=None):
        stock = _PLAN["stock"][key]
        if not _model_here():
            return stock(self, batch, is_training, safe_key=safe_key)
        rmesh, lv = _PLAN["rmesh"], _PLAN["lever"]
        hk = _haiku(lv)
        batch = dict(batch)
        if "prev_pair" in batch:
            _rows_extent(int(batch["prev_pair"].shape[0]))
            batch["prev_pair"] = _shard.constrain(batch["prev_pair"], rmesh)
        with _intercept_methods(hk)(_prologue_interceptor):
            out = stock(self, batch, is_training, safe_key=safe_key)
        out = dict(out)
        out["pair"] = _shard.constrain(out["pair"], rmesh)
        return out

    _embeddings_call.__name__ = "_embeddings_call"
    return _embeddings_call


def _pair_shaped(x: Any) -> bool:
    shape = getattr(x, "shape", None)
    return shape is not None and len(shape) == 3 and int(shape[0]) == int(shape[1])


def _constrain_loop_carry(carry: Any, path: str = "") -> Any:
    """Constrain loop carry entries named in PAIR_CARRY_KEYS to row sharding.

    Raises if a pair-shaped array has an unknown key.
    """
    rmesh, lv = _PLAN["rmesh"], str(_PLAN["lever"] or FAMILY_LEVER)
    if isinstance(carry, dict):
        out = {}
        for k, v in carry.items():
            if isinstance(v, (dict, tuple, list)):
                out[k] = _constrain_loop_carry(v, f"{path}/{k}")
            elif k in PAIR_CARRY_KEYS and getattr(v, "ndim", 0) == 3:
                out[k] = _shard.constrain(v, rmesh)
            elif k not in KNOWN_CARRY_KEYS and k not in PAIR_CARRY_KEYS and _pair_shaped(v):
                raise MemLeverRefused(
                    lv,
                    f"loop carry leaf {path}/{k} with shape {tuple(int(s) for s in v.shape)} looks pair-shaped but is "
                    f"not in PAIR_CARRY_KEYS ({','.join(PAIR_CARRY_KEYS)}) or KNOWN_CARRY_KEYS "
                    f"({','.join(KNOWN_CARRY_KEYS)})",
                )
            else:
                out[k] = v
        return out
    if isinstance(carry, (tuple, list)):
        seq = [
            _constrain_loop_carry(c, f"{path}[{i}]") if isinstance(c, (dict, tuple, list)) else c
            for i, c in enumerate(carry)
        ]
        return tuple(seq) if isinstance(carry, tuple) else seq
    return carry


class _HKProxy:
    """Proxy for `haiku` that keeps the pair row-sharded across loop iterations."""

    def __init__(self, hk_mod: Any):
        self._hk = hk_mod

    def __getattr__(self, k):
        return getattr(self._hk, k)

    def while_loop(self, cond_fun, body_fun, init_val):
        if not _model_here():
            return self._hk.while_loop(cond_fun, body_fun, init_val)
        cc = _constrain_loop_carry
        return cc(self._hk.while_loop(cond_fun, lambda x: cc(body_fun(x)), cc(init_val)))

    def fori_loop(self, lower, upper, body_fun, init_val):
        if not _model_here():
            return self._hk.fori_loop(lower, upper, body_fun, init_val)
        cc = _constrain_loop_carry
        return cc(self._hk.fori_loop(lower, upper, lambda i, x: cc(body_fun(i, x)), cc(init_val)))

    def scan(self, f, init, xs, *args, **kwargs):
        if not _model_here():
            return self._hk.scan(f, init, xs, *args, **kwargs)
        cc = _constrain_loop_carry

        def g(carry, x):
            carry, y = f(carry, x)
            return cc(carry), y

        carry, ys = self._hk.scan(g, cc(init), xs, *args, **kwargs)
        return cc(carry), ys


def _run_heads_region(
    module_self,
    heads: Dict[str, Any],
    representations: Dict[str, Any],
    batch: Dict[str, Any],
    is_training: bool,
    order: str,
):
    """Run the `AlphaFoldIteration` heads in one shard_map region on the pair row block.

    Upstream's heads loop runs inside verbatim. For `monomer` it follows alphafold-colabfold 2.3.13
    modules.py:328-368 and dl_binder_design modules.py:235-268, and for `multimer` it follows
    modules_multimer.py:356-403.
    """
    M, rmesh, axis, lv = _PLAN["modules"], _PLAN["rmesh"], _PLAN["axis"], _PLAN["lever"]
    hk = _haiku(lv)
    structure_rows, conf_rows = _PLAN["structure"] == "sharded", _PLAN["conf"] == "sharded"
    representations = dict(representations)
    n = int(representations["pair"].shape[0])
    _rows_extent(n)
    representations["pair"] = _shard.constrain(representations["pair"], rmesh)
    import jax.numpy as jnp  # noqa: PLC0415

    runs_structure = "structure_module" in heads and (
        order != "multimer" or ("entity_id" in batch and "all_atom_positions" in batch)
    )
    sm_outside = None
    # Run a replicated multimer structure module before the region, since its `zeros_like` of a
    # parameter fails inside shard_map.
    if runs_structure and order == "multimer" and not structure_rows:
        _, fold_module = heads["structure_module"]
        sm_outside = fold_module(representations, batch, is_training)
    draws_key = runs_structure and sm_outside is None
    # Keep upstream's RNG order by mirroring StructureModule.__call__'s draw (folding.py:482-483;
    # folding_multimer.py:577-578).
    heads_key = hk.next_rng_key() if draws_key else jnp.zeros((2,), jnp.uint32)
    sm_arg = sm_outside if sm_outside is not None else jnp.zeros((), jnp.float32)
    row_outputs = [name for name in PAIR_HEADS if name in heads and conf_rows]

    def pick_pair(name, pair_rows, pair_full):
        rows_ok = structure_rows if name == "structure_module" else conf_rows if name in PAIR_HEADS else True
        return pair_rows if rows_ok else pair_full

    def heads_body(reps_, batch_, key_, sm_):
        with _manual_body(key_ if draws_key else None, lv):
            _S.heads_rows, _S.heads_rows_conf = structure_rows, conf_rows
            try:
                reps = dict(reps_)
                pair_rows = reps["pair"]
                need_full = ("structure_module" in heads and not structure_rows and sm_outside is None) or (
                    any(h in heads for h in PAIR_HEADS) and not conf_rows
                )
                pair_full = _transition.rows_full(pair_rows, axis) if need_full else None
                ret: Dict[str, Any] = {}
                if order == "multimer":  # modules_multimer.py:356-403
                    structure_module_output = dict(sm_) if sm_outside is not None else None
                    if (
                        structure_module_output is None
                        and "structure_module" in heads
                        and "entity_id" in batch_
                        and "all_atom_positions" in batch_
                    ):
                        _, fold_module = heads["structure_module"]
                        reps["pair"] = pick_pair("structure_module", pair_rows, pair_full)
                        structure_module_output = fold_module(reps, batch_, is_training)
                    ret["representations"] = reps
                    for name, (head_config, module) in heads.items():
                        if name == "structure_module" and structure_module_output is not None:
                            ret[name] = structure_module_output
                            reps["structure_module"] = structure_module_output.pop("act")
                        elif name in {"predicted_lddt", "predicted_aligned_error", "experimentally_resolved"}:
                            continue
                        else:
                            reps["pair"] = pick_pair(name, pair_rows, pair_full)
                            ret[name] = module(reps, batch_, is_training)
                    if module_self.config.heads.get("predicted_lddt.weight", 0.0):
                        name = "predicted_lddt"
                        head_config, module = heads[name]
                        ret[name] = module(reps, batch_, is_training)
                    if module_self.config.heads.experimentally_resolved.weight:
                        name = "experimentally_resolved"
                        head_config, module = heads[name]
                        ret[name] = module(reps, batch_, is_training)
                    if module_self.config.heads.get("predicted_aligned_error.weight", 0.0):
                        name = "predicted_aligned_error"
                        head_config, module = heads[name]
                        reps["pair"] = pick_pair(name, pair_rows, pair_full)
                        ret[name] = module(reps, batch_, is_training)
                        ret[name]["asym_id"] = batch_["asym_id"]
                else:  # Monomer heads loop as in modules.py, with `compute_loss=False`.
                    ret["representations"] = reps
                    for name, (head_config, module) in heads.items():
                        if name in ("predicted_lddt", "predicted_aligned_error"):
                            continue
                        reps["pair"] = pick_pair(name, pair_rows, pair_full)
                        ret[name] = module(reps, batch_, is_training)
                        if "representations" in ret[name]:
                            reps.update(ret[name].pop("representations"))
                    if module_self.config.heads.get("predicted_lddt.weight", 0.0):
                        name = "predicted_lddt"
                        head_config, module = heads[name]
                        ret[name] = module(reps, batch_, is_training)
                    if "predicted_aligned_error" in module_self.config.heads and module_self.config.heads.get(
                        "predicted_aligned_error.weight", 0.0
                    ):
                        name = "predicted_aligned_error"
                        head_config, module = heads[name]
                        reps["pair"] = pick_pair(name, pair_rows, pair_full)
                        ret[name] = module(reps, batch_, is_training)
                        if _TREE["pae_asym_id"] and "asym_id" in batch_:
                            ret[name]["asym_id"] = batch_["asym_id"]
                reps["pair"] = pair_rows
                rows_out = tuple(ret[name].pop("logits") for name in row_outputs)
                return ret, reps.pop("pair"), rows_out
            finally:
                _S.heads_rows, _S.heads_rows_conf = False, False

    rows, rep = _shard.rows_spec(axis, 3, 0), _shard.replicated_spec()
    reps_in = dict(representations)
    in_specs = ({k: (rows if k == "pair" else rep) for k in reps_in}, rep, rep, rep)
    out_specs = (rep, rows, tuple(rows for _ in row_outputs))
    _PLAN["regions_built"] += 1
    ret, pair_out, rows_out = _shard.shard_map(heads_body, rmesh, in_specs, out_specs)(
        reps_in, batch, heads_key, sm_arg
    )
    ret["representations"]["pair"] = _shard.constrain(pair_out, rmesh)
    for name, logits in zip(row_outputs, rows_out):
        ret[name]["logits"] = _shard.constrain(logits, rmesh)
    return ret


def _alphafold_iteration_call(
    self,
    ensembled_batch,
    non_ensembled_batch,
    is_training,
    compute_loss=False,
    ensemble_representations=False,
    return_representations=False,
):
    """Run the monomer `AlphaFoldIteration` with its heads in a row-sharded region.

    This body follows Monomer `AlphaFoldIteration.__call__` (alphafold-colabfold 2.3.13
    modules.py:236-368 = dl_binder_design modules.py:143-268) verbatim up to the heads. Haiku init
    uses the upstream body, and `compute_loss=True` is rejected.
    """
    stock = _PLAN["stock"]["AlphaFoldIteration"]
    lv = _PLAN["lever"]
    hk = _haiku(lv)
    if not _heads_here() or hk.running_init():
        return stock(
            self,
            ensembled_batch,
            non_ensembled_batch,
            is_training,
            compute_loss=compute_loss,
            ensemble_representations=ensemble_representations,
            return_representations=return_representations,
        )
    if compute_loss:
        raise MemLeverRefused(lv, "heads region: compute_loss=True is not supported with row sharding (inference only)")
    M = _PLAN["modules"]
    F = _PLAN["library"]["folding"]
    import functools  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    num_ensemble = jnp.asarray(ensembled_batch['seq_length'].shape[0])
    if not ensemble_representations:
        assert ensembled_batch['seq_length'].shape[0] == 1

    def slice_batch(i):
        b = {k: v[i] for k, v in ensembled_batch.items()}
        b.update(non_ensembled_batch)
        return b

    evoformer_module = M.EmbeddingsAndEvoformer(self.config.embeddings_and_evoformer, self.global_config)
    batch0 = slice_batch(0)
    representations = evoformer_module(batch0, is_training)
    msa_representation = representations['msa']
    del representations['msa']
    if ensemble_representations:

        def body(x):
            """Add one element to the representations ensemble."""
            i, current_representations = x
            feats = slice_batch(i)
            representations_update = evoformer_module(feats, is_training)
            new_representations = {}
            for k in current_representations:
                new_representations[k] = current_representations[k] + representations_update[k]
            return i + 1, new_representations

        # Use `M.hk`, not `hk`, so that `_HKProxy` keeps the pair carry row-sharded.
        _, representations = M.hk.while_loop(lambda x: x[0] < num_ensemble, body, (1, representations))
        for k in representations:
            if k != 'msa':
                representations[k] /= num_ensemble.astype(representations[k].dtype)
    representations['msa'] = msa_representation
    batch = batch0
    heads = {}
    for head_name, head_config in sorted(self.config.heads.items()):
        if not head_config.weight:
            continue
        head_factory = {
            'masked_msa': M.MaskedMsaHead,
            'distogram': M.DistogramHead,
            'structure_module': functools.partial(F.StructureModule, compute_loss=compute_loss),
            'predicted_lddt': M.PredictedLDDTHead,
            'predicted_aligned_error': M.PredictedAlignedErrorHead,
            'experimentally_resolved': M.ExperimentallyResolvedHead,
        }[head_name]
        heads[head_name] = (head_config, head_factory(head_config, self.global_config))
    return _run_heads_region(self, heads, representations, batch, is_training, "monomer")


def _alphafold_iteration_multimer_call(self, batch, is_training, return_representations=False, safe_key=None):
    """Run the multimer `AlphaFoldIteration` with its heads in a row-sharded region.

    This is `modules_multimer.AlphaFoldIteration.__call__` (alphafold-colabfold 2.3.13
    modules_multimer.py:295-403) verbatim up to the heads. Haiku init uses the upstream body.
    """
    stock = _PLAN["stock"]["multimer.AlphaFoldIteration"]
    lv = _PLAN["lever"]
    hk = _haiku(lv)
    if not _heads_here() or hk.running_init():
        return stock(self, batch, is_training, return_representations=return_representations, safe_key=safe_key)
    M, M2 = _PLAN["modules"], _PLAN["multimer"]
    FM = _PLAN["library"]["folding_multimer"]
    import jax.numpy as jnp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    if is_training:
        num_ensemble = np.asarray(self.config.num_ensemble_train)
    else:
        num_ensemble = np.asarray(self.config.num_ensemble_eval)
    embedding_module = M2.EmbeddingsAndEvoformer(self.config.embeddings_and_evoformer, self.global_config)
    repr_shape = hk.eval_shape(lambda: embedding_module(batch, is_training))
    representations = {k: jnp.zeros(v.shape, v.dtype) for (k, v) in repr_shape.items()}

    def ensemble_body(x, unused_y):
        """Add into representations ensemble."""
        del unused_y
        representations, safe_key = x
        safe_key, safe_subkey = safe_key.split()
        representations_update = embedding_module(batch, is_training, safe_key=safe_subkey)
        for k in representations:
            if k not in {'msa', 'true_msa', 'bert_mask'}:
                representations[k] += representations_update[k] * (1.0 / num_ensemble).astype(representations[k].dtype)
            else:
                representations[k] = representations_update[k]
        return (representations, safe_key), None

    # Use `M2.hk`, not `hk`, so that `_HKProxy` keeps the pair carry row-sharded.
    (representations, _), _ = M2.hk.scan(ensemble_body, (representations, safe_key), None, length=num_ensemble)
    self.representations = representations
    self.batch = batch
    self.heads = {}
    for head_name, head_config in sorted(self.config.heads.items()):
        if not head_config.weight:
            continue
        head_factory = {
            'masked_msa': M.MaskedMsaHead,
            'distogram': M.DistogramHead,
            'structure_module': FM.StructureModule,
            'predicted_aligned_error': M.PredictedAlignedErrorHead,
            'predicted_lddt': M.PredictedLDDTHead,
            'experimentally_resolved': M.ExperimentallyResolvedHead,
        }[head_name]
        self.heads[head_name] = (head_config, head_factory(head_config, self.global_config))
    return _run_heads_region(self, self.heads, representations, batch, is_training, "multimer")


class _ConfidenceProxy:
    """Proxy for the `confidence` module that handles row-sharded PAE logits."""

    def __init__(self, conf_mod: Any):
        self._c = conf_mod

    def __getattr__(self, k):
        return getattr(self._c, k)

    def get_confidence_metrics(self, prediction_result, mask, rank_by="plddt", use_jnp=False, keep_pae=False):
        C = self._c
        if not (_heads_here() and use_jnp and _PLAN["conf"] == "sharded"):
            return C.get_confidence_metrics(
                prediction_result, mask, rank_by=rank_by, use_jnp=use_jnp, keep_pae=keep_pae
            )
        rmesh, axis, lv = _PLAN["rmesh"], _PLAN["axis"], _PLAN["lever"]
        rows3, rows2, rep = _shard.rows_spec(axis, 3, 0), _shard.rows_spec(axis, 2, 0), _shard.replicated_spec()
        has_pae = "predicted_aligned_error" in prediction_result
        sub = {"predicted_lddt": {"logits": prediction_result["predicted_lddt"]["logits"]}}
        specs: Dict[str, Any] = {"predicted_lddt": {"logits": rep}}
        out_specs: Dict[str, Any] = {"plddt": rep, "mean_plddt": rep, "ranking_confidence": rep}
        if has_pae:
            if keep_pae:
                # Matches confidence.py:180-181.
                prediction_result["pae_matrix_with_logits"] = prediction_result["predicted_aligned_error"]
            pae = prediction_result["predicted_aligned_error"]
            _rows_extent(int(pae["logits"].shape[0]))
            sub["predicted_aligned_error"] = {"logits": _shard.constrain(pae["logits"], rmesh), "breaks": pae["breaks"]}
            specs["predicted_aligned_error"] = {"logits": rows3, "breaks": rep}
            out_specs.update(
                {
                    "aligned_confidence_probs": rows3,
                    "predicted_aligned_error": rows2,
                    "max_predicted_aligned_error": rep,
                    "ptm": rep,
                }
            )
            if "asym_id" in pae:
                sub["predicted_aligned_error"]["asym_id"] = pae["asym_id"]
                specs["predicted_aligned_error"]["asym_id"] = rep
                out_specs["iptm"] = rep

        def body(sub_, mask_):
            with _manual_body(None, lv):
                _S.heads_rows_conf = True
                try:
                    return C.get_confidence_metrics(sub_, mask_, rank_by=rank_by, use_jnp=True, keep_pae=False)
                finally:
                    _S.heads_rows_conf = False

        _PLAN["regions_built"] += 1
        out = _shard.shard_map(body, rmesh, (specs, rep), out_specs)(sub, mask)
        if has_pae:
            out["aligned_confidence_probs"] = _shard.constrain(out["aligned_confidence_probs"], rmesh)
            out["predicted_aligned_error"] = _shard.constrain(out["predicted_aligned_error"], rmesh)
        return out


def _sharded_here() -> bool:
    return installed() and in_sharded_region()


def _evoformer_iteration_call(self, activations, masks, is_training=True, safe_key=None):
    """Run the upstream `EvoformerIteration` in a row-sharded region, unless already inside one."""
    stock = _PLAN["stock"]["EvoformerIteration"]
    if not installed() or in_manual_region():
        return stock(self, activations, masks, is_training=is_training, safe_key=safe_key)
    M, rmesh, axis = _PLAN["modules"], _PLAN["rmesh"], _PLAN["axis"]
    if safe_key is None:  # Draw the default key as upstream does, before entering the region.
        safe_key = M.prng.SafeKey(_hk_next_rng_key(M))
    msa, pair = activations["msa"], activations["pair"]
    msa_mask, pair_mask = masks["msa"], masks["pair"]
    n, d = _residue_pad(pair)  # Pad N to a multiple of P with masked zeros, and slice the outputs back to N.
    msa, msa_mask = _pad(msa, d, (1,)), _pad(msa_mask, d, (1,))
    pair, pair_mask = _pad(pair, d, (0, 1)), _pad(pair_mask, d, (0, 1))
    rows, rep = _shard.rows_spec(axis, 3, 0), _shard.replicated_spec()
    pair = _shard.constrain(pair, rmesh)

    def body(msa_b, pair_b, msa_mask_b, pair_mask_full, key_b):
        pair_mask_loc = _triatt.mask_rows(pair_mask_full, axis, int(pair_b.shape[0]))
        out = stock(
            self,
            {"msa": msa_b, "pair": pair_b},
            {"msa": msa_mask_b, "pair": pair_mask_loc},
            is_training=is_training,
            safe_key=M.prng.SafeKey(key_b),
        )
        return out["msa"], out["pair"]

    region = _region(body, rmesh, in_specs=(rep, rows, rep, rep, rep), out_specs=(rep, rows))
    msa_out, pair_out = region(msa, pair, msa_mask, pair_mask, safe_key.get())
    if d:
        _PLAN["padded_calls"] += 1
        return {"msa": msa_out[:, :n], "pair": pair_out[:n, :n]}
    return {"msa": msa_out, "pair": _shard.constrain(pair_out, rmesh)}


def _template_iteration_call(self, act, pair_mask, is_training=True, safe_key=None):
    """Run the multimer template iteration in a row-sharded region."""
    stock = _PLAN["stock"][TEMPLATE_ITERATION]
    if not installed() or in_manual_region():
        return stock(self, act, pair_mask, is_training=is_training, safe_key=safe_key)
    M, rmesh, axis = _PLAN["modules"], _PLAN["rmesh"], _PLAN["axis"]
    if safe_key is None:
        safe_key = M.prng.SafeKey(_hk_next_rng_key(M))
    n, d = _residue_pad(act)
    act, pair_mask = _pad(act, d, (0, 1)), _pad(pair_mask, d, (0, 1))
    rows, rep = _shard.rows_spec(axis, 3, 0), _shard.replicated_spec()
    act = _shard.constrain(act, rmesh)

    def body(act_b, pair_mask_full, key_b):
        pair_mask_loc = _triatt.mask_rows(pair_mask_full, axis, int(act_b.shape[0]))
        return stock(self, act_b, pair_mask_loc, is_training=is_training, safe_key=M.prng.SafeKey(key_b))

    region = _region(body, rmesh, in_specs=(rows, rep, rep), out_specs=rows)
    out = region(act, pair_mask, safe_key.get())
    if d:
        _PLAN["padded_calls"] += 1
        return out[:n, :n]
    return _shard.constrain(out, rmesh)


def _template_pair_stack_call(self, pair_act, pair_mask, is_training, safe_key=None):
    """Run the monomer `TemplatePairStack` in a row-sharded region."""
    stock = _PLAN["stock"][TEMPLATE_PAIR_STACK]
    if not installed() or in_manual_region():
        return stock(self, pair_act, pair_mask, is_training, safe_key=safe_key)
    M, rmesh, axis = _PLAN["modules"], _PLAN["rmesh"], _PLAN["axis"]
    if safe_key is None:
        safe_key = M.prng.SafeKey(_hk_next_rng_key(M))
    n, d = _residue_pad(pair_act)
    pair_act, pair_mask = _pad(pair_act, d, (0, 1)), _pad(pair_mask, d, (0, 1))
    rows, rep = _shard.rows_spec(axis, 3, 0), _shard.replicated_spec()
    pair_act = _shard.constrain(pair_act, rmesh)

    def body(act_b, pair_mask_full, key_b):
        pair_mask_loc = _triatt.mask_rows(pair_mask_full, axis, int(act_b.shape[0]))
        return stock(self, act_b, pair_mask_loc, is_training, safe_key=M.prng.SafeKey(key_b))

    region = _region(body, rmesh, in_specs=(rows, rep, rep), out_specs=rows)
    out = region(pair_act, pair_mask, safe_key.get())
    if d:
        _PLAN["padded_calls"] += 1
        out = out[:n, :n]
    if _PLAN.get("template") == "rows":
        return out if d else _shard.constrain(out, rmesh)
    # Gather the pair for upstream's pointwise attention, whose scan over the flattened N*N axis
    # would reshard every step.
    return _shard.replicate(out, rmesh)


def _residue_pad(pair_like):
    """Return (N, d), the residue count and the padding that makes it a multiple of the GPU count."""
    n = int(pair_like.shape[0])
    return n, (-n) % int(_PLAN["n_gpu"])


def _pad(x, d: int, axes):
    if not d:
        return x
    from ._lazy import jnp as _lazy_jnp  # noqa: PLC0415

    jnp = _lazy_jnp(_PLAN["lever"] or FAMILY_LEVER)
    widths = [(0, 0)] * x.ndim
    for a in axes:
        widths[a] = (0, d)
    return jnp.pad(x, widths)


def _site_norm(M, name):
    """Build a LayerNorm from upstream's `common_modules`, falling back to `hk.LayerNorm`."""
    LN = getattr(M.common_modules, "LayerNorm", None)
    if LN is None:
        import haiku as hk  # noqa: PLC0415

        LN = hk.LayerNorm
    return LN(axis=[-1], create_scale=True, create_offset=True, name=name)


def _fused_norm(M, name):
    """Build a LayerNorm for the fused TriangleMultiplication.

    Unlike `_site_norm`, this computes the variance in one pass.
    """
    return M._layer_norm(axis=-1, name=name)


def _hk_next_rng_key(M):
    import haiku as hk  # noqa: PLC0415

    return hk.next_rng_key()


def _triangle_multiplication_call(self, left_act, left_mask, is_training=True):
    """Run TriangleMultiplication on this device's row block.

    Apart from the contraction, this is upstream's code from `modules.py`
    `_fused_triangle_multiplication` or `_triangle_multiplication` / the earlier library's
    `__call__`, chosen by `config.fuse_projection_weights`.
    """
    stock = _PLAN["stock"]["TriangleMultiplication"]
    if not _sharded_here():
        return stock(self, left_act, left_mask, is_training)
    del is_training
    M, axis = _PLAN["modules"], _PLAN["axis"]
    c, gc = self.config, self.global_config
    import jax  # noqa: PLC0415

    mask = left_mask[..., None]
    if bool(getattr(c, "fuse_projection_weights", False)):
        left_act = _fused_norm(M, "left_norm_input")(left_act)
        projection = M.common_modules.Linear(2 * c.num_intermediate_channel, name="projection")
        proj_act = mask * projection(left_act)
        gate_values = M.common_modules.Linear(
            2 * c.num_intermediate_channel, name="gate", bias_init=1.0, initializer=M.utils.final_init(gc)
        )(left_act)
        proj_act *= jax.nn.sigmoid(gate_values)
        left_proj_act = proj_act[:, :, :c.num_intermediate_channel]
        right_proj_act = proj_act[:, :, c.num_intermediate_channel:]
        act = _trimul.contract(
            c.equation, left_proj_act, right_proj_act, axis, schedule=_PLAN["schedule"], lever=_PLAN["lever"]
        )
        act = _fused_norm(M, "center_norm")(act)
    else:
        act = _site_norm(M, "layer_norm_input")(left_act)
        input_act = act
        left_proj_act = mask * M.common_modules.Linear(c.num_intermediate_channel, name="left_projection")(act)
        right_proj_act = mask * M.common_modules.Linear(c.num_intermediate_channel, name="right_projection")(act)
        left_gate_values = jax.nn.sigmoid(
            M.common_modules.Linear(
                c.num_intermediate_channel, bias_init=1.0, initializer=M.utils.final_init(gc), name="left_gate"
            )(act)
        )
        right_gate_values = jax.nn.sigmoid(
            M.common_modules.Linear(
                c.num_intermediate_channel, bias_init=1.0, initializer=M.utils.final_init(gc), name="right_gate"
            )(act)
        )
        left_proj_act *= left_gate_values
        right_proj_act *= right_gate_values
        act = _trimul.contract(
            c.equation, left_proj_act, right_proj_act, axis, schedule=_PLAN["schedule"], lever=_PLAN["lever"]
        )
        act = _site_norm(M, "center_layer_norm")(act)
        left_act = input_act
    output_channel = int(left_act.shape[-1])
    act = M.common_modules.Linear(output_channel, initializer=M.utils.final_init(gc), name="output_projection")(act)
    gate_values = M.common_modules.Linear(
        output_channel, bias_init=1.0, initializer=M.utils.final_init(gc), name="gating_linear"
    )(left_act)
    act *= jax.nn.sigmoid(gate_values)
    return act


def _triangle_attention_call(self, pair_act, pair_mask, is_training=False):
    """Run TriangleAttention on this device's row block (follows modules.py:1011-1059).

    For `per_column`, the pair is transposed before and after attention.
    """
    stock = _PLAN["stock"]["TriangleAttention"]
    if not _sharded_here():
        return stock(self, pair_act, pair_mask, is_training)
    M, axis = _PLAN["modules"], _PLAN["axis"]
    import haiku as hk  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    c = self.config
    assert len(pair_act.shape) == 3 and len(pair_mask.shape) == 2 and c.orientation in ("per_row", "per_column")
    n_loc = int(pair_act.shape[0])
    if c.orientation == "per_column":
        pair_act = _triatt.enter_transposed(pair_act, axis)
        pair_mask = _triatt.mask_cols(_shard.gather(pair_mask, axis, 0), axis, n_loc)
    bias = (1e9 * (pair_mask - 1.0))[:, None, None, :]
    pair_act = _site_norm(M, "query_norm")(pair_act)
    init_factor = 1.0 / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        "feat_2d_weights",
        shape=(pair_act.shape[-1], c.num_head),
        dtype=pair_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor),
    )
    # Gathered to [H, N, N].
    nonbatched_bias = _triatt.bias_full(jnp.einsum("qkc,ch->hqk", pair_act, weights), axis, row_dim=1)
    attn_mod = M.Attention(c, self.global_config, pair_act.shape[-1])
    pair_act = M.mapping.inference_subbatch(
        attn_mod,
        self.global_config.subbatch_size,
        batched_args=[pair_act, pair_act, bias],
        nonbatched_args=[nonbatched_bias],
        low_memory=not is_training,
    )
    if c.orientation == "per_column":
        pair_act = _triatt.exit_transposed(pair_act, axis)
    return pair_act


def _outer_product_mean_call(self, act, mask, is_training=True):
    """Compute OuterProductMean for this device's output rows (follows modules.py:1604-1672)."""
    stock = _PLAN["stock"]["OuterProductMean"]
    if not _sharded_here():
        return stock(self, act, mask, is_training=is_training)
    M, axis = _PLAN["modules"], _PLAN["axis"]
    import haiku as hk  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    gc, c = self.global_config, self.config
    n_loc = _shard.local_extent(int(act.shape[1]), int(_PLAN["n_gpu"]), _PLAN["lever"])
    mask = mask[..., None]
    act = _site_norm(M, "layer_norm_input")(act)
    left_act = mask * M.common_modules.Linear(c.num_outer_channel, initializer="linear", name="left_projection")(act)
    right_act = mask * M.common_modules.Linear(c.num_outer_channel, initializer="linear", name="right_projection")(act)
    # Slice the left projection and mask to this device's residues.
    left_act, mask_left = _transition.opm_operands(left_act, mask, axis, n_loc, res_dim=1)
    init_w = (
        hk.initializers.Constant(0.0) if gc.zero_init else hk.initializers.VarianceScaling(scale=2.0, mode="fan_in")
    )
    output_w = hk.get_parameter(
        "output_w",
        shape=(c.num_outer_channel, c.num_outer_channel, self.num_output_channel),
        dtype=act.dtype,
        init=init_w,
    )
    output_b = hk.get_parameter(
        "output_b", shape=(self.num_output_channel,), dtype=act.dtype, init=hk.initializers.Constant(0.0)
    )

    def compute_chunk(left_act):
        left_act = jnp.transpose(left_act, [0, 2, 1])
        act = jnp.einsum("acb,ade->dceb", left_act, right_act)
        act = jnp.einsum("dceb,cef->dbf", act, output_w) + output_b
        return jnp.transpose(act, [1, 0, 2])

    act = M.mapping.inference_subbatch(
        compute_chunk,
        c.chunk_size,
        batched_args=[left_act],
        nonbatched_args=[],
        low_memory=True,
        input_subbatch_dim=1,
        output_subbatch_dim=0,
    )
    epsilon = 1e-3
    norm = jnp.einsum("abc,adc->bdc", mask_left, mask)  # [N/P, N, 1]
    act /= epsilon + norm
    return act


def _msa_row_attention_call(self, msa_act, msa_mask, pair_act, is_training=False):
    """Run MSARowAttentionWithPairBias, gathering the pair bias from all devices.

    Follows modules.py:830-883.
    """
    stock = _PLAN["stock"]["MSARowAttentionWithPairBias"]
    if not _sharded_here():
        return stock(self, msa_act, msa_mask, pair_act, is_training=is_training)
    M, axis = _PLAN["modules"], _PLAN["axis"]
    import haiku as hk  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    c = self.config
    assert len(msa_act.shape) == 3 and len(msa_mask.shape) == 2 and c.orientation == "per_row"
    bias = (1e9 * (msa_mask - 1.0))[:, None, None, :]
    msa_act = _site_norm(M, "query_norm")(msa_act)
    pair_act = _site_norm(M, "feat_2d_norm")(pair_act)
    init_factor = 1.0 / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        "feat_2d_weights",
        shape=(pair_act.shape[-1], c.num_head),
        dtype=msa_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor),
    )
    nonbatched_bias = _transition.pair_logits_full(jnp.einsum("qkc,ch->hqk", pair_act, weights), axis, row_dim=1)
    attn_mod = M.Attention(c, self.global_config, msa_act.shape[-1])
    msa_act = M.mapping.inference_subbatch(
        attn_mod,
        self.global_config.subbatch_size,
        batched_args=[msa_act, msa_act, bias],
        nonbatched_args=[nonbatched_bias],
        low_memory=not is_training,
    )
    return msa_act


# Row-sharded InvariantPointAttention (IPA) for the structure module.
#
# Each device computes attention for its query rows, including:
# Pair bias, as in folding.py:209-215 / :211-217; folding_multimer.py:308-310.
# Attention over the pair, as in folding.py:265 / :267; folding_multimer.py:361.
# Point distances, as in folding.py:195-201 / folding_multimer.py:285-287.
# Point-value product, as in folding.py:232-234 / folding_multimer.py:334-335.

# Upstream's folding files, which the IPA code below transcribes.
SM_PIN: Dict[str, str] = {**PIN_FILES["folding"], **PIN_FILES["folding_multimer"]}
SM_LIBRARY = ("alphafold.model.folding", "alphafold.model.folding_multimer")
SM_SITE = "InvariantPointAttention.__call__"
SM_BODIES = {
    "folding." + SM_SITE: (
        "row_local",
        (
            "folding.py:72-278 (alphafold-colabfold 2.3.13) = folding.py:74-280 (dl_binder_design cafa3853); "
            "final_act rows all_gather (moves_bytes) before output_projection"
        ),
    ),
    "folding_multimer." + SM_SITE: (
        "row_local",
        (
            "folding_multimer.py:221-371 (alphafold-colabfold 2.3.13); final_act rows all_gather (moves_bytes) "
            "before output_projection"
        ),
    ),
}
SM_REQUIRED = {
    "affine": ("common_modules", "squared_difference"),
    "rigid": ("common_modules", "geometry", "PointProjection"),
}
SM_HAZARDS = (
    "ipa_queries=my_rows(keys_values_targets=all)",
    "final_act_gathered_before_output_projection",
    "frames_sliced_by_field(no_recompute)",
)


def _install_structure(patches: Any, folding_modules: Dict[str, Any], lever: str) -> List[str]:
    """Patch each folding module's IPA to run row-sharded when the structure module is sharded.

    Return the names of the patched methods.
    """
    import inspect  # noqa: PLC0415

    sites: List[str] = []
    for label in sorted(folding_modules):
        F = folding_modules[label]
        if F is None:
            continue
        cls = getattr(F, "InvariantPointAttention", None)
        stock = _hk.stock_body(cls, "__call__")
        words = tuple(inspect.signature(stock).parameters)
        flavour = (
            words[-1] if words[:-1] == ("self", "inputs_1d", "inputs_2d", "mask") and words[-1] in SM_REQUIRED else None
        )
        sha = file_sha(F, lever)
        if sha not in PIN:
            raise MemLeverRefused(
                lever,
                f"install: {getattr(F, '__name__', F)!s} has sha256 {sha[:12]}, which is not a supported version "
                f"(expected one of: {'; '.join(sorted(SM_PIN.values()))})",
            )
        make = _ipa_call_affine if flavour == "affine" else _ipa_call_rigid
        _hk.rebind(patches, cls, "__call__", make(stock, F), lever)
        sites.append(f"{str(getattr(F, '__name__', label)).rsplit('.', 1)[-1]}.{SM_SITE}")
    return sites


def _ipa_call_affine(stock, F):
    """Wrap monomer IPA to run row-sharded when the structure module is sharded."""

    def __call__(self, inputs_1d, inputs_2d, mask, affine):
        if not heads_rows():  # noqa: F821
            return stock(self, inputs_1d, inputs_2d, mask, affine)
        return _ipa_rows_affine(self, inputs_1d, inputs_2d, mask, affine, F)

    return __call__


def _ipa_call_rigid(stock, F):
    """Wrap multimer IPA to run row-sharded when the structure module is sharded."""

    def __call__(self, inputs_1d, inputs_2d, mask, rigid):
        if not heads_rows():  # noqa: F821
            return stock(self, inputs_1d, inputs_2d, mask, rigid)
        return _ipa_rows_rigid(self, inputs_1d, inputs_2d, mask, rigid, F)

    return __call__


def _sm_rows(inputs_1d, inputs_2d):
    """Return (n_loc, start) of this device's query rows.

    Raises if `inputs_2d` is not [N/P, N, C].
    """
    lever = str(_PLAN["lever"] or FAMILY_LEVER)
    n, n_loc, P = int(inputs_1d.shape[0]), int(inputs_2d.shape[0]), int(_PLAN["n_gpu"])
    if n_loc * P != n or int(inputs_2d.shape[1]) != n:
        raise MemLeverRefused(
            lever,
            f"structure module rows: inputs_2d has shape {tuple(inputs_2d.shape)}, expected a row block of the [{n}, "
            f"{n}, c] pair with n_gpu={P}",
        )
    return n_loc, _shard.axis_index(_PLAN["axis"]) * n_loc


def _ipa_rows_affine(self, inputs_1d, inputs_2d, mask, affine, F):
    """Compute monomer IPA with queries restricted to this device's pair rows.

    Follows `folding.InvariantPointAttention.__call__` (folding.py:99-278 alphafold-colabfold
    2.3.13; :101-280 dl_binder_design cafa3853 — the same statements). Parameter names and code
    order are upstream's.

    `inputs_2d` is [N/P, N, C']. The other inputs are full length and replicated.
    """
    import haiku as hk  # noqa: PLC0415
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    common_modules, squared_difference = F.common_modules, F.squared_difference
    axis = _PLAN["axis"]
    num_residues, _ = inputs_1d.shape
    n_loc, start = _sm_rows(inputs_1d, inputs_2d)
    rows = lambda x: jax.lax.dynamic_slice_in_dim(x, start, n_loc, axis=0)  # noqa: E731
    inputs_1d_rows = rows(inputs_1d)
    mask_rows = rows(mask)
    affine_rows = affine.apply_tensor_fn(rows)

    num_head = self.config.num_head
    num_scalar_qk = self.config.num_scalar_qk
    num_point_qk = self.config.num_point_qk
    num_scalar_v = self.config.num_scalar_v
    num_point_v = self.config.num_point_v
    num_output = self.config.num_channel
    assert num_scalar_qk > 0
    assert num_point_qk > 0
    assert num_point_v > 0

    q_scalar = common_modules.Linear(num_head * num_scalar_qk, name='q_scalar')(inputs_1d_rows)
    q_scalar = jnp.reshape(q_scalar, [n_loc, num_head, num_scalar_qk])

    kv_scalar = common_modules.Linear(num_head * (num_scalar_v + num_scalar_qk), name='kv_scalar')(inputs_1d)
    kv_scalar = jnp.reshape(kv_scalar, [num_residues, num_head, num_scalar_v + num_scalar_qk])
    k_scalar, v_scalar = jnp.split(kv_scalar, [num_scalar_qk], axis=-1)

    q_point_local = common_modules.Linear(num_head * 3 * num_point_qk, name='q_point_local')(inputs_1d_rows)
    q_point_local = jnp.split(q_point_local, 3, axis=-1)
    q_point_global = affine_rows.apply_to_point(q_point_local, extra_dims=1)
    q_point = [jnp.reshape(x, [n_loc, num_head, num_point_qk]) for x in q_point_global]

    kv_point_local = common_modules.Linear(num_head * 3 * (num_point_qk + num_point_v), name='kv_point_local')(
        inputs_1d
    )
    kv_point_local = jnp.split(kv_point_local, 3, axis=-1)
    kv_point_global = affine.apply_to_point(kv_point_local, extra_dims=1)
    kv_point_global = [jnp.reshape(x, [num_residues, num_head, (num_point_qk + num_point_v)]) for x in kv_point_global]
    k_point, v_point = list(
        zip(
            *[
                jnp.split(
                    x,
                    [
                        num_point_qk,
                    ],
                    axis=-1,
                )
                for x in kv_point_global
            ]
        )
    )

    scalar_variance = max(num_scalar_qk, 1) * 1.0
    point_variance = max(num_point_qk, 1) * 9.0 / 2
    num_logit_terms = 3
    scalar_weights = np.sqrt(1.0 / (num_logit_terms * scalar_variance))
    point_weights = np.sqrt(1.0 / (num_logit_terms * point_variance))
    attention_2d_weights = np.sqrt(1.0 / (num_logit_terms))
    trainable_point_weights = jax.nn.softplus(
        hk.get_parameter(
            'trainable_point_weights', shape=[num_head], init=hk.initializers.Constant(np.log(np.exp(1.0) - 1.0))
        )
    )
    point_weights *= jnp.expand_dims(trainable_point_weights, axis=1)

    v_point = [jnp.swapaxes(x, -2, -3) for x in v_point]
    q_point = [jnp.swapaxes(x, -2, -3) for x in q_point]
    k_point = [jnp.swapaxes(x, -2, -3) for x in k_point]
    dist2 = [squared_difference(qx[:, :, None, :], kx[:, None, :, :]) for qx, kx in zip(q_point, k_point)]
    dist2 = sum(dist2)
    attn_qk_point = -0.5 * jnp.sum(point_weights[:, None, None, :] * dist2, axis=-1)

    v = jnp.swapaxes(v_scalar, -2, -3)
    q = jnp.swapaxes(scalar_weights * q_scalar, -2, -3)
    k = jnp.swapaxes(k_scalar, -2, -3)
    attn_qk_scalar = jnp.matmul(q, jnp.swapaxes(k, -2, -1))
    attn_logits = attn_qk_scalar + attn_qk_point

    attention_2d = common_modules.Linear(num_head, name='attention_2d')(inputs_2d)
    attention_2d = jnp.transpose(attention_2d, [2, 0, 1])
    attention_2d = attention_2d_weights * attention_2d
    attn_logits += attention_2d

    mask_2d = mask_rows * jnp.swapaxes(mask, -1, -2)
    attn_logits -= 1e5 * (1.0 - mask_2d)

    attn = jax.nn.softmax(attn_logits)
    result_scalar = jnp.matmul(attn, v)
    result_point_global = [jnp.sum(attn[:, :, :, None] * vx[:, None, :, :], axis=-2) for vx in v_point]
    result_scalar = jnp.swapaxes(result_scalar, -2, -3)
    result_point_global = [jnp.swapaxes(x, -2, -3) for x in result_point_global]

    output_features = []
    result_scalar = jnp.reshape(result_scalar, [n_loc, num_head * num_scalar_v])
    output_features.append(result_scalar)
    result_point_global = [jnp.reshape(r, [n_loc, num_head * num_point_v]) for r in result_point_global]
    result_point_local = affine_rows.invert_point(result_point_global, extra_dims=1)
    output_features.extend(result_point_local)
    output_features.append(
        jnp.sqrt(
            self._dist_epsilon
            + jnp.square(result_point_local[0])
            + jnp.square(result_point_local[1])
            + jnp.square(result_point_local[2])
        )
    )

    result_attention_over_2d = jnp.einsum('hij, ijc->ihc', attn, inputs_2d)
    num_out = num_head * result_attention_over_2d.shape[-1]
    output_features.append(jnp.reshape(result_attention_over_2d, [n_loc, num_out]))

    final_init = 'zeros' if self._zero_initialize_last else 'linear'
    final_act = jnp.concatenate(output_features, axis=-1)
    final_act = _shard.gather(final_act, axis, dim=0)  # Gather all rows so the output projection runs replicated.
    return common_modules.Linear(num_output, initializer=final_init, name='output_projection')(final_act)


def _ipa_rows_rigid(self, inputs_1d, inputs_2d, mask, rigid, F):
    """Compute multimer IPA with queries restricted to this device's pair rows.

    Follows `folding_multimer.InvariantPointAttention.__call__` (folding_multimer.py:255-371
    alphafold-colabfold 2.3.13).
    """
    import haiku as hk  # noqa: PLC0415
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    common_modules, geometry, PointProjection = F.common_modules, F.geometry, F.PointProjection
    axis = _PLAN["axis"]
    n_loc, start = _sm_rows(inputs_1d, inputs_2d)
    rows = lambda x: jax.lax.dynamic_slice_in_dim(x, start, n_loc, axis=0)  # noqa: E731
    inputs_1d_rows = rows(inputs_1d)
    mask_rows = rows(mask)
    rigid_rows = jax.tree_util.tree_map(rows, rigid)

    num_head = self.config.num_head
    attn_logits = 0.0

    num_point_qk = self.config.num_point_qk
    point_variance = max(num_point_qk, 1) * 9. / 2
    point_weights = np.sqrt(1.0 / point_variance)
    # Use a scalar zero, since upstream's `zeros_like` fails on a parameter inside shard_map.
    softplus = lambda x: jnp.logaddexp(x, 0.0)  # noqa: E731
    raw_point_weights = hk.get_parameter(
        'trainable_point_weights', shape=[num_head], init=hk.initializers.Constant(np.log(np.exp(1.0) - 1.0))
    )
    trainable_point_weights = softplus(raw_point_weights)
    point_weights *= trainable_point_weights
    q_point = PointProjection([num_head, num_point_qk], self.global_config, name='q_point_projection')(
        inputs_1d_rows, rigid_rows
    )
    k_point = PointProjection([num_head, num_point_qk], self.global_config, name='k_point_projection')(inputs_1d, rigid)

    dist2 = geometry.square_euclidean_distance(q_point[:, None, :, :], k_point[None, :, :, :], epsilon=0.0)
    attn_qk_point = -0.5 * jnp.sum(point_weights[:, None] * dist2, axis=-1)
    attn_logits += attn_qk_point

    num_scalar_qk = self.config.num_scalar_qk
    scalar_variance = max(num_scalar_qk, 1) * 1.
    scalar_weights = np.sqrt(1.0 / scalar_variance)
    q_scalar = common_modules.Linear([num_head, num_scalar_qk], use_bias=False, name='q_scalar_projection')(
        inputs_1d_rows
    )
    k_scalar = common_modules.Linear([num_head, num_scalar_qk], use_bias=False, name='k_scalar_projection')(inputs_1d)
    q_scalar *= scalar_weights
    attn_logits += jnp.einsum('qhc,khc->qkh', q_scalar, k_scalar)

    attention_2d = common_modules.Linear(num_head, name='attention_2d')(inputs_2d)
    attn_logits += attention_2d

    mask_2d = mask_rows * jnp.swapaxes(mask, -1, -2)
    attn_logits -= 1e5 * (1.0 - mask_2d[..., None])

    attn_logits *= np.sqrt(1.0 / 3)
    attn = jax.nn.softmax(attn_logits, axis=-2)

    num_scalar_v = self.config.num_scalar_v
    v_scalar = common_modules.Linear([num_head, num_scalar_v], use_bias=False, name='v_scalar_projection')(inputs_1d)
    result_scalar = jnp.einsum('qkh, khc->qhc', attn, v_scalar)

    num_point_v = self.config.num_point_v
    v_point = PointProjection([num_head, num_point_v], self.global_config, name='v_point_projection')(inputs_1d, rigid)
    result_point_global = jax.tree_util.tree_map(lambda x: jnp.sum(attn[..., None] * x, axis=-3), v_point[None])

    output_features = []
    num_query_residues, _ = inputs_1d_rows.shape
    flat_shape = [num_query_residues, -1]
    result_scalar = jnp.reshape(result_scalar, flat_shape)
    output_features.append(result_scalar)
    result_point_global = jax.tree_util.tree_map(lambda r: jnp.reshape(r, flat_shape), result_point_global)
    result_point_local = rigid_rows[..., None].apply_inverse_to_point(result_point_global)
    output_features.extend([result_point_local.x, result_point_local.y, result_point_local.z])
    point_norms = result_point_local.norm(self._dist_epsilon)
    output_features.append(point_norms)

    result_attention_over_2d = jnp.einsum('ijh, ijc->ihc', attn, inputs_2d)
    output_features.append(jnp.reshape(result_attention_over_2d, flat_shape))

    final_init = 'zeros' if self._zero_initialize_last else 'linear'
    final_act = jnp.concatenate(output_features, axis=-1)
    final_act = _shard.gather(final_act, axis, dim=0)
    return common_modules.Linear(self.config.num_channel, initializer=final_init, name='output_projection')(final_act)
