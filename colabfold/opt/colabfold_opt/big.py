"""Row sharding of the AlphaFold pair representation over GPUs for the `big` mode.

Inputs are padded so the residue count divides by the GPU count.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional

from opt_core.mem import MemLeverRefused
from opt_core.mem import ngpu as _ngpu
from opt_core.mem.rowpair_jax import evidence as _evidence

from . import edits, modes as _modes, report as _report

NAME = _modes.TP_LEVER
STRATEGY = "F7.tensor_parallel"
MODULES = "alphafold.model.modules"
MULTIMER = "alphafold.model.modules_multimer"
BATCH = "colabfold.batch"
MODEL = "alphafold.model.model"
RECIPE_WORDS = {"heads": "sharded", "conf": "sharded", "sites": ("trunk", "model", "heads")}
# Axes of each multimer feature for `make_fixed_size`: "N" = residues, "S" = MSA rows, "T" = templates.
MULTIMER_FEATURES = {
    "aatype": ("N",),
    "residue_index": ("N",),
    "seq_mask": ("N",),
    "asym_id": ("N",),
    "sym_id": ("N",),
    "entity_id": ("N",),
    "entity_mask": ("N",),
    "deletion_mean": ("N",),
    "all_atom_mask": ("N", None),
    "all_atom_positions": ("N", None, None),
    "msa": ("S", "N"),
    "deletion_matrix": ("S", "N"),
    "msa_mask": ("S", "N"),
    "bert_mask": ("S", "N"),
    "cluster_bias_mask": ("S",),
    "template_aatype": ("T", "N"),
    "template_all_atom_mask": ("T", "N", None),
    "template_all_atom_positions": ("T", "N", None, None),
    "seq_length": (),
    "num_alignments": (),
    "num_templates": (),
    "assembly_num_chains": (),
    "resolution": (),
    "mem_peak": (),
    "queue_size": (),
}
# Residue axes of each multimer output, cut back from the padded length to N.
MULTIMER_OUTPUTS = {
    ("distogram", "logits"): (0, 1),
    ("distogram", "bin_edges"): (),
    ("experimentally_resolved", "logits"): (0,),
    ("masked_msa", "logits"): (1,),
    ("predicted_lddt", "logits"): (0,),
    ("predicted_aligned_error",): (0, 1),
    ("predicted_aligned_error", "logits"): (0, 1),
    ("predicted_aligned_error", "breaks"): (),
    ("predicted_aligned_error", "asym_id"): (0,),
    ("pae_matrix_with_logits", "logits"): (0, 1),
    ("pae_matrix_with_logits", "breaks"): (),
    ("pae_matrix_with_logits", "asym_id"): (0,),
    ("aligned_confidence_probs",): (0, 1),
    ("plddt",): (0,),
    ("structure_module", "final_atom_positions"): (0,),
    ("structure_module", "final_atom_mask"): (0,),
    ("prev", "prev_pos"): (0,),
    ("prev", "prev_msa_first_row"): (0,),
    ("prev", "prev_pair"): (0, 1),
    ("representations", "pair"): (0, 1),
    ("representations", "single"): (0,),
    ("representations", "msa"): (1,),
    ("representations", "msa_first_row"): (0,),
    ("representations", "structure_module"): (0,),
}

_STATE: Dict[str, Any] = {
    "enabled": False,
    "n_gpu": 1,
    "sharding": "none",
    "rmesh": None,
    "patches": None,
    "pad_multiple": 1,
    "pad_events": [],
    "sites": "none",
    "reason": None,
}


def gate(mode: str, n_gpu: int, visible: Optional[int]) -> Optional[str]:
    """Return an error message if `n_gpu` GPUs can't be used in `mode`, else None."""
    try:
        p = _ngpu.check_n_gpu(n_gpu)
        _ngpu.refuse_unless_big(p, mode)
        if p not in _modes.N_GPU_SUPPORTED:
            return f"--n_gpu {p} is not supported (choose from {', '.join(str(x) for x in _modes.N_GPU_SUPPORTED)})"
        if p > 1 and visible is not None:
            _ngpu.refuse_unless_visible(p, int(visible))
    except MemLeverRefused as e:
        return e.reason
    except ValueError as e:
        return f"invalid number of GPUs: {e}"
    return None


def active_fields(n_gpu: int) -> List:
    return list(_evidence.active_fields(int(n_gpu)))


def apply(
    n_gpu: int, modules: Any = None, multimer: Any = None, batch: Any = None, model: Any = None
) -> Dict[str, Any]:
    """Enable row sharding and input padding if `n_gpu` is greater than 1."""
    import importlib

    p = _ngpu.check_n_gpu(n_gpu)
    fields = dict(active_fields(p))
    _STATE.update(n_gpu=p, sharding=fields.get("sharding", "none"))
    if p == 1:
        _STATE.update(enabled=False, reason="n_gpu=1")
        return state_public()
    from opt_core.mem.rowpair_jax import mesh as _mesh  # noqa: PLC0415
    from . import device_resident as _dr  # noqa: PLC0415
    from opt_core.mem.rowpair_jax import alphafold as _recipe  # noqa: PLC0415

    rmesh = _mesh.build(p, lever=NAME, platform="gpu")  # This raises if JAX has fallen back to the CPU.
    M = modules if modules is not None else importlib.import_module(MODULES)
    MM = multimer if multimer is not None else importlib.import_module(MULTIMER)
    if not hasattr(_recipe, "jit_sharded"):
        raise MemLeverRefused(
            NAME, "the installed opt_core is too old to use more than one GPU. Run: bash run.sh install"
        )
    RM = model if model is not None else getattr(importlib.import_module(MODEL), "RunModel")
    _refuse_edits(RM)  # Check for edited modules before the sharded layers replace them.
    patches = _recipe.install(rmesh, M, MM, lever=NAME, **RECIPE_WORDS)
    try:
        _dr.set_mesh(rmesh)
        B = batch if batch is not None else importlib.import_module(BATCH)
        patches.replace(B, "predict_structure", _with_templates_line(getattr(B, "predict_structure")))
        patches.replace(M, "apply_dropout", _dropout_by_rows(M.apply_dropout, rmesh))
        patches.replace(RM, "predict", _pad_predict(getattr(RM, "predict"), p))
    except Exception:
        _recipe.uninstall()
        _dr.set_mesh(None)
        raise
    _STATE.update(
        enabled=True, rmesh=rmesh, patches=patches, pad_multiple=p, sites=_recipe.describe()["sites"], reason=None
    )
    return state_public()


def state_public() -> Dict[str, Any]:
    return dict(_STATE)


def _with_templates_line(predict_structure):
    from .report import emit

    def announced(*args, **kwargs):
        feat = kwargs.get("feature_dict", args[2] if len(args) > 2 else None)
        if isinstance(feat, dict):
            emit(templates_line(kwargs.get("prefix", args[0] if args else "?"), feat))
        return predict_structure(*args, **kwargs)

    announced.__wrapped__ = predict_structure
    return announced


def _dropout_by_rows(stock, rmesh):
    """Wrap upstream's apply_dropout to draw the full pair mask and keep local rows.

    All GPUs share one PRNG key, so drawing only local rows would give each GPU the same mask.
    """
    import jax.numpy as jnp
    from opt_core.mem.rowpair_jax import alphafold as _recipe, shard as _shard

    def apply_dropout(*, tensor, **how):
        if not (
            how["is_training"]
            and how["rate"]
            and how.get("broadcast_dim") == 1
            and _recipe.in_sharded_region()
            and len(tensor) * rmesh.n_gpu == tensor.shape[1]
        ):
            return stock(tensor=tensor, **how)
        keep = stock(tensor=jnp.ones((tensor.shape[1], 1, tensor.shape[2])), **how) > 0
        return _shard.local_block(keep, rmesh.axis, len(tensor)) * tensor / (1.0 - how["rate"])

    return apply_dropout


def _refuse(why: str) -> None:
    _report.emit(
        _report.NOT_ACTIVE_FMT.format(
            prefix=_report.PREFIX,
            reason=(
                f"{why}, so the result on multiple GPUs could differ from the original ColabFold's. Use "
                "one GPU, in a new process"
            ),
        )
    )
    sys.exit(_report.EXIT_NOT_ACTIVE)


def edit_in_the_way(runner_class=None) -> Optional[str]:
    """Return the edit that sharding could ignore or get wrong, if there is one."""
    if runner_class and edits.own_loop(runner_class):
        return "your own RunModel.predict would get padded features"
    for name in (
        "model.modules", "model.modules_multimer", "model.common_modules", "model.mapping", "model.layer_stack",
        "common.confidence", "model.folding", "model.folding_multimer",
    ):
        if edits._edited(module := f"alphafold.{name}"):
            return f"{module} was changed"
    return "code that AlphaFold's layers call was changed" if edits._edited_beneath() else None


def _refuse_edits(runner_class=None) -> None:
    if why := edit_in_the_way(runner_class):
        _refuse(why)


def _pad_predict(predict, p: int):
    from opt_core.mem.rowpair_jax import shard as _shard
    from .report import EXIT_NOT_ACTIVE, NOT_ACTIVE_FMT, PREFIX, emit

    def padded_predict(self, feat, *args, **kwargs):
        _refuse_edits()
        if (
            "seq_mask" in feat
            and not feat["seq_mask"].all()
            and edits.half_masked(feat, MULTIMER_FEATURES if self.multimer_mode else monomer_features(self.config))
        ):
            _refuse("some residues are masked in seq_mask but not in every MSA row and template")
        n = int(feat["aatype"].shape[-1])
        n_pad = _shard.next_multiple(n, p)
        if n_pad == n:
            return predict(self, feat, *args, **kwargs)
        pad = (
            lambda: pad_multimer_features(feat, n_pad)
            if self.multimer_mode
            else _pad_residues(feat, monomer_features(self.config), n_pad)
        )
        try:
            feat_p = pad()
        except MemLeverRefused as e:
            emit(NOT_ACTIVE_FMT.format(prefix=PREFIX, reason=e.reason))
            sys.exit(EXIT_NOT_ACTIVE)
        _STATE["pad_events"].append(
            {"route": "multimer" if self.multimer_mode else "monomer", "seq_len": n, "pad_len": n_pad}
        )

        def cut(result):
            try:
                return unpad_multimer_outputs(result, n, n_pad)
            except MemLeverRefused as e:
                emit(NOT_ACTIVE_FMT.format(prefix=PREFIX, reason=e.reason))
                sys.exit(EXIT_NOT_ACTIVE)

        def on_pass(result, recycles):
            cb(cut(result), recycles)
            if edits._foreign(cb):  # The callback may have edited the features.
                feat_p.update(pad())

        cb = args[2] if len(args) > 2 else kwargs.get("callback")
        if cb is not None:
            kwargs["callback"] = on_pass
            kwargs["callback"]._colabfold_opt_callback = cb
        result, recycles = predict(self, feat_p, *args[:2], **kwargs)
        return cut(result), recycles

    padded_predict.__wrapped__ = predict
    return padded_predict


def monomer_features(config) -> Dict[str, Any]:
    """Return the axes of each monomer feature, with "N" for residues.

    The first axis is for recycling and ensembling, except in `all_atom_positions`.
    """
    from alphafold.model.tf.shape_placeholders import NUM_RES

    axes = {
        name: [None, *("N" if axis == NUM_RES else axis for axis in each)]
        for name, each in config.data.eval.feat.items()
    }
    return {**axes, "all_atom_positions": MULTIMER_FEATURES["all_atom_positions"]}


def check_residues(feat: Dict[str, Any], axes: Dict[str, Any]) -> bool:
    """Return whether every residue axis matches the input length.

    Raise on a mismatched initial guess, which padding would hide.
    """
    n = feat["aatype"].shape[-1]
    wrong = {
        name: size
        for name, x in feat.items()
        for axis, size in zip(axes.get(name, ()), x.shape)
        if axis == "N" and size != n
    }
    if "all_atom_positions" in wrong:
        raise ValueError(
            f"the initial guess has {wrong['all_atom_positions']} residues, but must have as many as the input: {n}"
        )
    return not wrong


def _pad_residues(feat: Dict[str, Any], axes: Dict[str, Any], n_pad: int) -> Dict[str, Any]:
    from colabfold.alphafold.msa import NUM_RES, make_fixed_size

    check_residues(feat, axes)
    schema = {name: [NUM_RES if axis == "N" else None for axis in each] for name, each in axes.items()}
    return make_fixed_size(dict(feat), schema, msa_cluster_size=0, extra_msa_size=0, num_res=int(n_pad))


def pad_multimer_features(feat: Dict[str, Any], n_pad: int) -> Dict[str, Any]:
    """Return a copy of the multimer features with residue axes zero-padded to `n_pad`."""
    unknown = sorted(k for k in feat if k not in MULTIMER_FEATURES and k != "extra_cluster_assignment")
    if unknown:
        raise MemLeverRefused(
            NAME,
            f"cannot pad unknown input feature(s) {', '.join(unknown)} for multiple GPUs. Remove them, or use one GPU",
        )
    bad = sorted(
        f"{k}{tuple(getattr(v, 'shape', ()))}"
        for k, v in feat.items()
        if k in MULTIMER_FEATURES and len(getattr(v, "shape", ())) != len(MULTIMER_FEATURES[k])
    )
    if bad:
        raise MemLeverRefused(NAME, f"cannot pad input feature(s) {', '.join(bad)}: unexpected number of dimensions")
    return _pad_residues(feat, MULTIMER_FEATURES, n_pad)


def unpad_multimer_outputs(result: Any, n: int, n_pad: int, _path: tuple = ()) -> Any:
    """Cut the residue axes of a multimer output tree back to `n`, in place."""
    if isinstance(result, dict):
        for k in list(result.keys()):
            result[k] = unpad_multimer_outputs(result[k], n, n_pad, _path + (k,))
        return result
    shape = getattr(result, "shape", None)
    if shape is None or len(shape) == 0:
        return result
    axes = MULTIMER_OUTPUTS.get(_path)
    if axes is None:
        raise MemLeverRefused(
            NAME, f"cannot remove the padding from unknown output {'/'.join(_path)} with shape {tuple(shape)}"
        )
    index = [slice(None)] * len(shape)
    for ax in axes:
        if ax >= len(shape) or int(shape[ax]) not in (int(n), int(n_pad)):
            raise MemLeverRefused(
                NAME,
                f"output {'/'.join(_path)} has unexpected shape {tuple(shape)}: axis {ax} should have length "
                f"{n}, or {n_pad} with padding",
            )
        if int(shape[ax]) == int(n_pad):
            index[ax] = slice(0, int(n))
    return result[tuple(index)] if any(s != slice(None) for s in index) else result


def pad_routes() -> str:
    """Return pad event counts as `monomer:<a>,multimer:<b>`."""
    ev = _STATE["pad_events"]
    return ",".join(f"{r}:{sum(1 for e in ev if e.get('route') == r)}" for r in ("monomer", "multimer"))


TEMPLATE_MASK_KEYS = ("template_all_atom_mask", "template_all_atom_masks")
TEMPLATES_FMT = "{prefix} TEMPLATES job={job} real={real}/{slots} form={form}"


def template_census(feat: Dict[str, Any]) -> tuple:
    """Return `(real, slots)`: templates with any atom present, and total template slots."""
    import numpy as np  # noqa: PLC0415

    mask = next((feat[k] for k in TEMPLATE_MASK_KEYS if k in feat), None)
    if mask is None or len(getattr(mask, "shape", ())) < 3:
        return (0, 0)
    m = np.asarray(mask)
    m = m.reshape((-1,) + m.shape[-3:])[0]  # [T, N, atoms]
    return (int(np.count_nonzero(m.reshape(m.shape[0], -1).any(axis=1))), int(m.shape[0]))


def templates_line(job: Any, feat: Dict[str, Any]) -> str:
    from opt_core.mem.rowpair_jax import alphafold as _recipe  # noqa: PLC0415
    from .report import PREFIX, slug  # noqa: PLC0415

    real, slots = template_census(feat)
    state = _recipe.describe().get("template") if _STATE["patches"] is not None else None
    return TEMPLATES_FMT.format(
        prefix=PREFIX,
        job=slug(str(job)),
        real=real,
        slots=slots,
        form="row_born" if state == "rows" else str(state or "none"),
    )


def exit_evidence() -> Dict[str, Any]:
    """Return the fields reported at exit for row sharding."""
    kit = sys.modules.get(_modes.KIT_MODULE)
    kst = getattr(kit, "_STATE", None) if kit is not None else None
    kernel_on = isinstance(kst, dict) and bool(kst.get("enabled"))
    ev: Dict[str, Any] = {
        "pad_multiple": _STATE["pad_multiple"],
        "pad_events": len(_STATE["pad_events"]),
        "pad_routes": pad_routes(),
    }
    if _STATE["patches"] is not None:
        from opt_core.mem.rowpair_jax import alphafold as _recipe  # noqa: PLC0415

        ev.update(_recipe.describe())
    ev.update(
        kernel=_modes.KIT_PACKAGE if kernel_on else "jnp",
        kernel_reason="lever_applied" if kernel_on else "kernel_lever_not_applied",
    )
    return ev


def exit_line() -> str:
    """Format the exit log line for row sharding."""
    from .report import TAG  # noqa: PLC0415

    rmesh = _STATE["rmesh"]
    if _STATE["enabled"] and rmesh is not None:
        return _evidence.line(
            TAG,
            "on",
            int(_STATE["n_gpu"]),
            lever=NAME,
            strategy=STRATEGY,
            rmesh=rmesh,
            peaks=_peaks(rmesh),
            **exit_evidence(),
        )
    if int(_STATE["n_gpu"]) == 1 and _STATE["reason"] in (None, "n_gpu=1"):
        return _evidence.line(
            TAG,
            "off",
            1,
            lever=NAME,
            strategy=STRATEGY,
            reason="n_gpu=1",
            peaks=_peaks(None),
            pad_multiple=1,
            pad_events=len(_STATE["pad_events"]),
            pad_routes=pad_routes(),
        )
    return _evidence.line(
        TAG,
        "skipped",
        int(_STATE["n_gpu"]),
        lever=NAME,
        strategy=STRATEGY,
        reason=_STATE["reason"] or "activation_refused",
    )


def _peaks(rmesh):
    try:
        if rmesh is not None:
            return _evidence.device_peaks(rmesh)
        import jax  # noqa: PLC0415

        return _evidence.device_peaks(list(jax.local_devices())[:1])
    except Exception:  # noqa: BLE001
        return None


def state() -> Optional[Dict[str, Any]]:
    """Return this module's state, or None if `apply` has not run."""
    if _STATE["reason"] is None and not _STATE["enabled"]:
        return None
    st = state_public()
    st["calls"] = None
    if _STATE["patches"] is not None:
        try:
            from opt_core.mem.rowpair_jax import alphafold as _recipe  # noqa: PLC0415

            built = _recipe.describe().get("regions_built")
            st["calls"] = (
                len(built)
                if isinstance(built, (list, tuple, set, dict))
                else (int(built) if built is not None else None)
            )
        except Exception:  # noqa: BLE001
            st["calls"] = None
    return st


def reset_for_tests() -> None:
    p = _STATE.get("patches")
    if p is not None:
        try:
            from opt_core.mem.rowpair_jax import alphafold as _recipe  # noqa: PLC0415

            _recipe.uninstall()
        except Exception:  # noqa: BLE001
            pass
    dr = sys.modules.get(_modes.HOST_LEVER_MODULE)
    if dr is not None and hasattr(dr, "set_mesh"):
        dr.set_mesh(None)
    _STATE.update(
        enabled=False,
        n_gpu=1,
        sharding="none",
        rmesh=None,
        patches=None,
        pad_multiple=1,
        pad_events=[],
        sites="none",
        reason=None,
    )
