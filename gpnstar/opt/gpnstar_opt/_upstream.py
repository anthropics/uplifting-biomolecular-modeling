# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect edits to gpn and mismatched MSAs, and fix gpn output shapes."""

import contextlib
import functools
import hashlib
import importlib.util
import inspect
import itertools
import pathlib
import types

from .report import warning

# SHA-256 of gpn/star/model.py at the pinned commit.
MODEL_SHA256 = "8bb8bc7d3657fb3952d19adfff9bd9992b8f09071e30f7013bafbb6f2ba9c091"


@functools.cache
def model_edited() -> bool:
    try:
        return (
            hashlib.sha256(pathlib.Path(importlib.util.find_spec("gpn.star.model").origin).read_bytes()).hexdigest()
            != MODEL_SHA256
        )
    except (AttributeError, OSError, TypeError, ValueError):
        return True


def replaced(*functions) -> bool:
    return any(
        type(function.__func__ if inspect.ismethod(function) else function) is not types.FunctionType
        or not getattr(function, "__globals__", {})
        .get("__name__", "")
        .startswith(("gpn.", "torch.", "transformers.", "gpnstar_opt."))
        or (hasattr(function, "__wrapped__") and replaced(function.__wrapped__))
        for function in functions
    )


def warn_of_missing_data(stock):
    warned = False

    def get_msa(self, chrom, start, end, **kwargs):
        nonlocal warned
        msa = stock(self, chrom, start, end, **kwargs)
        # zarr fills missing chunks with zero bytes.
        if not warned and getattr(msa, "dtype", None) == "S1" and bytes(self.n_species) in msa.tobytes():
            warned = True
            warning(
                f"the alignment is missing data in the window {chrom}:{start + 1}-{end}. As in the original, missing "
                "data is read as gaps, so results for such windows may be wrong. Extract the full alignment again. "
                "The example alignment covers only the example variants."
            )
        return msa

    return get_msa


def _count_species(inference) -> None:
    with contextlib.suppress(AttributeError, TypeError):  # Custom readers or models may lack these attributes.
        given, wanted = (
            [msa.n_species for msa in inference.genome_msa_list],
            len(inference.model.model.base_model.phylo_info.clade_labels),
        )
        if wanted not in itertools.accumulate(given):
            warning(
                f"--msa-path contains {' + '.join(map(str, given))} species, but this model has {wanted}. As in the "
                "original, the wrong species may be read, so results may be wrong. Use a directory that contains "
                "only this model's alignment (whole or in parts)."
            )


def one_row_each(stock):
    """Wrap `execute_inference` so outputs have one row per input.

    Otherwise one-row batches or the species axis in embeddings can make the command fail.
    """
    from gpn import inference as upstream
    from torch.nn.modules import module as every

    def execute_inference(dataset, inference, training_arguments, *args, **kwargs):
        _count_species(inference)
        run = functools.partial(stock, dataset, inference, training_arguments, *args, **kwargs)
        steps = (
            stock,
            upstream.run_inference,
            upstream.InferenceRunner.predict,
            upstream.Trainer.predict,
            upstream.Trainer.prediction_step,
            inference.tokenize_function,
            inference.model.forward,
            inference.postprocess,
        )
        hooked = inference.model._forward_hooks or every._global_forward_hooks
        # User code may expect upstream's output shapes.
        if hooked or replaced(*steps) or type(inference.model).__module__ != "gpn.star.inference":
            return run()
        if hasattr(inference.model, "center_window_size") and training_arguments.eval_batch_size > 1:
            windows = dataset.select_columns(["start", "end"]).to_pandas()
            # Let the command fail, since mixed-length batches can turn non-target species into gaps.
            if (windows["end"].astype(int) - windows["start"].astype(int)).nunique() > 1:
                warning(
                    "the input windows differ in length, so this command will fail, as it does in the original. Use "
                    "windows of equal length, or use one GPU with --per-device-eval-batch-size 1."
                )
                return run()
        with inference.model.register_forward_hook(lambda _, args, out: (out.squeeze(1) if out.dim() == 3 else out,)):
            return run()

    return execute_inference
