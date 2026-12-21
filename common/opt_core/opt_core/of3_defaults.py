# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Restore OpenFold3's inference defaults in partially specified MSA and template configs.

In `exact` mode, only warn.
"""

import functools
import sys

from . import autoload

DEFAULTS = (
    ("msa", "subsample_main", False, "subsamples each MSA to a random depth"),
    ("template", "take_top_k", True, "samples templates at random"),
)


def keeping(init, tag: str, mend: bool):
    @functools.wraps(init)
    def made(runner, experiment_config, *args, **keywords):
        for section, key, usual, effect in DEFAULTS:
            if (
                key not in (settings := getattr(experiment_config.dataset_config_kwargs, section)).model_fields_set
                and getattr(settings, key) != usual
            ):
                fault = (
                    f"if any key is set under dataset_config_kwargs.{section}, the original OpenFold3 uses "
                    f"training defaults and {effect}."
                )
                if mend:
                    setattr(settings, key, usual)
                said = (
                    f"NOTE {fault} This mode does not, unless you set {key}."
                    if mend
                    else (
                        f"WARNING {fault} This mode does the same. To prevent this, add '{key}: "
                        f"{usual}' under that section."
                    )
                )
                print(f"[{tag}] {said}", file=sys.stderr, flush=True)
        init(runner, experiment_config, *args, **keywords)

    return made


def install(tag: str, mend: bool) -> None:
    wrap = functools.partial(keeping, tag=tag, mend=mend)
    autoload.patch_attr_at_import(
        "openfold3.entry_points.experiment_runner",
        "InferenceExperimentRunner.__init__",
        wrap,
        tag=tag,
        name="of3_defaults",
    )
