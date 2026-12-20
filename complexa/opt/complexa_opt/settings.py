"""Read generation-run settings from the Hydra overrides passed to upstream."""

from __future__ import annotations

import contextlib
import functools
import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

NSAMPLES_KEY = "generation.dataloader.dataset.nres.nsamples"  # Samples per run. Default from binder_generate.yaml:26.
NREPEAT_KEY = "generation.dataloader.dataset.nrepeat_per_sample"  # Default as in binder_generate.yaml:28.
BATCH_KEY = "generation.dataloader.batch_size"  # Designs per network call. Default from binder_generate.yaml:19.
SEED_KEY = "seed"  # Default from search_binder_local_pipeline.yaml:30.
TASK_KEY = "generation.task_name"  # Entry name in upstream's target dictionary.
RUN_NAME_KEY = "run_name"  # Suffix of upstream's output directory. Default from search_binder_local_pipeline.yaml:21.
SHIPPED_NSAMPLES = 4
SHIPPED_NREPEAT = 1
SHIPPED_BATCH = 16
SHIPPED_SEED = 5  # Default as in search_binder_local_pipeline.yaml:30.
SHIPPED_RUN_NAME = "search_binder_local"
# Default search from binder_generate.yaml:48, scored by upstream's structure-prediction reward.
SHIPPED_SEARCH = "best-of-n"

# Upstream's defaults, listed for reference. `file` is relative to stock/src.
SHIPPED = (
    {
        "key": "generation.args.nsteps",
        "value": "400",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "nsteps: 400",
    },
    {
        "key": "generation.args.self_cond",
        "value": "True",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "self_cond: True",
    },
    {
        "key": "generation.args.guidance_w",
        "value": "1.0",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "guidance_w: 1.0",
    },
    {
        "key": "generation.args.ag_ratio",
        "value": "0.0",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "ag_ratio: 0.0",
    },
    {
        "key": "generation.model.bb_ca.schedule",
        "value": "mode log, p 2.0",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "mode: log",
    },
    {
        "key": "generation.model.bb_ca.gt",
        "value": "mode 1/t, p 1.0",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "mode: 1/t",
    },
    {
        "key": "generation.model.local_latents.schedule",
        "value": "mode power, p 2.0",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "mode: power",
    },
    {
        "key": "generation.model.local_latents.gt",
        "value": "mode tan, p 1.0",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "mode: tan",
    },
    {
        "key": "generation.model.*.simulation_step_params.sampling_mode",
        "value": "sc",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "sampling_mode: sc",
    },
    {
        "key": "generation.model.*.simulation_step_params.sc_scale_noise",
        "value": "0.1",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "sc_scale_noise: 0.1",
    },
    {
        "key": "generation.model.*.simulation_step_params.t_lim_ode",
        "value": "0.98",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "t_lim_ode: 0.98",
    },
    {
        "key": "generation.model.*.simulation_step_params.t_lim_ode_below",
        "value": "0.02",
        "file": "configs/pipeline/model_sampling.yaml",
        "line": "t_lim_ode_below: 0.02",
    },
    {
        "key": BATCH_KEY,
        "value": str(SHIPPED_BATCH),
        "file": "configs/pipeline/binder/binder_generate.yaml",
        "line": "batch_size: 16",
    },
    {
        "key": NSAMPLES_KEY,
        "value": str(SHIPPED_NSAMPLES),
        "file": "configs/pipeline/binder/binder_generate.yaml",
        "line": "nsamples: 4",
    },
    {
        "key": NREPEAT_KEY,
        "value": str(SHIPPED_NREPEAT),
        "file": "configs/pipeline/binder/binder_generate.yaml",
        "line": "nrepeat_per_sample: 1",
    },
    {
        "key": SEED_KEY,
        "value": str(SHIPPED_SEED),
        "file": "configs/search_binder_local_pipeline.yaml",
        "line": "seed: 5",
    },
    {
        "key": RUN_NAME_KEY,
        "value": SHIPPED_RUN_NAME,
        "file": "configs/search_binder_local_pipeline.yaml",
        "line": "run_name: search_binder_local",
    },
    {
        "key": "generation.search.algorithm",
        "value": SHIPPED_SEARCH,
        "file": "configs/pipeline/binder/binder_generate.yaml",
        "line": "algorithm: best-of-n",
    },
    {
        "key": "generation.reward_model",
        "value": "upstream's composite structure-prediction reward (af_params_dir: ${oc.env:AF2_DIR})",
        "file": "configs/pipeline/binder/binder_generate.yaml",
        "line": "af_params_dir: ${oc.env:AF2_DIR}",
    },
    {
        "key": "ckpt_name",
        "value": "complexa.ckpt",
        "file": "configs/search_binder_local_pipeline.yaml",
        "line": "ckpt_name: complexa.ckpt",
    },
)

OVERRIDE_RE = re.compile(r"^(?P<prefix>\+\+|\+|~)?(?P<key>[A-Za-z_][A-Za-z0-9_./@]*)(?:=(?P<value>.*))?$", re.S)
INT_KEYS = (NSAMPLES_KEY, NREPEAT_KEY, BATCH_KEY, SEED_KEY)


def last_value(tokens: Sequence[str], key: str) -> Optional[str]:
    """Return the value of the last override of `key`, or None if unset or deleted."""
    found = None
    for t in tokens:
        m = OVERRIDE_RE.match(str(t))
        if not m or m.group("key") != key:
            continue
        found = None if m.group("prefix") == "~" else m.group("value")
    return found


def _int(text: Optional[str]) -> Optional[int]:
    try:
        return int(str(text).strip()) if text is not None else None
    except ValueError:
        return None


def values_of(tokens: Sequence[str]) -> Dict[str, object]:
    """Return the counts and seed a run will use, with upstream defaults for unset keys."""
    raw = {k: last_value(tokens, k) for k in INT_KEYS}
    given = {k: raw[k] is not None for k in INT_KEYS}
    nsamples = _int(raw[NSAMPLES_KEY]) if given[NSAMPLES_KEY] else SHIPPED_NSAMPLES
    nrepeat = _int(raw[NREPEAT_KEY]) if given[NREPEAT_KEY] else SHIPPED_NREPEAT
    counted = nsamples is not None and nrepeat is not None
    batch = _int(raw[BATCH_KEY]) if given[BATCH_KEY] else SHIPPED_BATCH
    seed = _int(raw[SEED_KEY]) if given[SEED_KEY] else SHIPPED_SEED
    return {
        "designs": (nsamples * nrepeat) if counted else None,
        "nsamples": nsamples if nsamples is not None else raw[NSAMPLES_KEY],
        "nrepeat": nrepeat if nrepeat is not None else raw[NREPEAT_KEY],
        "counted": counted,
        "batch": batch if batch is not None else raw[BATCH_KEY],
        "batch_given": given[BATCH_KEY],
        "seed": seed if seed is not None else raw[SEED_KEY],
        "seed_given": given[SEED_KEY],
    }


def jobs_of(tokens: Sequence[str], config_path: str) -> Tuple[int, Optional[int]]:
    """Return (n_jobs, job_id), using the first ++gen_njobs token as upstream's launcher does."""
    line, config = " ".join(map(str, tokens)), Path(config_path)
    jobs = re.findall(r"\+\+gen_njobs=(\d+)", line) + re.findall(
        r"(?m)^gen_njobs: *(\d+)", config.read_text("utf-8") if config.is_file() else ""
    )
    named = [None, *re.findall(r"--job-id[= ](\d+)", line)][-1]
    return next(filter(None, map(int, jobs)), 1), _int(last_value(tokens, "job_id") or named)


def designs_of(values: Dict[str, object], jobs: int, job: Optional[int]) -> Optional[int]:
    """Return the design count for `job`, or the total if `job` is None."""
    if job is None or not values["designs"]:
        return values["designs"]
    shared = values["nsamples"] if values["nrepeat"] == 1 else values["nrepeat"]
    each = -(-shared // jobs)
    return values["designs"] // shared * max(min(each, shared - each * job), 0)


def composed(config_path: str, item: Optional[str] = None, overrides: Sequence[str] = ()):
    """Return upstream's config for the target `item` and these overrides, or None on failure."""
    with contextlib.suppress(Exception):
        import hydra

        tokens = [f"++{TASK_KEY}={item}"] * bool(item) + list(filter(OVERRIDE_RE.match, overrides))
        with hydra.initialize_config_dir(str(Path(config_path).parent), version_base=None):
            return hydra.compose(Path(config_path).stem, tokens)
    return None


def configured(config) -> list:
    """Return Hydra-resolved counts, seed and names as overrides, or [] on failure."""
    with contextlib.suppress(Exception):
        # The dataset's `task_name` names the output folder.
        config.generation.task_name = config.generation.dataloader.dataset.task_name
        return [
            f"++{key}={value}"
            for key in (*INT_KEYS, TASK_KEY, RUN_NAME_KEY)
            if (value := functools.reduce(getattr, key.split("."), config)) is not None
        ]
    return []
