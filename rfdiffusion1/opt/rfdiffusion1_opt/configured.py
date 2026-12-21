# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Resolve pre-launch settings that may come from Hydra config files or interpolations."""

import hashlib
import json
import os
import re
import subprocess
import sys

from . import report, stack, upstream_args

BASE_YAML = "05c311be2b7f"  # Prefix of the unedited base.yaml's SHA-256.
WEIGHTS, INPUT = "inference.model_directory_path", "inference.input_pdb"
LEFT_TO_CONFIG = f"{WEIGHTS}=???"  # Keeps $WEIGHTS from being added, and is not passed to upstream.
ASK_HYDRA = """
import sys
sys.path = [folder for folder in sys.path if folder]             # keep the working directory off sys.path
import hydra, itertools, json, omegaconf, os
from hydra._internal.core_plugins.basic_sweeper import BasicSweeper, OverridesParser
keys, multirun, directory, extra_directory, name, *overrides = sys.argv[1:]
hydra.initialize_config_dir(directory, "run_inference", None)
loader = hydra.core.global_hydra.GlobalHydra.instance().config_loader()
if extra_directory:                                              # as --config-dir does
    schema = hydra.core.config_search_path.SearchPathQuery(provider="schema")
    loader.get_search_path().prepend("command-line", "file://" + os.path.abspath(extra_directory), schema)
    loader.repository.initialize_sources(loader.get_search_path())
def jobs(overrides):                                             # one job for each choice of swept config files
    return itertools.product(*(
        [job[0] for job in BasicSweeper.split_arguments([o], None)[0]]
        [: 1 if "." in o.key_or_group and o.key_or_group != keys else None]
        if o.is_sweep_override() else [o.input_line]
        for o in OverridesParser.create(loader).parse_overrides(overrides)
    ))
conf = hydra.compose(name, list(next(jobs(overrides))), return_hydra_config=True)
record = hydra.core.hydra_config.HydraConfig.instance()
record.set_config(conf)
with omegaconf.read_write(conf.hydra.runtime):                   # as hydra.main() does
    conf.hydra.runtime.output_dir = os.path.abspath(str(conf.hydra.run.dir))
record.set_config(conf)
def names_weights(job):                                          # None if an interpolation is null in this job
    group = hydra.compose(name, list(job)).inference
    return group.model_directory_path is not None or (
        None if omegaconf.OmegaConf.is_interpolation(group, "model_directory_path") else False
    )
if keys == "inference.model_directory_path" and (multirun or "MULTIRUN" in str(conf.hydra.get("mode"))):
    params = (conf.hydra.sweeper.get("params") or {}).items()
    swept = [f"{key}={value}" for key, value in params if "." not in key.partition("@")[0] or keys in key]
    print(json.dumps([names_weights(job) for job in jobs(swept + overrides)]))
else:
    print(json.dumps({key: omegaconf.OmegaConf.select(conf, key) for key in keys.split()}, default=str))
"""


def is_plain(ua, root):
    try:
        with open(os.path.join(root, "config", "inference", "base.yaml"), "rb") as base:
            unedited = hashlib.sha256(base.read()).hexdigest().startswith(BASE_YAML)
    except OSError:
        unedited = False
    return (
        unedited
        and not ua.flags
        and all("." in key and not re.search(r"[@{\\]", f"{key}{value}") for _, key, value in ua.overrides)
    )


def spelled_out(mode, overrides, python=None):
    ua, root = upstream_args.parse([str(o) for o in overrides or []]), stack.rfd_root()
    if not root or is_plain(ua, root):
        return overrides
    off = stack._mode_from_env(mode) == "off"
    read = {key: None for key in ((WEIGHTS,) if off else (WEIGHTS, INPUT)) if ua.value(key) is None}
    read.update({} if off else upstream_args.output_settings(ua))
    flags = dict(map(upstream_args.flag_parts, ua.flags))
    asked = subprocess.run(
        [
            python or sys.executable,
            "-c",
            ASK_HYDRA,
            " ".join(read),
            " ".join({"--multirun", "-m"} & set(flags)),
            os.path.join(root, "scripts", ua.config_path),
            flags.get("--config-dir") or flags.get("-cd") or "",
            ua.config_name or "base",
            *ua.compose_tokens(),
        ],
        capture_output=True,
    )
    values = None if asked.returncode else json.loads(asked.stdout.splitlines()[-1])
    if (sweep := isinstance(values, list)) and set(values) in ({True}, {False}):
        return ua.argv + [LEFT_TO_CONFIG] * values[0]
    if sweep or asked.returncode:  # The run itself reports Hydra's error.
        # One override can't supply the weights for only some jobs of a sweep.
        if off and (ua.flags or sweep) and WEIGHTS in read and stack.weights_dir():
            report.emit(
                f"{report.PREFIX} WARNING: loading the weights from $WEIGHTS, even if a config file sets another "
                f"folder. To choose the folder, pass {WEIGHTS}=FOLDER."
            )
        return overrides
    return ua.argv + [
        f"{key}={value!r}"
        for key, value in values.items()
        if value not in (None, read[key]) and "\\" not in repr(value)
    ]
