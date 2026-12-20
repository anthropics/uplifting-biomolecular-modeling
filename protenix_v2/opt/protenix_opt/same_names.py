# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Rename distinct inputs that share a name and seed, so that each gets its own results."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback

PREFIX = "[protenix-opt]"
COPY_SUFFIXES = ("-update-msa.json", "-final-updated.json")  # Upstream writes these copies of an input, in this order.


def upstream_loop() -> dict:
    """Return the local variables of upstream's loop over input files, if it is running."""
    return next(
        (frame.f_locals for frame, _ in traceback.walk_stack(None) if frame.f_code.co_name == "inference_jsons"), {}
    )


def run_order(file) -> tuple:
    """Return a key that sorts input files by depth, with preprocessed copies last at each."""
    return str(file).count("/"), *map(str(file).endswith, COPY_SUFFIXES[::-1])


def _run_copies_last(runner_class) -> None:
    """Run preprocessed copies after the other files at their depth, so that a corrected input rewrites them first."""
    theirs = runner_class.init_basics

    def init_basics(self):  # Upstream lists its input files just before it makes the runner.
        upstream_loop().get("infer_jsons", []).sort(key=run_order)
        theirs(self)

    runner_class.init_basics = init_basics


def install(inference) -> None:
    if hasattr(runner_class := getattr(inference, "InferenceRunner", None), "init_basics"):
        _run_copies_last(runner_class)
    theirs, last, taken = getattr(inference, "get_inference_dataloader", None), None, {}

    def get_inference_dataloader(configs):
        nonlocal last
        loop = upstream_loop()
        if configs is not last or not loop:
            taken.clear()  # Forget names from earlier runs, since reusing them may be intentional.
        last, loader = configs, theirs(configs=configs)
        entries = getattr(loader.dataset, "inputs", ())
        # Prefer the original path, since upstream may rewrite `input_json_path`.
        file = loop.get("infer_json", configs.input_json_path)
        is_copy = str(file).endswith(COPY_SUFFIXES)
        for k, entry in enumerate(entries, 1):
            if not (isinstance(entry, dict) and "sequences" in entry and isinstance(name := entry.get("name"), str)):
                continue
            content = hashlib.sha256(
                json.dumps(entry | {"modelSeeds": 0}, sort_keys=True, default=str).encode()
            ).hexdigest()[:12]
            places = [
                (name, str(seed))
                for seed in configs.use_seeds_in_json and entries[0].get("modelSeeds") or configs.seeds
            ]
            if all(taken.get(place, content) == content for place in places):  # Allow exact repeats.
                taken.update(dict.fromkeys(places, content))
                continue
            entry["name"] += f"_{content}"
            print(
                f"{PREFIX} WARNING: entry {k} of {file} has the same name ('{name}') as a different, earlier input "
                f"and is renamed to '{entry['name']}'. Give each input a unique "
                f"name{f', or delete {file} if it was left by an earlier run' * is_copy}.",
                file=sys.stderr,
            )
        return loader

    inference.get_inference_dataloader = get_inference_dataloader
