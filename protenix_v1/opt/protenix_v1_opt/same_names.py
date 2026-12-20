# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Rename differing inputs that share a name and seed, so that each gets its own results.

The `--mode off` subprocess imports this module, so import nothing from the kit.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import traceback


def install(inference) -> None:
    theirs, last, taken = getattr(inference, "get_inference_dataloader", None), None, {}

    def rename(entries, configs, *_, **__):
        nonlocal last
        loop = next(
            (frame.f_locals for frame, _ in traceback.walk_stack(None) if frame.f_code.co_name == "inference_jsons"), {}
        )
        if configs is not last or not loop:
            # Forget earlier names, since callers passing one file per call may intend to reuse them.
            taken.clear()
        last, turn = configs, object()
        folder = "runner" in loop and getattr(loop["runner"].dumper, "base_dir", None)
        # Prefer `infer_json`, since upstream may rewrite `input_json_path`.
        file = loop.get("infer_json", configs.input_json_path)
        source, is_copy = re.subn(r"(-update-msa|-final-updated)+\.json$", ".json", os.path.abspath(file))
        for k, entry in enumerate(entries, 1):
            if not (isinstance(entry, dict) and "sequences" in entry and isinstance(name := entry.get("name"), str)):
                continue
            content = hashlib.sha256(
                json.dumps(entry | {"modelSeeds": 0}, sort_keys=True, default=str).encode()
            ).hexdigest()[:12]
            places = [
                (folder, name, str(seed))
                for seed in configs.use_seeds_in_json and entries[0].get("modelSeeds") or configs.seeds
            ]
            # Allow exact repeats, and let a file reuse the names in its stale preprocessed copy.
            if all(
                what == content or where == source and when is not turn
                for what, where, when in filter(None, map(taken.get, places))
            ):
                taken.update(
                    {
                        place: (content, is_copy and source, turn)
                        for place in places
                        if place not in taken or taken[place][1]
                    }
                )
                continue
            entry["name"] += f"_{content}"
            sys.stderr.write(
                f"[protenix-v1-opt] WARNING: entry {k} of {file} is named '{name}', like a different, earlier input, "
                f"so it is renamed to '{entry['name']}'. Give each input its own "
                f"name{f', or delete {file} if it was left by an earlier run' * is_copy}.\n"
            )

    def get_inference_dataloader(*words, **named):
        loader = theirs(*words, **named)
        with contextlib.suppress(Exception):  # Renaming may fail if Protenix has been modified.
            rename(loader.dataset.inputs, *words, **named)
        return loader

    inference.get_inference_dataloader = get_inference_dataloader
