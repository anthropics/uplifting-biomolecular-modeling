# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Expected structure files for one OpenFold3 `predict` call. Upstream exits 0 even if a query fails."""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import os
import random
import sys
import zipfile
from pathlib import Path

TRUE = ("true", "t", "yes", "y", "on", "1")  # Truthy strings, matching how pydantic parses a boolean setting.


def _drawn(start, count) -> list:
    """Draw seeds. Must match upstream's `generate_seeds`."""
    generator = random.Random(int(start))
    return [generator.randint(0, 2**32 - 1) for _ in range(int(count))]


def _stamp(path: str) -> int | None:
    return os.stat(path).st_mtime_ns if os.path.exists(path) else None


def half_written(structure: str) -> bool:
    """Return whether a structure's confidence files are missing or truncated.

    The full confidence files are optional, so expect them only if the previous sample has them.
    """
    sample = structure.rpartition("_model.")[0]
    stem, _, number = sample.rpartition("_")
    for ending in "_confidences_aggregated.json", "_confidences.json", "_confidences.npz":
        if not os.path.exists(sample + ending):
            if "aggregated" in ending or os.path.exists(f"{stem}_{int(number) - 1}{ending}"):
                return True
            continue
        with open(sample + ending, "rb") as file:
            file.seek(max(0, os.path.getsize(file.name) - 16))
            if not (zipfile.is_zipfile(file) if ending.endswith(".npz") else file.read().rstrip().endswith(b"}")):
                return True
    return False


def warn_on_resume(tag: str) -> None:
    """Warn when upstream's `skip_existing` keeps a sample with incomplete confidence files.

    For use outside `pred`, which checks this itself.
    """
    from . import autoload

    def wrap(stock):
        @functools.wraps(stock)
        def call(runner, inference_query_set):
            left = stock(runner, inference_query_set)
            last = f"sample_{runner.num_diffusion_samples}_model.{runner.output_writer_settings.structure_format}"
            for query, seed in itertools.product(
                sorted(inference_query_set.queries.keys() - left.queries), runner.seeds
            ):
                path = f"{runner.output_dir}/{query}/seed_{seed}/{query}_seed_{seed}_{last}"
                with contextlib.suppress(OSError):
                    if os.path.exists(path) and half_written(path):
                        print(
                            f"[{tag}] WARNING skip_existing kept {path}, but its scores are incomplete. To predict "
                            "that query again, delete that file.",
                            file=sys.stderr,
                        )
            return left

        return call

    place = (
        "openfold3.entry_points.experiment_runner",
        "InferenceExperimentRunner.remove_completed_queries_from_query_set",
    )
    autoload.patch_attr_at_import(*place, wrap, tag=tag, name="half_written")


class Due:
    """Track a run's expected outputs. Create before the run."""

    def __init__(self, out_dir: str, query_json: str, runner_yamls: list, seeds: int | None, samples: int | None):
        import yaml

        def setting(path: str, default):
            *sections, name = path.split(".")
            for found in documents:
                for section in sections:
                    found = found.get(section) or {}
                default = found.get(name, default)
            return default

        self.summary = os.path.join(out_dir, "summary.txt")
        self.summary_before, self.paths = _stamp(self.summary), {}
        try:
            documents = [yaml.safe_load(Path(path).read_bytes()) or {} for path in runner_yamls if path]
            seeds = _drawn(42, seeds) if seeds else setting("experiment_settings.seeds", [42])
            seeds = (
                [*map(int, seeds)]
                if isinstance(seeds, list)
                else _drawn(seeds, setting("experiment_settings.num_seeds", None))
            )
            samples = samples or setting("model_update.custom.architecture.shared.diffusion.no_full_rollout_samples", 5)
            ending, skipped = (
                setting("output_writer_settings.structure_format", "cif"),
                str(setting("experiment_settings.skip_existing", False)).lower() in TRUE,
            )
            name_of = lambda query, seed, k: os.path.join(
                out_dir, query, f"seed_{seed}", f"{query}_seed_{seed}_sample_{k + 1}_model.{ending}"
            )
            self.paths = {
                query: [name_of(query, seed, k) for seed in seeds for k in range(samples)]
                for query in json.loads(Path(query_json).read_bytes())["queries"]
            }
            self.before = {path: None if skipped else _stamp(path) for paths in self.paths.values() for path in paths}
            self.count, self.samples, self.skips = len(self.before), samples, skipped
            self.finished = [
                query for query, paths in self.paths.items() if skipped and all(map(os.path.exists, paths))
            ]
        except (OSError, TypeError, ValueError, KeyError, AttributeError, yaml.YAMLError):
            self.before, self.count, self.skips, self.finished = {}, None, False, []

    def skip_ahead(self, query_json: str, runner_yaml: str, sound) -> tuple:
        """Drop finished queries before a multi-GPU run and disable `skip_existing` in the YAML."""
        import yaml

        self.finished = done = {query for query in self.finished if sound(query, self.paths[query])}
        given, settings = json.loads(Path(query_json).read_bytes()), yaml.safe_load(Path(runner_yaml).read_bytes())
        given["queries"] = {name: query for name, query in given["queries"].items() if name not in done}
        settings["experiment_settings"] = (settings.get("experiment_settings") or {}) | {"skip_existing": False}
        Path(runner_yaml).write_text(yaml.safe_dump(settings, sort_keys=False))
        if not done:
            return done, query_json
        (rest := Path(runner_yaml).with_name("unfinished.json")).write_text(json.dumps(given))
        return done, str(rest) if given["queries"] else None

    def written(self) -> list:
        made = {path: None for path, stamp in self.before.items() if _stamp(path) not in (None, stamp)}
        said = (
            Path(self.summary).read_text(errors="replace")
            if _stamp(self.summary) not in (None, self.summary_before)
            else ""
        )
        for query in said.partition("\nFailed Queries: ")[2].partition("\n")[0].split(", "):
            # If a failed query wrote every structure, assume the last one lacks scores.
            if (paths := self.paths.get(query)) and query not in self.finished and made.keys() >= {*paths}:
                del made[paths[-1]]
        # Check each seed's last sample, since it is written last.
        for path in filter(half_written, (x for query in self.finished for x in self.paths[query][:: -self.samples])):
            print(
                f"[opt_core] ERROR skip_existing kept {path}, but its scores are incomplete. To predict that query "
                "again, delete that file.",
                file=sys.stderr,
            )
            made.pop(path, None)
        return [*made]
