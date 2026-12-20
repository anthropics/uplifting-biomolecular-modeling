# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Make `run_openfold` exit with code 1 when every query fails in a single-process run."""

import functools
import os
import sys

from . import autoload


def failing(cleanup, tag: str):
    @functools.wraps(cleanup)
    def call(runner):
        cleanup(runner)
        for writer in vars(runner).get("callbacks", ()):
            if (
                hasattr(writer, "failed_count")
                and runner.trainer.world_size == 1
                and writer.failed_count > writer.success_count == 0
            ):
                sys.exit(f"[{tag}] FAILED: all queries failed. See the messages above.")

    return call


def install(tag: str) -> None:
    if os.path.basename(sys.argv[0]) == "run_openfold":
        autoload.patch_attr_at_import(
            "openfold3.entry_points.experiment_runner",
            "InferenceExperimentRunner.cleanup",
            functools.partial(failing, tag=tag),
            tag=tag,
            name="of3_failed",
        )
