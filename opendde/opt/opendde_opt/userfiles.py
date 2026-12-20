# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep the user's own files in predictions/ across OpenDDE reruns."""

import os
import re
import sys

ENDING = r"_(sample_\d+\.cif|(summary_confidence|full_data)_sample_\d+\.json)$"


def keep(_runner) -> None:
    dumper = sys.modules.get("runner.dumper")
    # Map `A_sample_3.cif` to `a/` so old and new results match regardless of sample number or case.
    job_or_name = lambda file: re.sub(ENDING, "/", file.lower())

    def _remove_output_path(old):
        if os.path.basename(old).startswith(".predictions-backup-") and os.path.isdir(old) and not os.path.islink(old):
            results = {*map(job_or_name, os.listdir(new := os.path.join(os.path.dirname(old), "predictions")))}
            for file in os.listdir(old):
                if job_or_name(file) not in results:
                    os.rename(os.path.join(old, file), os.path.join(new, file))
        remove(old)

    if (remove := getattr(dumper, "_remove_output_path", None)) and remove.__module__ != __name__:
        dumper._remove_output_path = _remove_output_path
