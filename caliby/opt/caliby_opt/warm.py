"""Run one small design to fill the Triton JIT cache."""

from __future__ import annotations

import os
import shutil
import time
from typing import Callable, Optional

from . import inputs as _inputs, manifest, report as _report, stack

WARM_SEED = 0  # Default seed in upstream's YAML configs.
WARM_NUM_SEQS = 1


def run(
    mode: str, variant: str, design: Callable[..., int], *, out_dir: Optional[str] = None, keep: bool = False
) -> int:
    files = [_inputs.smallest_public_input()]
    scratch = out_dir or os.path.join(stack.state_dir(), "warm", f"{mode}-{variant}-{int(time.time())}")
    rc = design(mode, variant, files, scratch, seed=WARM_SEED, num_seqs_per_pdb=WARM_NUM_SEQS, command="warm")
    man = manifest.read(scratch) if os.path.isfile(os.path.join(scratch, manifest.FILENAME)) else {}
    if man.get("partial"):
        _report.say(
            f"{_report.PREFIX} warm: These optimizations could not run: "
            f"{', '.join(man.get('levers_fallback') or [])}. The outputs are in {scratch}."
        )
        # Fail if any optimization fell back, since compiling is this command's only job.
        rc = rc or _report.EXIT_NOT_ACTIVE
    elif not out_dir and rc == 0 and not keep:
        shutil.rmtree(scratch, ignore_errors=True)
    return rc
