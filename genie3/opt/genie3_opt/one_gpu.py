# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run upstream's `genie3` command as a single process on one GPU."""

import functools
import os
import sys


def main() -> int:
    # Remove this script's directory from sys.path so its modules can't shadow installed packages.
    sys.path[:] = [path for path in sys.path if path != os.path.dirname(os.path.realpath(__file__))]
    from genie3 import cli
    from lightning import Trainer
    from lightning.pytorch.plugins.environments import LightningEnvironment

    def require_one_gpu(_, size):
        if size > 1:
            raise RuntimeError("The exact and fast modes run on one GPU. To use several in one run, use --mode off.")

    # Run alone, ignoring the variables that a job scheduler sets.
    for name in list(os.environ):
        if name.startswith(("MASTER_", "SLURM_NTASKS", "TORCHELASTIC_")):
            del os.environ[name]
    Trainer.__init__ = functools.partialmethod(Trainer.__init__, plugins=LightningEnvironment())
    LightningEnvironment.local_rank = LightningEnvironment.node_rank = lambda self: 0
    LightningEnvironment.set_world_size = require_one_gpu
    return cli.main()


if __name__ == "__main__":
    sys.exit(main())
