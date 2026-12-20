# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run `run_openfold predict` with the window sampler and, if given, the template."""

import os
import sys


def main(argv):
    from openfold3.core.model.structure.diffusion_module import SampleDiffusion

    # Make opt_core importable when only openfold3 is installed.
    sys.path.append(os.path.abspath(f"{__file__}/../../../../common/opt_core"))
    from opt_core.mem.torch_hostpair import LayerNormGuard
    from capsid_template import fill
    from . import of3, sampler

    SampleDiffusion.forward = of3.sample
    LayerNormGuard(2**32).install()  # PyTorch's layer_norm gives wrong results above this size.
    if template := sampler.read_job()["template"]:
        fill.install(template)
    from openfold3.run_openfold import cli

    cli.main(args=["predict", *argv], prog_name="run_openfold")


if __name__ == "__main__":
    main(sys.argv[1:])
